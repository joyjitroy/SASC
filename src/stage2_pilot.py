"""Stage 2 pilot: forced critique on every case with one pinned ~8B model.

Runs on a free Kaggle GPU (target: T4 x2; works on a single GPU too).
For each case it produces:
    draft -> adversarial critique -> single revision
every case is critiqued (forced review) to build paired development outcomes.

Answer probabilities come from teacher-forced label scoring: each candidate
label is scored as the immediate continuation of the chat prompt (no leading
space, matching the assistant turn start) and softmaxed.  Reference labels
are stored under ``reference`` for offline scoring and are NEVER prompted.

Resume: results append to ``{OUT_DIR}/{domain}_results.jsonl``; rerunning
skips completed case_ids.  QUICK_TEST=True runs 5 cases/domain into a
separate *_quick output folder.

Run:  python stage2_pilot.py            # all domains
      python stage2_pilot.py persius    # one domain
"""
from __future__ import annotations

import hashlib
import json
import math
import random
import re
import sys
import time
import traceback
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import pandas as pd

# --------------------------------------------------------------------------
# Configuration (pinned)
# --------------------------------------------------------------------------

MODEL_ID = "Qwen/Qwen2.5-7B-Instruct"
MODEL_REVISION = "a09a35458c702b33eeacc393d103063234e8bc28"

QUICK_TEST = True                      # 20 cases/domain -> *_quick folder
SAMPLES_FULL = {"persius": 500, "housing": 300, "snorkel": 10}
SAMPLES_QUICK = {"persius": 20, "housing": 20, "snorkel": 10}
SAMPLES = SAMPLES_QUICK if QUICK_TEST else SAMPLES_FULL

GEN_BATCH = 8                          # generation batch size (auto-reduces)
MAX_NEW = {"draft": 160, "critique": 700, "revision": 160}
STATUTES_LIMIT = 24_000                # chars; longer statutes are truncated
SEED = 20261216
DEVICE = "cuda"


def _dev():
    """Tensor device: cuda when available (Kaggle), else cpu (local tests)."""
    try:
        import torch
        return "cuda" if torch.cuda.is_available() else "cpu"
    except Exception:
        return "cpu"

# Outcome-cue exclusion rule (fixed in Stage 1; applied to Persius `text`).
CUE_RE = re.compile(
    r"\b(?:upheld|upholds|overturn\w*|overruled?|"
    r"affirm(?:ed|s|ing)?\s+(?:the\s+)?(?:denial|appeal)|"
    r"denial is (?:upheld|overturned|affirmed)|"
    r"appeal (?:is\s+)?(?:granted|denied|successful|unsuccessful)|"
    r"we (?:uphold|overturn|affirm|reverse|vacate|remand)|"
    r"reversed|vacat\w*|remanded?)\b",
    re.IGNORECASE,
)

LABELS = {
    "persius": ["UPHELD", "OVERTURNED"],
    "housing": ["YES", "NO"],
    "snorkel": [],          # free-form pilot: diagnostics only
}
DOMAINS = ("persius", "housing", "snorkel")


def find_data_dir() -> Path:
    """Locate the sasc-stage2 folder anywhere under /kaggle/input."""
    root = Path("/kaggle/input")
    for p in sorted(root.rglob("stage2_pilot.py")):
        return p.parent
    # fall back to a dir containing the data files
    for p in sorted(root.rglob("persius_train.parquet")):
        return p.parent
    raise FileNotFoundError(
        "sasc-stage2 dataset not found under /kaggle/input; "
        "expected stage2_pilot.py and the parquet/csv inputs")


DATA_DIR = find_data_dir() if Path("/kaggle/input").exists() else \
    Path(__file__).resolve().parent.parent / "02_Datasets"  # local fallback
OUT_DIR = Path("/kaggle/working") / (
    "stage2_out_quick" if QUICK_TEST else "stage2_out")


# --------------------------------------------------------------------------
# Case packets: evidence (model-visible facts) kept separate from the
# answer-format instruction so the critic sees evidence only.
# --------------------------------------------------------------------------

@dataclass
class Case:
    case_id: str
    domain: str
    family_id: str
    evidence: str                     # facts the model may see
    instructions: str                 # answer-format block (draft/revision)
    labels: list[str]
    reference: str = ""               # evaluator-only; never prompted
    cluster: str = ""                 # e.g. housing jurisdiction
    group: str = ""                   # e.g. housing question group
    meta: dict = field(default_factory=dict)

    @property
    def packet(self) -> str:
        return self.evidence + "\n\n" + self.instructions


def _stable_hash(text: str) -> str:
    norm = re.sub(r"[^a-z0-9]+", " ", str(text).lower())[:120].strip()
    return hashlib.md5(norm.encode()).hexdigest()[:10]


def _family_from_text(text: str) -> str:
    return f"txt-{_stable_hash(text)}"


def build_persius_cases() -> list[Case]:
    df = pd.read_parquet(
        DATA_DIR / "persius_train.parquet",
        columns=["text", "appeal_type", "sufficiency_id", "decision"])
    df = df[~df["text"].str.contains(CUE_RE)]
    df = df.drop_duplicates(subset=["text"])
    df = df.sample(n=min(SAMPLES["persius"], len(df)), random_state=SEED)
    instr = (
        "Decide whether the prior denial should be UPHELD or OVERTURNED "
        "on the evidence above. Respond in exactly this format:\n"
        "<UPHELD or OVERTURNED>\n"
        "<one sentence rationale>"
    )
    cases = []
    for i, r in enumerate(df.itertuples()):
        evidence = (
            "You are adjudicating a U.S. health insurance coverage appeal.\n\n"
            f"Appeal excerpt:\n{r.text}"
        )
        cases.append(Case(
            case_id=f"persius-{i:04d}", domain="persius",
            family_id=_family_from_text(r.text), evidence=evidence,
            instructions=instr, labels=LABELS["persius"],
            reference=str(r.decision), group=str(r.sufficiency_id),
            meta={"appeal_type": r.appeal_type}))
    return cases


def build_housing_cases() -> list[Case]:
    df = pd.read_parquet(
        DATA_DIR / "housing.parquet",
        columns=["id", "state", "question", "statutes", "label"])
    split = pd.read_csv(DATA_DIR / "housing_group_split.csv",
                        usecols=["id", "part"])
    df = df.merge(split, on="id")
    df = df[df["part"].isin(["fit", "cal"])]
    df = df.sample(n=min(SAMPLES["housing"], len(df)), random_state=SEED)
    instr = (
        "Answer the question under the cited statutes. Respond in exactly "
        "this format:\n<YES or NO>\n<one sentence rationale>"
    )
    cases = []
    for i, r in enumerate(df.itertuples()):
        statutes = str(r.statutes)
        truncated = len(statutes) > STATUTES_LIMIT
        evidence = (
            f"Jurisdiction: {r.state}\n\n"
            f"Question: {r.question}\n\n"
            f"Relevant statutes:\n{statutes[:STATUTES_LIMIT]}"
        )
        qhash = f"q-{_stable_hash(r.question)}"
        cases.append(Case(
            case_id=f"housing-{i:04d}", domain="housing",
            family_id=qhash, evidence=evidence, instructions=instr,
            labels=LABELS["housing"], reference=str(r.label).upper(),
            cluster=r.state, group=qhash,
            meta={"part": r.part, "statutes_truncated": truncated,
                  "statutes_chars": len(statutes)}))
    return cases


def _underwriter_turns(trace) -> str:
    """Extract only the underwriter's task-setting messages.

    Assistant messages are excluded: they contain both the embedded
    underwriting guidelines and prior answers (outcome leakage).
    """
    turns = []
    for m in trace:
        d = dict(m) if not isinstance(m, dict) else m
        if d.get("role") == "user" and d.get("type") == "underwriter":
            c = str(d.get("content", "")).strip()
            if c:
                turns.append(c)
    return "\n".join(turns)[:4000]


def build_snorkel_cases() -> list[Case]:
    df = pd.read_parquet(
        DATA_DIR / "snorkel_train.parquet",
        columns=["company task id", "task", "trace", "reference answer",
                 "correct", "company name", "state", "lob",
                 "company description"])
    df = df.rename(columns={
        "company task id": "ctid", "reference answer": "ref_answer",
        "company name": "company", "company description": "profile"})
    df = (df.sort_values("ctid")
            .groupby("ctid", as_index=False).first())
    df = df.sample(n=min(SAMPLES["snorkel"], len(df)), random_state=SEED)
    instr = ("Respond with your recommendation followed by a one-sentence "
             "rationale.")
    cases = []
    for i, r in enumerate(df.itertuples()):
        turns = _underwriter_turns(r.trace)
        evidence = (
            "You are an insurance underwriter assistant.\n\n"
            f"Company: {r.company} | State: {r.state} | Line: {r.lob}\n"
            f"Profile: {str(r.profile)[:800]}\n\n"
            f"Task type: {r.task}\n\n"
            f"Underwriter requests:\n{turns}"
        )
        cases.append(Case(
            case_id=f"snorkel-{i:04d}", domain="snorkel",
            family_id=f"ct-{r.ctid}", evidence=evidence, instructions=instr,
            labels=[], reference=str(r.ref_answer), group=f"ct-{r.ctid}",
            meta={"trace_correct": bool(r.correct)}))
    return cases


BUILDERS = {"persius": build_persius_cases,
            "housing": build_housing_cases,
            "snorkel": build_snorkel_cases}


# --------------------------------------------------------------------------
# Model helpers
# --------------------------------------------------------------------------

def load_model():
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer
    tok = AutoTokenizer.from_pretrained(MODEL_ID, revision=MODEL_REVISION)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    tok.padding_side = "left"           # required for batched generation
    model = AutoModelForCausalLM.from_pretrained(
        MODEL_ID, revision=MODEL_REVISION,
        torch_dtype=torch.float16, attn_implementation="sdpa",
        device_map="auto")
    model.eval()
    return model, tok


def chat_prompt(tok, user_text: str) -> str:
    msgs = [
        {"role": "system", "content":
         "You are a careful decision-support assistant. Follow the output "
         "format exactly and never invent evidence."},
        {"role": "user", "content": user_text},
    ]
    return tok.apply_chat_template(msgs, tokenize=False,
                                   add_generation_prompt=True)


def _gen_chunk(model, tok, prompt_texts: list[str], max_new: int
               ) -> list[tuple[str, int, int]]:
    """One batched generation call with left padding."""
    import torch
    enc = tok(prompt_texts, return_tensors="pt", padding=True,
              add_special_tokens=False).to(_dev())
    n_in = enc["attention_mask"].sum(dim=1).tolist()
    with torch.no_grad():
        out = model.generate(
            input_ids=enc["input_ids"], attention_mask=enc["attention_mask"],
            max_new_tokens=max_new, do_sample=False,
            pad_token_id=tok.pad_token_id)
    results = []
    width = enc["input_ids"].shape[1]
    pad = tok.pad_token_id if tok.pad_token_id is not None else tok.eos_token_id
    for i, row in enumerate(out):
        gen = row[width:]
        # count generated tokens without trailing pad tokens
        gen_list = gen.tolist()
        if pad in gen_list:
            gen_list = gen_list[:gen_list.index(pad)]
        gen = torch.tensor(gen_list, device=gen.device)
        results.append((tok.decode(gen, skip_special_tokens=True),
                        int(n_in[i]), int(gen.shape[0])))
    return results


def generate_batch(model, tok, prompt_texts: list[str], max_new: int,
                   batch_size: int = GEN_BATCH
                   ) -> list[tuple[str, int, int]]:
    """Batched generation; halves the batch on CUDA OOM and retries."""
    results: list[tuple[str, int, int] | None] = [None] * len(prompt_texts)
    bs = batch_size
    i = 0
    while i < len(prompt_texts):
        chunk = prompt_texts[i:i + bs]
        try:
            outs = _gen_chunk(model, tok, chunk, max_new)
        except Exception as e:
            name = type(e).__name__
            if "OutOfMemory" in name or "CUDA out of memory" in str(e):
                import torch
                torch.cuda.empty_cache()
                bs = max(1, bs // 2)
                continue
            raise
        for j, o in enumerate(outs):
            results[i + j] = o
        i += len(chunk)
    return results  # type: ignore[return-value]


def score_labels_batch(model, tok, prompt_texts: list[str],
                       labels: list[str],
                       batch_size: int | None = None
                       ) -> list[dict[str, float]]:
    """Teacher-forced P(label | prompt) for every (case, label) pair.

    Processes prompts in chunks; on CUDA OOM the chunk size is halved and
    retried, mirroring ``generate_batch``.
    """
    bs = batch_size or max(1, GEN_BATCH)
    results: list[dict[str, float] | None] = [None] * len(prompt_texts)
    i = 0
    while i < len(prompt_texts):
        chunk = prompt_texts[i:i + bs]
        try:
            outs = _score_labels_chunk(model, tok, chunk, labels)
        except Exception as e:
            name = type(e).__name__
            if "OutOfMemory" in name or "CUDA out of memory" in str(e):
                import torch
                torch.cuda.empty_cache()
                bs = max(1, bs // 2)
                continue
            raise
        for j, o in enumerate(outs):
            results[i + j] = o
        i += len(chunk)
    return results  # type: ignore[return-value]


def _score_labels_chunk(model, tok, prompt_texts: list[str],
                        labels: list[str]) -> list[dict[str, float]]:
    """Teacher-forced P(label | prompt) for a chunk of prompts.

    Labels are scored WITHOUT a leading space: the answer starts immediately
    after the assistant tag.  Logits are computed only for the label
    positions (``logits_to_keep``), not the whole prompt.
    Returns one {label: prob} dict per prompt.
    """
    import torch
    import torch.nn.functional as F

    # encode each prompt once (one row per (prompt, label) pair)
    base_ids = [tok(p, add_special_tokens=False)["input_ids"]
                for p in prompt_texts]
    lab_ids = []
    for lab in labels:
        ids = tok(lab, add_special_tokens=False)["input_ids"]
        lab_ids.append(ids)
    max_lab = max(len(x) for x in lab_ids)

    rows = []          # (prompt_idx, label_idx, full_ids, plen, llen)
    for pi, pids in enumerate(base_ids):
        for li, lids in enumerate(lab_ids):
            rows.append((pi, li, pids + lids, len(pids), len(lids)))

    maxlen = max(len(r[2]) for r in rows)
    pad = tok.pad_token_id if tok.pad_token_id is not None else tok.eos_token_id
    input_ids = torch.full((len(rows), maxlen), pad, dtype=torch.long,
                           device=_dev())
    attn = torch.zeros((len(rows), maxlen), dtype=torch.long, device=_dev())
    for i, (_, _, ids, _, _) in enumerate(rows):
        # left-align content at the RIGHT edge (left padding) so the label
        # region is always the last tokens of the row
        input_ids[i, maxlen - len(ids):] = torch.tensor(ids, device=_dev())
        attn[i, maxlen - len(ids):] = 1

    # label region is at the right end; keep only the last positions' logits
    keep = max_lab + 1
    with torch.no_grad():
        try:
            logits = model(input_ids=input_ids, attention_mask=attn,
                           logits_to_keep=keep,
                           use_cache=False).logits.float()
        except TypeError:  # older transformers without logits_to_keep
            logits = model(input_ids=input_ids,
                           attention_mask=attn,
                           use_cache=False).logits.float()
            logits = logits[:, -keep:, :]
    # with left padding, absolute position of kept-logit index k is
    # maxlen - keep + k ; it predicts token at absolute position +1.
    logprobs = F.log_softmax(logits, dim=-1)

    # accumulate summed label-token logprob per (prompt,label)
    acc = [[0.0] * len(labels) for _ in prompt_texts]
    for i, (pi, li, ids, plen, llen) in enumerate(rows):
        pad_len = maxlen - len(ids)
        lp = 0.0
        for j in range(llen):
            abs_pos = pad_len + plen - 1 + j          # predicts label token j
            kept_idx = abs_pos - (maxlen - keep)
            tok_id = ids[plen + j]
            lp += logprobs[i, kept_idx, tok_id].item()
        acc[pi][li] = lp

    out = []
    for pi in range(len(prompt_texts)):
        lp = acc[pi]
        mx = max(lp)
        exps = [math.exp(v - mx) for v in lp]
        z = sum(exps)
        out.append({lab: e / z for lab, e in zip(labels, exps)})
    return out


def parse_label(text: str, labels: list[str]) -> str | None:
    head = text.strip().splitlines()[0].strip().upper() if text.strip() else ""
    for lab in labels:
        if head.startswith(lab):
            return lab
    m = re.search(r"\b(" + "|".join(labels) + r")\b", text[:200].upper())
    return m.group(1) if m else None


# --------------------------------------------------------------------------
# Stage prompts
# --------------------------------------------------------------------------

def _draft_prompt(case: Case) -> str:
    return case.packet


def _critic_prompt(case: Case, draft: dict) -> str:
    # evidence ONLY: no answer-format instruction (it conflicts with the
    # critic's task) and no correctness information.
    return (
        case.evidence + "\n\n"
        "A draft recommendation has been produced (you are NOT told whether "
        "it is correct):\n"
        f"Recommendation: {draft.get('decision')}\n"
        f"Rationale: {draft.get('text', '')[:600]}\n\n"
        "Act as a skeptical internal reviewer. Challenge the draft "
        "recommendation above. Check every stated fact against the "
        "evidence. Identify unsupported assumptions, rule violations and "
        "logical inconsistencies. Consider the strongest case for the "
        "opposite recommendation. Do not approve unless all material "
        "claims are verifiable. List at most 5 issues, one or two sentences "
        "each, citing the evidence. Invent no facts. End with exactly one "
        "line: VERDICT: APPROVED or VERDICT: REQUIRES REVISION."
    )


def _revision_prompt(case: Case, draft: dict, critique: dict) -> str:
    objection = (critique or {}).get("text", "").strip() or "(none recorded)"
    return (
        case.evidence + "\n\n"
        "Original draft:\n"
        f"Recommendation: {draft.get('decision')}\n"
        f"Rationale: {draft.get('text', '')[:600]}\n\n"
        "Adversarial critique:\n"
        f"{objection[:4000]}\n\n"
        "Produce your final recommendation. If the critique is unsupported "
        "or wrong, retain the original recommendation.\n\n"
        + case.instructions
    )


def revision_verdict(critique: dict | None) -> str | None:
    """Parse the critic's verdict line.  None = missing/unparseable.

    Case-insensitive; ignores markdown symbols (*, _, #, backticks) and
    extra whitespace.  If several verdict lines appear, the LAST one wins.
    """
    text = ((critique or {}).get("text") or "")
    verdict = None
    for line in text.splitlines():
        clean = re.sub(r"[*_`#]+", "", line)
        clean = re.sub(r"\s+", " ", clean).strip().lower()
        m = re.search(r"verdict\s*:\s*requires\s+revision", clean)
        if m:
            verdict = "REQUIRES_REVISION"
            continue
        m = re.search(r"verdict\s*:\s*approved", clean)
        if m:
            verdict = "APPROVED"
    return verdict


def _skipped_revision(draft: dict) -> dict:
    """Placeholder record when the critic approves: no call is made and the
    draft decision is carried forward unchanged."""
    return {"stage": "revision", "ok": True, "skipped": True,
            "decision": draft.get("decision"),
            "confidence": draft.get("confidence"),
            "probs": draft.get("probs", {}),
            "text": "(skipped: critic verdict APPROVED)",
            "parse_label": draft.get("parse_label"),
            "prompt_tokens": 0, "gen_tokens": 0, "seconds": 0.0,
            "error": None}


def _empty_stage(stage: str, error: str) -> dict:
    return {"stage": stage, "ok": False, "decision": None,
            "confidence": None, "probs": {}, "text": "",
            "parse_label": None,
            "prompt_tokens": 0, "gen_tokens": 0, "seconds": 0.0,
            "error": error}


def _run_stage_batch(model, tok, cases: list[Case],
                     prompt_fn, stage: str) -> list[dict]:
    """Run one stage for a chunk of cases: batched generation + scoring."""
    t0 = time.time()
    labels = cases[0].labels if cases else []
    prompts = [chat_prompt(tok, prompt_fn(c)) for c in cases]
    max_new = MAX_NEW[stage]
    n = len(cases)
    try:
        gens = generate_batch(model, tok, prompts, max_new)
    except Exception as e:
        return [_empty_stage(stage, f"generate: {type(e).__name__}: {e}")
                for _ in cases]
    recs = []
    for case, (text, n_in, n_out) in zip(cases, gens):
        rec = {"stage": stage, "ok": True, "decision": None,
               "confidence": None, "probs": {}, "text": text,
               "parse_label": None, "prompt_tokens": n_in,
               "gen_tokens": n_out, "seconds": 0.0, "error": None}
        recs.append(rec)
    if labels:
        try:
            all_probs = score_labels_batch(model, tok, prompts, labels)
            for rec, probs in zip(recs, all_probs):
                rec["probs"] = probs
                rec["decision"] = max(probs, key=probs.get)
                rec["confidence"] = probs[rec["decision"]]
                rec["parse_label"] = parse_label(rec["text"], labels)
        except Exception as e:
            for rec in recs:
                rec["ok"] = False
                rec["error"] = f"score: {type(e).__name__}: {e}"
    else:
        for rec in recs:
            rec["decision"] = (rec["text"].strip().splitlines()[0][:200]
                               if rec["text"].strip() else None)
    # divide wall time evenly across the chunk (per-stage granularity kept
    # in the record; exact per-case split is not identifiable in batch)
    per = round((time.time() - t0) / max(n, 1), 3)
    for rec in recs:
        rec["seconds"] = per
    return recs


def run_case_stages(model, tok, case: Case) -> dict:
    """Run all three stages for ONE case (used by tests / single-case runs)."""
    draft = _run_stage_batch(model, tok, [case], _draft_prompt, "draft")[0]
    if not draft["ok"]:
        return _record(case, draft, None, None, ok=False)
    critique = _run_stage_batch(model, tok, [case],
                                lambda c: _critic_prompt(c, draft),
                                "critique")[0]
    revision = None
    if critique["ok"]:
        if revision_verdict(critique) == "APPROVED":
            revision = _skipped_revision(draft)
        else:
            # REQUIRES_REVISION or missing verdict -> run the revision
            revision = _run_stage_batch(
                model, tok, [case],
                lambda c: _revision_prompt(c, draft, critique),
                "revision")[0]
    ok = bool(draft["ok"] and critique["ok"]
              and (revision is None or revision["ok"]))
    return _record(case, draft, critique, revision, ok=ok)


def _record(case: Case, draft: dict, critique, revision,
            ok: bool) -> dict:
    return {"case_id": case.case_id, "domain": case.domain,
            "family_id": case.family_id, "cluster": case.cluster,
            "group": case.group, "reference": case.reference,
            "meta": case.meta, "draft": draft, "critique": critique,
            "revision": revision, "ok": ok}


def run_chunk(model, tok, cases: list[Case]) -> list[dict]:
    """Draft -> critique -> revision for a chunk, batched per stage."""
    drafts = _run_stage_batch(model, tok, cases, _draft_prompt, "draft")
    critiques: list[dict | None] = [None] * len(cases)
    revisions: list[dict | None] = [None] * len(cases)

    alive = [i for i, d in enumerate(drafts) if d["ok"]]
    if alive:
        sub_cases = [cases[i] for i in alive]
        sub_drafts = [drafts[i] for i in alive]
        crits = _run_stage_batch(
            model, tok, sub_cases,
            lambda c, pairs=list(zip(sub_cases, sub_drafts)):
            _critic_prompt(c, next(d for cc, d in pairs if cc is c)),
            "critique")
        for i, cr in zip(alive, crits):
            critiques[i] = cr

        # revision runs only when the verdict is REQUIRES_REVISION or the
        # verdict is missing; APPROVED carries the draft forward unchanged
        rev_idx = []
        for i in alive:
            cr = critiques[i]
            if cr is None or not cr["ok"]:
                continue
            if revision_verdict(cr) == "APPROVED":
                revisions[i] = _skipped_revision(drafts[i])
            else:
                rev_idx.append(i)
        if rev_idx:
            pairs = [(cases[i], drafts[i], critiques[i]) for i in rev_idx]
            revs = _run_stage_batch(
                model, tok, [p[0] for p in pairs],
                lambda c, ps=pairs:
                _revision_prompt(c, next(d for cc, d, _ in ps if cc is c),
                                 next(cr for cc, _, cr in ps if cc is c)),
                "revision")
            for i, rv in zip(rev_idx, revs):
                revisions[i] = rv

    out = []
    for i, case in enumerate(cases):
        d, c, r = drafts[i], critiques[i], revisions[i]
        ok = bool(d["ok"] and c is not None and c["ok"]
                  and (r is None or r["ok"]))
        out.append(_record(case, d, c, r, ok))
    return out


# --------------------------------------------------------------------------
# Checkpointed domain runner
# --------------------------------------------------------------------------

def run_domain(domain: str, model, tok) -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    out_path = OUT_DIR / f"{domain}_results.jsonl"
    done = set()
    if out_path.exists():
        with open(out_path, encoding="utf-8") as fh:
            for line in fh:
                if line.strip():
                    done.add(json.loads(line)["case_id"])
    cases = [c for c in BUILDERS[domain]() if c.case_id not in done]
    print(f"[{domain}] {len(done)} done, {len(cases)} to run", flush=True)
    t_domain = time.time()
    bs = GEN_BATCH
    i = 0
    with open(out_path, "a", encoding="utf-8") as fh:
        while i < len(cases):
            chunk = cases[i:i + bs]
            try:
                recs = run_chunk(model, tok, chunk)
            except Exception:
                # last resort: record a failure row per case and continue
                recs = []
                for case in chunk:
                    recs.append(_record(
                        case, _empty_stage("draft",
                                           "chunk: " + traceback.format_exc()[-300:]),
                        None, None, ok=False))
            for rec in recs:
                fh.write(json.dumps(rec, ensure_ascii=False) + "\n")
            fh.flush()
            i += len(chunk)
            if i % (bs * 5) == 0 or i >= len(cases):
                print(f"[{domain}] {i}/{len(cases)} "
                      f"({time.time()-t_domain:.0f}s)", flush=True)
    print(f"[{domain}] finished in {time.time()-t_domain:.0f}s", flush=True)


# --------------------------------------------------------------------------
# Summary
# --------------------------------------------------------------------------

def _icc_oneway(labels: list[int], clusters: list[str]) -> float:
    df = pd.DataFrame({"y": labels, "c": clusters})
    g = df.groupby("c")["y"].agg(["mean", "count", "var"])
    N, k = len(df), len(g)
    if k < 2 or N <= k:
        return float("nan")
    nbar = g["count"].mean()
    msb = ((g["mean"] - df["y"].mean()) ** 2 * g["count"]).sum() / (k - 1)
    msw = g["var"].fillna(0).mul(g["count"] - 1).sum() / (N - k)
    s2b = max(0.0, (msb - msw) / nbar)
    s2t = df["y"].var()
    return float(s2b / s2t) if s2t > 0 else 0.0


def transition_counts(rows: list[dict]) -> dict:
    """Four-cell draft->revision correctness table (labels uppercased).

    CC correct->correct, CW correct->wrong, WC wrong->correct,
    WW wrong->wrong.  Only domains with a fixed label set are counted
    (Snorkel free-form answers have no scorable reference).  Cases missing
    either decision or a reference are excluded (reported as ``skipped``).
    """
    counts = {"CC": 0, "CW": 0, "WC": 0, "WW": 0}
    skipped = 0
    for r in rows:
        if not LABELS.get(r.get("domain", "")):
            skipped += 1
            continue
        ref = str(r.get("reference", "")).strip().upper()
        d = (r.get("draft") or {}).get("decision")
        v = (r.get("revision") or {}).get("decision")
        if not ref or not d or not v:
            skipped += 1
            continue
        dc = str(d).upper() == ref
        rc = str(v).upper() == ref
        counts[("C" if dc else "W") + ("C" if rc else "W")] += 1
    counts["skipped"] = skipped
    return counts


def summarize() -> dict:
    summary = {}
    for domain in DOMAINS:
        path = OUT_DIR / f"{domain}_results.jsonl"
        rows = [json.loads(l) for l in open(path, encoding="utf-8")
                if l.strip()] if path.exists() else []
        stage_stats = {}
        for stage in ("draft", "critique", "revision"):
            present = [r[stage] for r in rows if r.get(stage)]
            oks = [s for s in present if s.get("ok")]
            errs = {}
            for s in present:
                if not s.get("ok") and s.get("error"):
                    key = s["error"].split(":")[0]
                    errs[key] = errs.get(key, 0) + 1
            stage_stats[stage] = {
                "ok": len(oks), "failed": len(present) - len(oks),
                "skipped": sum(1 for s in present if s.get("skipped")),
                "not_run": len(rows) - len(present),
                "hit_token_limit": sum(
                    1 for s in present
                    if s.get("gen_tokens", 0) >= MAX_NEW.get(stage, 10**9)),
                "prompt_tokens": sum(s.get("prompt_tokens", 0)
                                     for s in present),
                "gen_tokens": sum(s.get("gen_tokens", 0) for s in present),
                "seconds": round(sum(s.get("seconds", 0.0)
                                    for s in present), 1),
                "errors": errs}
        # scored-vs-parsed label disagreements
        disagree = {"draft": 0, "revision": 0}
        scored_n = {"draft": 0, "revision": 0}
        for r in rows:
            for stage in ("draft", "revision"):
                s = r.get(stage)
                if s and s.get("decision") and s.get("parse_label"):
                    scored_n[stage] += 1
                    if s["decision"] != s["parse_label"]:
                        disagree[stage] += 1
        # critic verdict distribution and revision-flag share
        vf = {"APPROVED": 0, "REQUIRES_REVISION": 0, "MISSING": 0,
              "critique_failed": 0, "not_run": 0}
        for r in rows:
            cr = r.get("critique")
            if cr is None:
                vf["not_run"] += 1
            elif not cr.get("ok"):
                vf["critique_failed"] += 1
            else:
                vf[revision_verdict(cr) or "MISSING"] += 1
        scored_n_verdicts = vf["APPROVED"] + vf["REQUIRES_REVISION"] \
            + vf["MISSING"]
        vf["flagged_for_revision_share"] = round(
            (vf["REQUIRES_REVISION"] + vf["MISSING"]) /
            scored_n_verdicts, 4) if scored_n_verdicts else None
        denom_excl_missing = vf["APPROVED"] + vf["REQUIRES_REVISION"]
        vf["requires_revision_share_excl_missing"] = round(
            vf["REQUIRES_REVISION"] / denom_excl_missing, 4) \
            if denom_excl_missing else None

        total_s = sum((r.get("draft") or {}).get("seconds", 0)
                      + ((r.get("critique") or {}).get("seconds", 0) or 0)
                      + ((r.get("revision") or {}).get("seconds", 0) or 0)
                      for r in rows)
        entry = {"cases": len(rows),
                 "cases_ok": sum(1 for r in rows if r.get("ok")),
                 "stages": stage_stats,
                 "total_seconds": round(total_s, 1),
                 "transitions": transition_counts(rows),
                 "revision_flags": vf,
                 "scored_vs_parsed_disagree": disagree,
                 "scored_n": scored_n}
        if domain == "housing":
            entry["statutes_truncated"] = sum(
                1 for r in rows if (r.get("meta") or {}).get(
                    "statutes_truncated"))
        summary[domain] = entry

    # housing within-question-group similarity of draft decisions
    path = OUT_DIR / "housing_results.jsonl"
    rows = [json.loads(l) for l in open(path, encoding="utf-8")
            if l.strip()] if path.exists() else []
    drafts = [(r["group"], (r.get("draft") or {}).get("decision"))
              for r in rows]
    drafts = [(g, d) for g, d in drafts if d in ("YES", "NO")]
    if drafts:
        ddf = pd.DataFrame(drafts, columns=["group", "decision"])
        agree = (ddf.groupby("group")["decision"]
                 .agg(lambda s: max(s.value_counts()) / len(s)).mean())
        y = (ddf["decision"] == "YES").astype(int).tolist()
        icc = _icc_oneway(y, ddf["group"].tolist())
        summary.setdefault("housing", {})["within_group"] = {
            "mean_modal_share": round(float(agree), 4),
            "icc_question_group": round(icc, 4),
            "n_groups": int(ddf["group"].nunique())}
    out = OUT_DIR / "summary.json"
    out.write_text(json.dumps(summary, indent=2))
    print(json.dumps(summary, indent=2))
    return summary


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)   # also created per-run below
    random.seed(SEED)
    np.random.seed(SEED)
    domains = sys.argv[1:] or list(DOMAINS)
    model, tok = load_model()
    for d in domains:
        run_domain(d, model, tok)
    summarize()


if __name__ == "__main__":
    main()
