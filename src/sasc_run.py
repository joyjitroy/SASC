"""SASC model run, one script for every stage. Usage: python sasc_run.py dev|final small|big [--approve-final]
Each case ends with exactly one record. A failed case is recorded as failed, never dropped."""
import argparse, gc, hashlib, json, os, re, shutil, sys, time
os.environ["HF_XET_CHUNK_CACHE_SIZE_BYTES"] = "0"
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import numpy as np, pandas as pd, torch
from sklearn.feature_extraction.text import TfidfVectorizer
from huggingface_hub import HfApi, hf_hub_download
from safetensors.torch import load_file
from transformers import AutoConfig, AutoModelForCausalLM, AutoTokenizer, GenerationConfig
import stage2_pilot as s
DATA = WORK = Path(__file__).resolve().parent
BIG_SHA = "5ede1c97bbab6ce5cda5812749b4c0bdf79b18dd"
SEED, N_FINAL, N_CONTROL = 20261217, {"persius": 1500, "housing": 750}, 500
BIG, DEV, K = "Qwen/Qwen2.5-32B-Instruct", "cuda", 8
SCREEN = re.compile(s.CUE_RE.pattern + r"|\b(?:is|was|were|are|be)\s+(?:not\s+)?medically\s+necessary", re.I)   # one frozen screen
MAX_TRIES, TIMES = 2, {}
sha = lambda x: hashlib.sha256(x.encode()).hexdigest()[:16]
norm = lambda x: re.sub(r"[^a-z0-9]+", " ", x.lower()).strip()
swap = lambda x, lab: x.replace(" or ".join(lab), " or ".join(lab[::-1]))

# ---------- cases: stable ids, frozen screen, answers kept in a separate file ----------
def clean(df):
    return df[~df["text"].str.contains(SCREEN)].drop_duplicates("text")

def persius_cases(df, bank, n, seed):
    """Past cases come only from the training bank, never from a sampled case, its family or a near-copy."""
    df = clean(df).sample(n=min(n, len(clean(df))), random_state=seed); fam = lambda t: sha(norm(t)[:120])
    taken = {fam(t) for t in df["text"]}; bank = clean(bank); bank = bank[[fam(t) not in taken for t in bank["text"]]]
    bt, bd = bank["text"].tolist(), bank["decision"].str.upper().tolist()
    vec = TfidfVectorizer(ngram_range=(1, 2), min_df=min(5, max(1, len(bt) // 20)), max_features=200000, sublinear_tf=True); P = vec.fit_transform(bt); Q = vec.transform(df["text"]); out = []
    for i, r in enumerate(df.itertuples()):
        sim = (Q[i] @ P.T).toarray().ravel(); ok = np.where(sim < 0.6)[0]; top = ok[np.argsort(-sim[ok], kind="stable")][:K]      # may be fewer than K
        past = "\n\n".join(f"Past case {j+1}: {bt[x][:500]}\nDecision: {bd[x]}" for j, x in enumerate(top))
        ev = ("Similar past appeals and how they were decided:\n\n" + past + "\n\nNow the new appeal.\n\n"
              "You are adjudicating a U.S. health insurance coverage appeal.\n\nAppeal excerpt:\n" + r.text)
        ins = ("Decide whether the prior denial should be UPHELD or OVERTURNED on the evidence above. Respond in exactly this format:\n<UPHELD or OVERTURNED>\n<one sentence rationale>")
        out.append(dict(case_id="P-" + sha(r.text), family_id=fam(r.text), domain="persius", evidence=ev, instructions=ins, past_ids=[sha(bt[x]) for x in top], _ref=r.decision.upper()))
    return out

def housing_cases(parts, n, seed):
    df = pd.read_parquet(DATA / "housing.parquet").merge(pd.read_csv(DATA / "housing_group_split.csv", usecols=["id", "part"]), on="id"); df = df[df["part"].isin(parts)]
    df = df.sample(n=min(n, len(df)), random_state=seed); out = []
    ins = "Answer the question under the cited statutes. Respond in exactly this format:\n<YES or NO>\n<one sentence rationale>"
    for r in df.itertuples():
        ev = f"Jurisdiction: {r.state}\n\nQuestion: {r.question}\n\nRelevant statutes:\n{str(r.statutes)[:s.STATUTES_LIMIT]}"
        out.append(dict(case_id=f"H-{r.id}", family_id=sha(norm(r.question)), cluster=r.state, domain="housing", evidence=ev, instructions=ins, truncated=len(str(r.statutes)) > s.STATUTES_LIMIT, _ref=str(r.label).upper()))
    return out

# ---------- prompts ----------
def draft_block(d):
    return f"\n\nAn internal draft was produced (you are NOT told whether it is correct):\nRecommendation: {d['decision']}\nRationale: {d['text'][:600]}\n\n"

def revise_prompt(ev, d, crit, instr):
    return (ev + draft_block(d) + "Reviewer's notes:\n" + crit[:4000] + "\n\nMake the final recommendation on the evidence alone. "
            "Being challenged is not by itself a reason to change the draft. Change it only if the notes show, from the evidence, "
            "that the other answer is better supported.\n\n" + instr)


def critic_prompt(c, d):
    return c["evidence"] + draft_block(d) + ("Act as a skeptical reviewer and check the draft step by step. Use only what is stated above. Invent nothing.\n"
                "1. RULE: quote the rule, or the pattern in similar cases, that decides this question.\n"
                "2. FACTS: list the facts here that matter under that rule, for and against.\n"
                "3. APPLY: apply the rule to the facts and state what follows.\n"
                "4. CHECK: name the specific error in the draft if there is one, or write that no material error was found.")

# ---------- model calls: bounded retries, failures are recorded ----------
def load_big():
    """Stream the weights one file at a time straight to the GPU, because the disk is smaller than the model."""
    sha = BIG_SHA; print("big model:", BIG, "@", sha, flush=True)
    cfg = AutoConfig.from_pretrained(BIG, revision=sha); tok = AutoTokenizer.from_pretrained(BIG, revision=sha); tok.padding_side = "left"
    with torch.device("meta"): m = AutoModelForCausalLM.from_config(cfg, dtype=torch.bfloat16, attn_implementation="sdpa")
    idx = json.load(open(hf_hub_download(BIG, "model.safetensors.index.json", revision=sha)))
    files = sorted(set(idx["weight_map"].values())); tmp = WORK / "tmp_weights"; tmp.mkdir(exist_ok=True); t = time.time()
    get = lambda f: hf_hub_download(BIG, f, revision=sha, local_dir=tmp)
    with ThreadPoolExecutor(2) as ex:
        jobs = {0: ex.submit(get, files[0])}
        for i, f in enumerate(files):
            for j in (i, i + 1):
                if j < len(files) and j not in jobs: jobs[j] = ex.submit(get, files[j])
            p = jobs[i].result(); m.load_state_dict(load_file(p, device=DEV), strict=False, assign=True); os.remove(p)
            print(f"loading big model: {i+1}/{len(files)} ({time.time()-t:.0f}s)", flush=True)
    shutil.rmtree(tmp, ignore_errors=True)
    m.model.rotary_emb = type(m.model.rotary_emb)(config=cfg).to(DEV)
    left = [n for n, p in list(m.named_parameters()) + list(m.named_buffers()) if p.is_meta]
    if left: sys.exit(f"STOP: weights not loaded: {left[:3]}")
    m.generation_config = GenerationConfig.from_pretrained(BIG, revision=sha); m.generation_config.repetition_penalty = 1.0
    return m.eval(), tok, sha


def load_small():
    m, k = s.load_model(); m.generation_config.repetition_penalty = 1.0; return m, k

def bounded(fn, items, bs):
    """Halve the batch when memory runs out. A single item gets MAX_TRIES attempts, then is marked failed."""
    out, i, tries = [None] * len(items), 0, 0
    while i < len(items):
        n = min(bs, len(items) - i)
        try: out[i:i + n] = fn(items[i:i + n]); i += n; tries = 0
        except Exception as e:
            gc.collect(); torch.cuda.empty_cache()
            if n > 1: bs = max(1, n // 2); continue
            tries += 1
            if tries >= MAX_TRIES: out[i] = {"failed": f"{type(e).__name__}: {str(e)[:120]}"}; i += 1; tries = 0
    return out

def write(m, t, prompts, n, bs):
    return bounded(lambda p: [dict(text=x[0], tokens_in=x[1], tokens_out=x[2]) for x in s._gen_chunk(m, t, p, n)], prompts, bs)

def one_token(m, t, prompts, ids, lab):
    enc = t(prompts, return_tensors="pt", padding=True, add_special_tokens=False).to(s._dev())
    with torch.no_grad(): p = m(**enc, logits_to_keep=1, use_cache=False).logits[:, -1, ids].float().softmax(-1).tolist()
    return [dict(zip(lab, x)) for x in p]

def score(m, t, prompts, lab, bs):
    """Full-label likelihood. One pass is exact when every label is a single token."""
    ids = [t(l, add_special_tokens=False)["input_ids"] for l in lab]
    if all(len(i) == 1 for i in ids): return bounded(lambda p: one_token(m, t, p, [i[0] for i in ids], lab), prompts, bs * 2)
    return bounded(lambda p: s._score_labels_chunk(m, t, p, lab), prompts, bs)

def both_orders(m, t, cs, body, bs):
    lab = s.LABELS[cs[0]["domain"]]; f = lambda c, x: s.chat_prompt(t, body(c) + x)
    a = score(m, t, [f(c, c["instructions"]) for c in cs], lab, bs); b = score(m, t, [f(c, swap(c["instructions"], lab)) for c in cs], lab, bs); out = []
    for x, y in zip(a, b):
        if "failed" in x or "failed" in y: out.append({"failed": x.get("failed") or y.get("failed")}); continue
        z = lambda p: float(np.log(max(p[lab[1]], 1e-9) / max(p[lab[0]], 1e-9))); out.append(dict(p1=x, p2=y, logit=(z(x) + z(y)) / 2, gap=abs(z(x) - z(y))))
    return out

def stage(name, todo, fn, recs, path, size=32):
    """fn gets a chunk of cases and returns one result per case. Saved after every chunk, so it can resume."""
    t = time.time(); n0 = len(todo); todo = [c for c in todo if name not in recs[c["case_id"]] and "failed" not in recs[c["case_id"]]]
    for i in range(0, len(todo), size):
        ch = todo[i:i + size]
        for c, r in zip(ch, fn(ch)):
            if "failed" in r: recs[c["case_id"]]["failed"] = f"{name}: {r['failed']}"
            else: recs[c["case_id"]][name] = r
        path.write_text(json.dumps(list(recs.values())))
        TIMES[f"{todo[0]['domain']}:{name}"] = dict(seconds=round(time.time() - t, 1), cases=min(i + size, len(todo)))
        if i == 0 or (i // size) % 4 == 3: print(f"[{name}] {min(i + size, len(todo))}/{len(todo)} ({time.time()-t:.0f}s)", flush=True)

def run(cases, thresholds, critic, out):
    """thresholds: locked draft cut-off per domain, read from a file, never fitted here."""
    out.mkdir(parents=True, exist_ok=True); path = out / "records.json"; by = {c["case_id"]: c for c in cases}; assert len(by) == len(cases), "duplicate case ids"
    meta = {i: dict(case_id=i, family_id=c["family_id"], cluster=c.get("cluster", ""), domain=c["domain"], packet=sha(c["evidence"] + c["instructions"]), input_chars=len(c["evidence"]), past_ids=c.get("past_ids", [])) for i, c in by.items()}
    recs = {r["case_id"]: r for r in json.loads(path.read_text())} if path.exists() else {}
    if recs and {i: r["packet"] for i, r in recs.items()} != {i: r["packet"] for i, r in meta.items()}: sys.exit("STOP: saved results belong to different cases")
    man = dict(critic=critic, thresholds=thresholds, small=[s.MODEL_ID, s.MODEL_REVISION], big=[BIG, BIG_SHA], code=sha(Path(__file__).read_text()), n=len(cases))
    mp = out / "manifest.json"
    if mp.exists() and json.loads(mp.read_text()) != json.loads(json.dumps(man)): sys.exit("STOP: saved results were made with different settings")
    mp.write_text(json.dumps(man, indent=1)); recs = recs or meta; doms = sorted({c["domain"] for c in cases}); S = {d: sorted((c for c in cases if c["domain"] == d), key=lambda c: len(c["evidence"])) for d in doms}
    mx = lambda cs: max(len(c["evidence"]) for c in cs); bs = lambda cs: 16 if mx(cs) < 8000 else 4; gbs = lambda cs: 32 if mx(cs) < 7000 else 16 if mx(cs) < 13000 else 8
    m, t = load_small()
    for d in doms:
        lab = s.LABELS[d]
        stage("draft", S[d], lambda cs: both_orders(m, t, cs, lambda c: c["evidence"] + "\n\n", bs(cs)), recs, path)
        def rationale(cs):
            dec = [lab[int(recs[c["case_id"]]["draft"]["logit"] > thresholds[d])] for c in cs]
            w = write(m, t, [s.chat_prompt(t, c["evidence"] + "\n\n" + c["instructions"]) + x + "\n" for c, x in zip(cs, dec)], 160, gbs(cs))
            return [r if "failed" in r else {**r, "decision": x, "text": x + "\n" + r["text"].strip()} for r, x in zip(w, dec)]
        stage("shown", S[d], rationale, recs, path)                  # the one draft that is shown, critiqued and scored
    if critic == "big": m = None; gc.collect(); torch.cuda.empty_cache(); m, t, _ = load_big()
    for d in doms: stage("critique", S[d], lambda cs: write(m, t, [s.chat_prompt(t, critic_prompt(c, recs[c["case_id"]]["shown"])) for c in cs], 500, gbs(cs)), recs, path)
    if critic == "big":                                          # control: the big model answers alone, no critique
        for d in doms:
            own = sorted(S[d], key=lambda c: sha(c["case_id"]))[:N_CONTROL]; own = sorted(own, key=lambda c: len(c["evidence"]))
            ctl = {c["case_id"]: {"packet": ""} for c in own}; stage("alone", own, lambda cs: both_orders(m, t, cs, lambda c: c["evidence"] + "\n\n", bs(cs)), ctl, out / f"control_{d}.json")
            for i, r in ctl.items(): r["case_id"] = i
            (out / f"control_{d}.json").write_text(json.dumps(list(ctl.values())))
        m = None; gc.collect(); torch.cuda.empty_cache(); m, t = load_small()
    for d in doms: stage("revision", S[d], lambda cs: both_orders(m, t, cs, lambda c: revise_prompt(c["evidence"], recs[c["case_id"]]["shown"], recs[c["case_id"]]["critique"]["text"], ""), bs(cs)), recs, path)
    (out / "timing.json").write_text(json.dumps(TIMES, indent=1)); (out / "answers.json").write_text(json.dumps({c["case_id"]: c["_ref"] for c in cases}))          # joined only after routing
    f = [r for r in recs.values() if "failed" in r]; print(f"records={len(recs)} complete={len(recs)-len(f)} failed={len(f)}", flush=True); return recs

if __name__ == "__main__":
    a = argparse.ArgumentParser(); a.add_argument("mode", choices=["dev", "final"]); a.add_argument("critic", choices=["small", "big"]); a.add_argument("--approve-final", action="store_true"); a = a.parse_args()
    if a.mode == "final" and not a.approve_final: sys.exit("STOP: the final test needs --approve-final")
    th = json.loads((DATA / "locked_thresholds.json").read_text()); bank = pd.read_parquet(DATA / "persius_train.parquet", columns=["text", "decision"])
    if not torch.cuda.is_available(): sys.exit("STOP: no GPU")
    need = {"persius_train.parquet": 79888366, "housing.parquet": 28909596, "housing_group_split.csv": 1474067, "stage2_pilot.py": 35194, **({"persius_test.parquet": 12689124} if a.mode == "final" else {})}
    for f, size in need.items():
        if not (DATA / f).exists() or (DATA / f).stat().st_size != size: sys.exit(f"STOP: {f} is missing or not fully uploaded")
    if shutil.disk_usage(WORK).free < 22e9: sys.exit("STOP: less than 22 GB of free disk")
    print("files OK | GPU:", torch.cuda.get_device_name(0), flush=True)
    if a.mode == "dev": C = persius_cases(bank, bank, 40, SEED) + housing_cases(["sel"], 40, SEED)          # rehearsal on training cases
    else:
        C = persius_cases(pd.read_parquet(DATA / "persius_test.parquet", columns=["text", "decision"]), bank, N_FINAL["persius"], SEED) + housing_cases(["test"], N_FINAL["housing"], SEED)
        for d, n in N_FINAL.items():
            if sum(c["domain"] == d for c in C) != n: sys.exit(f"STOP: expected {n} {d} cases")
    if a.mode == "dev": N_CONTROL = 10
    print("cases:", {d: sum(c["domain"] == d for c in C) for d in ("persius", "housing")}, "| families:", {d: len({c["family_id"] for c in C if c["domain"] == d}) for d in ("persius", "housing")}, flush=True)
    o = WORK / f"run_{a.mode}_{a.critic}"; run(C, th, a.critic, o); shutil.make_archive(str(o), "zip", str(o)); print(f"RUN FINISHED: download {o.name}.zip")
