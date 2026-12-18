import os, subprocess, sys
os.environ["HF_XET_CHUNK_CACHE_SIZE_BYTES"] = "0"
subprocess.run([sys.executable, "-m", "pip", "install", "-q", "--break-system-packages", "transformers", "accelerate", "pandas", "pyarrow", "scikit-learn"], check=True)
import json, time, re, gc, shutil, traceback, numpy as np, pandas as pd, torch
from dataclasses import replace
from pathlib import Path
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import cross_val_predict, StratifiedKFold

HERE = Path(__file__).resolve().parent
T0, LIMIT = time.time(), 6 * 3600
SIZES = {"persius_train.parquet": 79888366, "housing.parquet": 28909596, "housing_group_split.csv": 1474067,
         "snorkel_train.parquet": 2392324, "stage2_pilot.py": 35194}
for n, size in SIZES.items():
    p = HERE / n
    if not p.exists(): sys.exit(f"STOP: {n} is missing")
    if p.stat().st_size != size: sys.exit(f"STOP: {n} is incomplete, upload it again")
if not torch.cuda.is_available(): sys.exit("STOP: no GPU found")
gb = shutil.disk_usage(Path.home()).free / 1e9
if gb < 22: sys.exit(f"STOP: only {gb:.0f} GB disk free, need 22")
print("files OK | GPU:", torch.cuda.get_device_name(0), "| free disk GB:", int(gb), flush=True)
sys.path.insert(0, str(HERE))
import stage2_pilot as s
s.DATA_DIR = HERE
s.GEN_BATCH = 16                                   # scoring batch; halves itself if memory is short
s.generate_batch.__defaults__ = (32,)              # writing batch; same

OUT = HERE / "final_critic_results"; OUT.mkdir(exist_ok=True)
s.SAMPLES = {"persius": 500, "housing": 300, "snorkel": 10}
# also drop texts that state the conclusion ("was medically necessary")
s.CUE_RE = re.compile(s.CUE_RE.pattern + r"|\b(?:is|was|were|are|be)\s+(?:not\s+)?medically\s+necessary", re.I)

def add_past_cases(cases, K=8):
    global EXTRA; EXTRA = {}
    head = "Appeal excerpt:\n"
    texts = [c.evidence.split(head, 1)[1] for c in cases]
    pool = pd.read_parquet(s.DATA_DIR / "persius_train.parquet", columns=["text", "decision"])
    pool = pool[~pool["text"].str.contains(s.CUE_RE)].drop_duplicates("text")
    pool = pool[~pool["text"].isin(set(texts))]
    pt, dec = pool["text"].tolist(), pool["decision"].str.upper().tolist()
    vec = TfidfVectorizer(ngram_range=(1, 2), min_df=5, max_features=200000, sublinear_tf=True)
    P = vec.fit_transform(pt); Q = vec.transform(texts); out = []
    for i, c in enumerate(cases):
        sim = (Q[i] @ P.T).toarray().ravel(); sim[sim >= 0.6] = -1     # drop near-copies
        order = np.argsort(-sim)[:2 * K]; top = order[:K]
        EXTRA[c.case_id] = "\n\n".join(f"Further past case {n+1}: {pt[j][:500]}\nDecision: {dec[j]}" for n, j in enumerate(order[K:]))
        past = "\n\n".join(f"Past case {n+1}: {pt[j][:500]}\nDecision: {dec[j]}" for n, j in enumerate(top))
        vote = float(np.mean([dec[j] == "OVERTURNED" for j in top]))
        out.append(replace(c, evidence="Similar past appeals and how they were decided:\n\n" + past
                           + "\n\nNow the new appeal.\n\n" + c.evidence, meta={**c.meta, "past_vote": vote}))
    return out


s.MAX_NEW["critique"] = 500
B = 32
lg = lambda p: np.log(np.clip(p, 1e-6, 1 - 1e-6) / (1 - np.clip(p, 1e-6, 1 - 1e-6)))

def old(name):
    f = HERE / "pilot_results" / f"{name}.jsonl"
    if not f.exists(): sys.exit(f"STOP: {f} is missing")
    return {r["case_id"]: r for r in map(json.loads, open(f))}

def draft_block(d):
    return f"\n\nAn internal draft was produced (you are NOT told whether it is correct):\nRecommendation: {d['decision']}\nRationale: {d['text'][:600]}\n\n"

def critic_prompt(v, ev, d):
    if v == "two-sided":
        task = ("Act as an adversarial reviewer who must be fair to both sides. Use only facts and rules stated above and quote them. "
                "Invent nothing.\nCASE AGAINST THE DRAFT: up to 3 points, strongest first.\nCASE FOR THE DRAFT: up to 3 points, strongest first.\n"
                "DECISIVE POINT: the single fact or rule that matters most, and which side it supports.")
    else:
        task = ("Act as a skeptical reviewer and check the draft step by step. Use only what is stated above. Invent nothing.\n"
                "1. RULE: quote the rule, or the pattern in similar cases, that decides this question.\n"
                "2. FACTS: list the facts here that matter under that rule, for and against.\n"
                "3. APPLY: apply the rule to the facts and state what follows.\n"
                "4. CHECK: name the specific error in the draft if there is one, or write that no material error was found.")
    return ev + draft_block(d) + task

def revise_prompt(ev, d, crit, instr):
    return (ev + draft_block(d) + "Reviewer's notes:\n" + crit[:4000] + "\n\nMake the final recommendation on the evidence alone. "
            "Being challenged is not by itself a reason to change the draft. Change it only if the notes show, from the evidence, "
            "that the other answer is better supported.\n\n" + instr)

def cvp(x, y, g, seed):
    u = np.unique(g); f = dict(zip(u, np.random.RandomState(seed).permutation(len(u)) % 5)); k = np.array([f[i] for i in g])
    o = np.zeros(len(y))
    for i in range(5):
        if y[k != i].min() == y[k != i].max(): o[k == i] = y[k != i].mean()
        else: o[k == i] = LogisticRegression().fit(x[k != i], y[k != i]).predict_proba(x[k == i])[:, 1]
    return o


from concurrent.futures import ThreadPoolExecutor
from huggingface_hub import HfApi, hf_hub_download
from safetensors.torch import load_file
from transformers import AutoConfig, AutoModelForCausalLM, AutoTokenizer, GenerationConfig
BIG, N_PERSIUS, DEV = "Qwen/Qwen2.5-32B-Instruct", 250, "cuda"

def load_big():
    """Stream the weights one file at a time straight to the GPU, because the disk is smaller than the model."""
    sha = HfApi().model_info(BIG).sha; print("big model:", BIG, "@", sha, flush=True)
    cfg = AutoConfig.from_pretrained(BIG, revision=sha); tok = AutoTokenizer.from_pretrained(BIG, revision=sha); tok.padding_side = "left"
    with torch.device("meta"): m = AutoModelForCausalLM.from_config(cfg, dtype=torch.bfloat16, attn_implementation="sdpa")
    idx = json.load(open(hf_hub_download(BIG, "model.safetensors.index.json", revision=sha)))
    files = sorted(set(idx["weight_map"].values())); tmp = HERE / "tmp_weights"; tmp.mkdir(exist_ok=True); t = time.time()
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

def first_token_probs(m, tok, prompts, labels):
    """One pass per prompt: compare the first token of each answer."""
    ids = [tok(l, add_special_tokens=False)["input_ids"][0] for l in labels]; assert len(set(ids)) == len(labels)
    out, i, bs = [], 0, 16
    while i < len(prompts):
        try:
            enc = tok(prompts[i:i + bs], return_tensors="pt", padding=True, add_special_tokens=False).to(DEV)
            with torch.no_grad(): lo = m(**enc, logits_to_keep=1, use_cache=False).logits[:, -1, ids].float().softmax(-1).tolist()
            out += [dict(zip(labels, x)) for x in lo]; i += bs
        except torch.cuda.OutOfMemoryError:
            torch.cuda.empty_cache(); bs = max(1, bs // 2)
    return out

swap = lambda x, lab: x.replace(" or ".join(lab), " or ".join(lab[::-1]))

def metrics(name, title, rows, dk, rk):
    lab = s.LABELS[name]; L = lambda ks: np.mean([lg(np.array([r[k][lab[1]] for r in rows])) for k in ks], 0)
    Y = np.array([r["reference"].strip().upper() == lab[1] for r in rows]).astype(int); g = np.array([r["family_id"] for r in rows])
    d, r = L(dk), L(rk); m = []
    for seed in range(10):
        qd, qr = cvp(d[:, None], Y, g, seed), cvp(r[:, None], Y, g, seed); a, b = (qd > .5) == Y, (qr > .5) == Y
        low = np.argsort(np.abs(qd - .5))[:len(Y) // 2]
        m.append([a.mean(), b.mean(), (~a & b).sum(), (a & ~b).sum(), a[low].mean(), b[low].mean(), (~a & b)[low].sum(), (a & ~b)[low].sum()])
    m = np.mean(m, 0)
    print(f"  {title:34s} all {m[0]:.3f}->{m[1]:.3f} fixed={m[2]:.0f} broken={m[3]:.0f} | unsure {m[4]:.3f}->{m[5]:.3f} fixed={m[6]:.0f} broken={m[7]:.0f} | AUC {roc_auc_score(Y, d):.3f}->{roc_auc_score(Y, r):.3f}", flush=True)

persius = sorted(add_past_cases(s.build_persius_cases())[:N_PERSIUS], key=lambda c: len(c.packet))
housing = sorted(s.build_housing_cases(), key=lambda c: len(c.packet))
past = {"persius": old("persius"), "housing": old("housing")}
for n, cs in (("persius", persius), ("housing", housing)):
    for c in cs:
        o = past[n].get(c.case_id)
        if o and (o["reference"] != c.reference or o["family_id"] != c.family_id): sys.exit("STOP: cases do not match the pilot")

def load_small():
    m, k = s.load_model(); print("small model repetition penalty was", m.generation_config.repetition_penalty, "-> 1.0", flush=True)
    m.generation_config.repetition_penalty = 1.0      # the default silently changed the written answers
    return m, k

def batches(cases):
    i = 0
    while i < len(cases):
        n = 32 if len(cases[min(i + 31, len(cases) - 1)].packet) < 12000 else 16
        yield cases[i:i + n]; i += n

def small_revise(name, cases, notes):
    lab, out = s.LABELS[name], {}
    for ch in batches(cases):
        f = lambda c, ins: s.chat_prompt(tok, revise_prompt(c.evidence, DR[name][c.case_id], notes[c.case_id], ins))
        x = s.score_labels_batch(model, tok, [f(c, c.instructions) for c in ch], lab, batch_size=8)
        y = s.score_labels_batch(model, tok, [f(c, swap(c.instructions, lab)) for c in ch], lab, batch_size=8)
        for c, u, v in zip(ch, x, y): out[c.case_id] = (u, v)
    return out

SETS = {"housing": housing, "persius": persius}
model, tok = load_small()
# self-check: the answer the model writes must match the answer we score
bad = tot = 0
for name, cases in SETS.items():
    ch = cases[:48]; w = s.generate_batch(model, tok, [s.chat_prompt(tok, c.packet) for c in ch], 8)
    for c, k in zip(ch, w):
        p = past[name][c.case_id]["draft"]["probs"]; tot += 1; bad += not k[0].strip().upper().startswith(max(p, key=p.get))
print(f"self-check: written answer matches scored answer in {tot-bad}/{tot}", flush=True)
if bad > 0.05 * tot: sys.exit("STOP: self-check failed")
# one consistent draft per case: calibrated decision + a reason written for that decision
DR, SMALL = {}, {}
for name, cases in SETS.items():
    t, lab, rs = time.time(), s.LABELS[name], list(past[name].values())
    z = np.mean([lg(np.array([r["draft"]["probs"][lab[1]] for r in rs])), lg(np.array([r["swapped_probs"][lab[1]] for r in rs]))], 0)
    q = cvp(z[:, None], np.array([r["reference"].upper() == lab[1] for r in rs]).astype(int), np.array([r["family_id"] for r in rs]), 0)
    dec = {r["case_id"]: lab[int(v > .5)] for r, v in zip(rs, q)}; DR[name] = {}; notes = {}
    for ch in batches(cases):
        w = s.generate_batch(model, tok, [s.chat_prompt(tok, c.packet) + dec[c.case_id] + "\n" for c in ch], 160)
        for c, k in zip(ch, w): DR[name][c.case_id] = {"decision": dec[c.case_id], "text": dec[c.case_id] + "\n" + k[0].strip()}
        w = s.generate_batch(model, tok, [s.chat_prompt(tok, critic_prompt("step check", c.evidence, DR[name][c.case_id])) for c in ch], 500)
        for c, k in zip(ch, w): notes[c.case_id] = k[0]
    rv = small_revise(name, cases, notes)
    SMALL[name] = {i: {"small_critique": notes[i], "fixrev_1": rv[i][0], "fixrev_2": rv[i][1], "draft": DR[name][i]} for i in rv}
    rows = [{"reference": c.reference, "family_id": c.family_id, "small_1": past[name][c.case_id]["draft"]["probs"], "small_2": past[name][c.case_id]["swapped_probs"], **SMALL[name][c.case_id]} for c in cases]
    (OUT / f"{name}_small.json").write_text(json.dumps([{"case_id": c.case_id, **r} for c, r in zip(cases, rows)]))
    print(f"\nRESULT {name} | small critic, mistake fixed: n={len(rows)} ({time.time()-t:.0f}s)")
    metrics(name, "small draft -> small critic", rows, ("small_1", "small_2"), ("fixrev_1", "fixrev_2"))
model = None; gc.collect(); torch.cuda.empty_cache()
big, btok, sha = load_big()
DATA = {}
for name, cases in (("housing", housing), ("persius", persius)):
    lab, t, rows, i = s.LABELS[name], time.time(), [], 0
    cases = [c for c in cases if c.case_id in past[name]]; print(f"\n[{name}] big model on {len(cases)} cases", flush=True)
    while i < len(cases):
        n = 32 if len(cases[min(i + 31, len(cases) - 1)].packet) < 6000 else 16 if len(cases[min(i + 15, len(cases) - 1)].packet) < 12000 else 8
        ch = cases[i:i + n]; i += n; D = {c.case_id: DR[name][c.case_id] for c in ch}
        try:
            P = lambda f: [s.chat_prompt(btok, f(c)) for c in ch]
            d1 = first_token_probs(big, btok, P(lambda c: c.packet), lab)
            d2 = first_token_probs(big, btok, P(lambda c: c.evidence + "\n\n" + swap(c.instructions, lab)), lab)
            cr = s.generate_batch(big, btok, P(lambda c: critic_prompt("step check", c.evidence, D[c.case_id])), 500, n)
            C = {c.case_id: k[0] for c, k in zip(ch, cr)}
            r1 = first_token_probs(big, btok, P(lambda c: revise_prompt(c.evidence, D[c.case_id], C[c.case_id], c.instructions)), lab)
            r2 = first_token_probs(big, btok, P(lambda c: revise_prompt(c.evidence, D[c.case_id], C[c.case_id], swap(c.instructions, lab))), lab)
            for j, c in enumerate(ch):
                o = past[name][c.case_id]
                rows.append({"case_id": c.case_id, "family_id": c.family_id, "reference": c.reference, "small_1": o["draft"]["probs"], "small_2": o["swapped_probs"],
                             "big_1": d1[j], "big_2": d2[j], "critique": cr[j][0], "critic_in": cr[j][1], "critic_tokens": cr[j][2], "bigrev_1": r1[j], "bigrev_2": r2[j], "big_model": sha})
        except Exception:
            print(traceback.format_exc()[-400:]); gc.collect(); torch.cuda.empty_cache()
        (OUT / f"{name}.json").write_text(json.dumps(rows))
        print(f"[{name}] {min(i, len(cases))}/{len(cases)} ({time.time()-t:.0f}s)", flush=True)
    DATA[name] = (cases, rows); print(f"\nRESULT {name} | big model: n={len(rows)} failed={len(cases)-len(rows)}")
    metrics(name, "small draft -> big critic decides", rows, ("small_1", "small_2"), ("bigrev_1", "bigrev_2"))
    metrics(name, "small draft -> big model alone", rows, ("small_1", "small_2"), ("big_1", "big_2"))
big = None; gc.collect(); torch.cuda.empty_cache()
print("\nnow the small model revises, using the big model's critiques", flush=True)
model, tok = load_small()
for name, (cases, rows) in DATA.items():
    t, by = time.time(), {r["case_id"]: r for r in rows}; cs = [c for c in cases if c.case_id in by]
    rv = small_revise(name, cs, {i: r["critique"] for i, r in by.items()})
    for i, r in by.items(): r["smallrev_1"], r["smallrev_2"] = rv[i]; r.update(SMALL[name][i])
    (OUT / f"{name}.json").write_text(json.dumps(rows)); print(f"\nRESULT {name} | small model revises: n={len(rows)} ({time.time()-t:.0f}s)")
    metrics(name, "small draft -> small after big critic", rows, ("small_1", "small_2"), ("smallrev_1", "smallrev_2"))
if (HERE / "log3.txt").exists(): shutil.copy(HERE / "log3.txt", OUT)
shutil.make_archive(str(HERE / "results3"), "zip", str(HERE), "final_critic_results")
print("\nFINAL CRITIC TEST FINISHED")
