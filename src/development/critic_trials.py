import subprocess, sys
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
if gb < 25: sys.exit(f"STOP: only {gb:.0f} GB disk free, need 25")
print("files OK | GPU:", torch.cuda.get_device_name(0), "| free disk GB:", int(gb), flush=True)
sys.path.insert(0, str(HERE))
import stage2_pilot as s
s.DATA_DIR = HERE
s.GEN_BATCH = 16                                   # scoring batch; halves itself if memory is short
s.generate_batch.__defaults__ = (32,)              # writing batch; same

OUT = HERE / "critic_results"; OUT.mkdir(exist_ok=True)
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

def report(name, v, rows, t):
    lab = s.LABELS[name]; P = lambda q: np.array([r[q][lab[1]] for r in rows])
    Y = np.array([r["reference"].strip().upper() == lab[1] for r in rows]).astype(int); g = np.array([r["family_id"] for r in rows])
    d, r = (lg(P("draft_probs")) + lg(P("swapped_probs"))) / 2, (lg(P("rev_probs")) + lg(P("rev_swapped"))) / 2
    m = []
    for seed in range(5):
        qd, qr = cvp(d[:, None], Y, g, seed), cvp(r[:, None], Y, g, seed); a, b = (qd > .5) == Y, (qr > .5) == Y
        low = np.argsort(np.abs(qd - .5))[:len(Y) // 2]; both = (cvp(np.c_[d, r], Y, g, seed) > .5) == Y
        m.append([a.mean(), b.mean(), both.mean(), (~a & b).sum(), (a & ~b).sum(), a[low].mean(), b[low].mean(), (~a & b)[low].sum(), (a & ~b)[low].sum()])
    m = np.mean(m, 0)
    print(f"\nRESULT {name} | {v}: n={len(Y)} ({time.time()-t:.0f}s)\n  all:    draft={m[0]:.3f} after={m[1]:.3f} combined={m[2]:.3f} fixed={m[3]:.0f} broken={m[4]:.0f}"
          f"\n  unsure: draft={m[5]:.3f} after={m[6]:.3f} fixed={m[7]:.0f} broken={m[8]:.0f}"
          f"\n  AUC draft={roc_auc_score(Y, d):.3f} after={roc_auc_score(Y, r):.3f} | critic tokens={np.mean([x['critic_tokens'] for x in rows]):.0f}", flush=True)

def run(name, cases, v, bs):
    t, rows, failed, lab, past = time.time(), [], 0, s.LABELS[name], old(name)
    ev = {c.case_id: c.evidence for c in cases}
    if v == "check+more cases": ev = {c.case_id: "More similar past appeals:\n\n" + EXTRA[c.case_id] + "\n\n" + c.evidence for c in cases}
    print(f"\n[{name} | {v}] {len(cases)} cases", flush=True)
    with open(OUT / f"{name}_{re.sub('[^a-z]+', '_', v)}.jsonl", "w") as fh:
        for i in range(0, len(cases), B):
            ch = [c for c in cases[i:i + B] if c.case_id in past]
            try:
                cr = s._run_stage_batch(model, tok, [replace(c, labels=[]) for c in ch],
                                        lambda c: critic_prompt(v, ev[c.case_id], past[c.case_id]["draft"]), "critique")
                if not all(k["ok"] for k in cr): raise RuntimeError(str([k["error"] for k in cr if not k["ok"]][:1]))
                sw = lambda x: x.replace(" or ".join(lab), " or ".join(lab[::-1]))
                pr = [revise_prompt(ev[c.case_id], past[c.case_id]["draft"], k["text"], c.instructions) for c, k in zip(ch, cr)]
                ps = [revise_prompt(ev[c.case_id], past[c.case_id]["draft"], k["text"], sw(c.instructions)) for c, k in zip(ch, cr)]
                r1 = s.score_labels_batch(model, tok, [s.chat_prompt(tok, p) for p in pr], lab, batch_size=bs)
                r2 = s.score_labels_batch(model, tok, [s.chat_prompt(tok, p) for p in ps], lab, batch_size=bs)
                for c, k, x, y in zip(ch, cr, r1, r2):
                    o = past[c.case_id]
                    if o["reference"] != c.reference or o["family_id"] != c.family_id: sys.exit("STOP: cases do not match the pilot")
                    rows.append({"case_id": c.case_id, "family_id": c.family_id, "reference": c.reference, "critic": v, "draft_probs": o["draft"]["probs"],
                                 "swapped_probs": o["swapped_probs"], "critique": k["text"], "critic_tokens": k["gen_tokens"], "rev_probs": x, "rev_swapped": y})
                    fh.write(json.dumps(rows[-1]) + "\n")
                fh.flush()
            except Exception:
                failed += len(ch); print(traceback.format_exc()[-400:]); gc.collect(); torch.cuda.empty_cache()
            if i == 0 or (i // B) % 4 == 3: print(f"[{name} | {v}] {min(i + B, len(cases))}/{len(cases)} ({time.time()-t:.0f}s)", flush=True)
    report(name, v, rows, t); print(f"saved={len(rows)} failed={failed}", flush=True)

persius = add_past_cases(s.build_persius_cases()); housing = sorted(s.build_housing_cases(), key=lambda c: len(c.packet))
old("persius"); old("housing")
model, tok = s.load_model()
run("housing", housing, "step check", 8)
run("persius", persius, "step check", 16)
run("housing", housing, "two-sided", 8)
run("persius", persius, "two-sided", 16)
run("persius", persius, "check+more cases", 16)
shutil.copy(HERE / "log2.txt", OUT) if (HERE / "log2.txt").exists() else None
shutil.make_archive(str(HERE / "results2"), "zip", str(HERE), "critic_results")
print("\nCRITIC TEST FINISHED")
