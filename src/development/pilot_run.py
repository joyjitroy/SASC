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

OUT = HERE / "pilot_results"; OUT.mkdir(exist_ok=True)
s.SAMPLES = {"persius": 500, "housing": 300, "snorkel": 10}
# also drop texts that state the conclusion ("was medically necessary")
s.CUE_RE = re.compile(s.CUE_RE.pattern + r"|\b(?:is|was|were|are|be)\s+(?:not\s+)?medically\s+necessary", re.I)

def add_past_cases(cases, K=8):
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
        top = np.argsort(-sim)[:K]
        past = "\n\n".join(f"Past case {n+1}: {pt[j][:500]}\nDecision: {dec[j]}" for n, j in enumerate(top))
        vote = float(np.mean([dec[j] == "OVERTURNED" for j in top]))
        out.append(replace(c, evidence="Similar past appeals and how they were decided:\n\n" + past
                           + "\n\nNow the new appeal.\n\n" + c.evidence, meta={**c.meta, "past_vote": vote}))
    return out

def calib(p, Y):
    p = np.clip(np.array(p), 1e-6, 1 - 1e-6); x = np.log(p / (1 - p)).reshape(-1, 1)
    cv = StratifiedKFold(5, shuffle=True, random_state=0)
    return cross_val_predict(LogisticRegression(), x, Y, cv=cv, method="predict_proba")[:, 1]

def counts(a, b, Y):
    a, b = (np.array(a) > .5) == Y, (np.array(b) > .5) == Y
    return f"fixed={int((~a & b).sum())} broken={int((a & ~b).sum())} draft={a.mean():.3f} after={b.mean():.3f}"

def report(name, rows, t):
    lab = s.LABELS[name]
    Y = np.array([r["reference"].strip().upper() == lab[1] for r in rows])
    if min(Y.sum(), (~Y).sum()) < 5: return
    a, b = [r["draft"]["probs"][lab[1]] for r in rows], [r["revision_probs"][lab[1]] for r in rows]
    qa, qb = calib(a, Y), calib(b, Y); order = np.argsort(np.abs(qa - .5)); low = order[:len(Y) // 2]
    conf = order[-(len(Y) // 4):]
    print(f"\nRESULT {name}: n={len(Y)} guess={max(Y.mean(), 1 - Y.mean()):.3f} ({time.time()-t:.0f}s)")
    print("  raw:             ", counts(a, b, Y))
    print("  calibrated:      ", counts(qa, qb, Y))
    print("  unsure half only:", counts(qa[low], qb[low], Y[low]))
    print(f"  most confident 25% of drafts: accuracy={((qa[conf] > .5) == Y[conf]).mean():.3f}")
    print(f"  AUC draft={roc_auc_score(Y, a):.3f} after={roc_auc_score(Y, b):.3f}", flush=True)

B = 32
def run(name, cases, bs):
    t, rows, failed, lab = time.time(), [], 0, s.LABELS[name]
    print(f"\n[{name}] {len(cases)} cases", flush=True)
    with open(OUT / f"{name}.jsonl", "w") as fh:
        for i in range(0, len(cases), B):
            if time.time() - T0 > LIMIT: print("time limit reached, results so far are saved"); break
            ch = cases[i:i + B]
            try:
                dr = s._run_stage_batch(model, tok, ch, s._draft_prompt, "draft")
                D = {c.case_id: d for c, d in zip(ch, dr) if d["ok"]}
                failed += len(ch) - len(D); ch = [c for c in ch if c.case_id in D]
                cr = s._run_stage_batch(model, tok, [replace(c, labels=[]) for c in ch],
                                        lambda c: s._critic_prompt(c, D[c.case_id]), "critique")
                K = {c.case_id: k for c, k in zip(ch, cr) if k["ok"]}
                failed += len(ch) - len(K); ch = [c for c in ch if c.case_id in K]
                # consistency check: same question with the two answer options swapped
                sw = [s.chat_prompt(tok, c.evidence + "\n\n" + c.instructions.replace(
                      " or ".join(lab), " or ".join(lab[::-1]))) for c in ch] if lab else []
                sp = s.score_labels_batch(model, tok, sw, lab, batch_size=bs) if lab else [{} for _ in ch]
                rp = [s.chat_prompt(tok, s._revision_prompt(c, D[c.case_id], K[c.case_id])) for c in ch]
                rv = s.score_labels_batch(model, tok, rp, lab, batch_size=bs) if lab else [{} for _ in ch]
                for c, r, w in zip(ch, rv, sp):
                    row = {"case_id": c.case_id, "group": c.group, "cluster": c.cluster, "family_id": c.family_id,
                           "meta": c.meta, "input_chars": len(c.packet), "reference": c.reference,
                           "draft": D[c.case_id], "critique": K[c.case_id], "revision_probs": r, "swapped_probs": w}
                    rows.append(row); fh.write(json.dumps(row) + "\n")
                fh.flush()
            except Exception:
                failed += len(ch); print(traceback.format_exc()[-400:]); gc.collect(); torch.cuda.empty_cache()
            n = min(i + B, len(cases))
            print(f"[{name}] {n}/{len(cases)} ({time.time()-t:.0f}s)", flush=True)
            if name == "persius" and i // B in (5, 10): report(name, rows, t)
    if lab: report(name, rows, t)
    print(f"[{name}] saved={len(rows)} failed={failed}", flush=True)

persius = add_past_cases(s.build_persius_cases()); housing = sorted(s.build_housing_cases(), key=lambda c: len(c.packet)); snorkel = s.build_snorkel_cases()
print("cases:", len(persius), len(housing), len(snorkel), "| model:", s.MODEL_ID, s.MODEL_REVISION[:12], flush=True)
model, tok = s.load_model()
run("persius", persius, 16)
run("housing", housing, 8)
run("snorkel", snorkel, 2)
print("\nPILOT FINISHED")
