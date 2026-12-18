"""Underwriting feasibility check, GPU part. Reuses sasc_run.py unchanged. Usage: python sasc_snorkel.py
No answers are on this machine. A draft can only be YES or NO, so every case is critiqued once for each draft.
Which draft applies is decided later, in scoring, by a cut fitted without the company's own group."""
import hashlib, json, os, shutil, sys
from pathlib import Path
import torch, transformers
import sasc_run as r
N, HASH = 65, "4e0b729724c7fe01"
CUT = {"uwyes": 1e9, "uwno": -1e9}                     # forces the draft: YES for every uwyes row, NO for every uwno row

def atomic(self, data, *a, **k):                         # a stop in the middle of a save can never damage the last good save
    tmp = self.with_name(self.name + ".part")
    with open(tmp, "w", encoding="utf-8") as f: f.write(data); f.flush(); os.fsync(f.fileno())
    os.replace(tmp, self); return len(data)
Path.write_text = atomic
DONE = ("draft", "shown", "critique", "revision")

def finish(out, recs):
    bad = [q["case_id"] for q in recs if "failed" in q or any(k not in q for k in DONE)]
    shutil.make_archive(str(out), "zip", str(out)); print(f"RUN FINISHED: {len(recs)-len(bad)} of {2*N} complete, {len(bad)} failed. Download {out.name}.zip" + (f"\nRun the same line again to retry: {bad[:5]}" if bad else "")); return bad

def main(out=None):
    raw = (r.DATA / "snorkel_cases.json").read_bytes()
    if hashlib.sha256(raw).hexdigest()[:16] != HASH: sys.exit("STOP: snorkel_cases.json is damaged, upload the package again")
    base = json.loads(raw); cases = [{**c, "case_id": f"{c['case_id']}|{d}", "domain": d, "_ref": ""} for d in CUT for c in base]
    if len({c["case_id"] for c in cases}) != 2 * N: sys.exit("STOP: wrong number of cases")
    for d in CUT: r.s.LABELS[d] = ["YES", "NO"]
    out = out or r.WORK / "run_snorkel"; out.mkdir(parents=True, exist_ok=True); p = out / "records.json"
    if p.exists():
        old = json.loads(p.read_text())
        if len(old) == 2 * N and (out / "timing.json").exists() and all("failed" not in q and all(k in q for k in DONE) for q in old): return finish(out, old)
        for q in old: q.pop("failed", None)              # finished steps are kept, failed ones get another try
        p.write_text(json.dumps(old))
    gpu = torch.cuda.get_device_name(0) if torch.cuda.is_available() else "none"
    (out / "versions.json").write_text(json.dumps(dict(python=sys.version.split()[0], torch=torch.__version__, transformers=transformers.__version__, gpu=gpu), indent=1))
    return finish(out, list(r.run(cases, CUT, "big", out).values()))

if __name__ == "__main__":
    from huggingface_hub import constants
    if not torch.cuda.is_available(): sys.exit("STOP: no GPU")
    if torch.cuda.get_device_properties(0).total_memory < 75e9: sys.exit("STOP: the GPU needs about 80 GB of memory")
    try: float((torch.ones(8, 8, device="cuda") @ torch.ones(8, 8, device="cuda")).sum())
    except Exception as err: sys.exit(f"STOP: this PyTorch cannot use this GPU, pick a newer template ({str(err)[:80]})")
    cache = Path(constants.HF_HUB_CACHE); cache.mkdir(parents=True, exist_ok=True); gb = lambda q: shutil.disk_usage(q).free / 1e9
    shutil.rmtree(r.WORK / "tmp_weights", ignore_errors=True)                                  # leftovers of a stopped run
    small = 0 if len(list((cache / "models--Qwen--Qwen2.5-7B-Instruct").glob("snapshots/*/*.safetensors"))) == 4 else 17
    need = {r.WORK: 12 + small} if cache.stat().st_dev == r.WORK.stat().st_dev else {cache: small, r.WORK: 12}
    for q, n in need.items():                                                                  # checked on every start, restarts included
        if gb(q) < n: sys.exit(f"STOP: {q} has {gb(q):.0f} GB free, need {n}")
    print(f"files OK | GPU: {torch.cuda.get_device_name(0)} | free disk GB: {gb(r.WORK):.0f} | torch {torch.__version__} | transformers {transformers.__version__}", flush=True); main()
