"""Shared loader for the analysis scripts. Runs on a CPU, no model calls.

Fits each domain's policy on the stored training outputs, then loads the stored test outputs.
The fitted values are checked against config/policy.json, the values used in the paper."""
import json, sys
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
import sasc_eval as S  # noqa: E402

RES = ROOT / "results"
FINAL = RES / "final_test"
CFG = json.loads((ROOT / "config" / "policy.json").read_text())


def fit_policy(domain):
    D = S.load(str(RES / "training" / f"{domain}.json"), domain, ("smallrev_1", "smallrev_2"))
    return S.Policy(D, S.Cfg(**CFG["limits"]), 0)


P = {d: fit_policy(d) for d in ("persius", "housing")}
for d, p in P.items():
    want = CFG["policy"][d]
    got = dict(draft_cut=p.td, revision_cut=p.tr, lam=p.lam)
    if any(abs(got[k] - want[k]) > 1e-9 for k in want):
        sys.exit(f"STOP: refitted {d} policy {got} differs from config/policy.json {want}")

REC = {r["case_id"]: r for r in json.loads((FINAL / "records.json").read_text())}
DATA = {}
for d in ("persius", "housing"):
    D = S.load_run(str(FINAL), d)
    DATA[d] = (D, S.join(D, str(FINAL), d))
