"""Prints the main test results (Tables V and VI) from the stored outputs. CPU only."""
import numpy as np
from common import P, DATA, S

NAMES = dict(B1="Never-Critique", B3="Always-Critique", B4="Uncertainty-Gated", B5="Act-or-Defer", B6="Benefit-Gated", B7="SASC")
for d, (D, Y) in DATA.items():
    O = P[d].run(D)
    E = S.endpoints(O, Y, D["g"].astype(str))
    a, rv = P[d].decide(D)
    print(f"\n{d}: {len(Y)} test cases")
    print("  policy               critiqued  referred  error among sent [95% CI]   fixed/broken (critiqued)")
    for k in S.ARMS:
        o = O[k]; c = o["rev"] == 1
        fx, br = ((a != Y) & (rv == Y) & c).sum(), ((a == Y) & (rv != Y) & c).sum()
        print(f"  {NAMES[k]:20s} {c.mean():8.0%} {o['ref'].mean():9.0%}   {100*E[k][0]:5.1f} [{100*E[k][1]:.1f}, {100*E[k][2]:.1f}]        {fx} / {br}")
    for k in ("B3", "B4", "B5", "B6"):
        v = E[f"B7-{k}"]
        print(f"  SASC minus {NAMES[k]:18s} {100*v[0]:+.2f} [{100*v[1]:+.2f}, {100*v[2]:+.2f}] points")
