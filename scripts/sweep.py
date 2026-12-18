import copy,numpy as np,dataclasses,common,json
from common import P,DATA,S
def run(p,D,**kw):
    q=copy.copy(p);q.cfg=dataclasses.replace(p.cfg,**kw);return q.run(D)
def err(o,Y): s=o["sent"]>=0;return 100*(o["sent"]!=Y)[s].mean()
if __name__=="__main__":
    for d,(D,Y) in DATA.items():
        print(d,"KAPPA sweep (rho .2): k, UG, BG, SASC, SASC critiqued share")
        for k in np.arange(0,1.01,.1):
            O=run(P[d],D,kappa=float(k)+1e-9);print(f"  {k:.1f} {err(O['B4'],Y):6.2f} {err(O['B6'],Y):6.2f} {err(O['B7'],Y):6.2f}  {O['B7']['rev'].mean():.3f} | AoD {err(O['B5'],Y):.2f} Alw {err(O['B3'],Y):.2f}")
        print(d,"RHO sweep (kappa .3): Alw UG BG AoD SASC, SASC crit, ref")
        for r in np.arange(0,.51,.05):
            O=run(P[d],D,rho=float(r)+1e-9);print(f"  {r:.2f} "+" ".join(f"{err(O[a],Y):6.2f}" for a in("B3","B4","B6","B5","B7"))+f"  {O['B7']['rev'].mean():.3f} {O['B7']['ref'].mean():.3f}")
