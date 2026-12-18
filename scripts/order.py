import numpy as np,common
from common import P,DATA,S
for d,(D,Y) in DATA.items():
    D=S.norm(D);n=len(Y);W={k:np.zeros(n) for k in S.ARMS};Q={k:np.zeros(n) for k in S.ARMS};K=1000;er={k:[] for k in S.ARMS}
    for s0 in range(K):
        o=np.random.RandomState(5000+s0).permutation(n);O=P[d].run(S.take(D,o))
        for k in S.ARMS: s=O[k]["sent"];W[k][o]+=(s>=0)&(s!=Y[o]);Q[k][o]+=s>=0;er[k].append(100*((s>=0)&(s!=Y[o])).sum()/(s>=0).sum())
    u,ix=np.unique(D["g"].astype(str),return_inverse=True);f=lambda x:np.bincount(ix,x/K,len(u));W={k:f(v) for k,v in W.items()};Q={k:f(v) for k,v in Q.items()};rs=np.random.RandomState(1)
    B=[np.bincount(rs.randint(0,len(u),len(u)),minlength=len(u)) for _ in range(4000)];R=lambda k,w:100*(w@W[k])/(w@Q[k]);one=np.ones(len(u));print(d)
    for k in("B3","B4","B6","B5"):
        x=[R("B7",w)-R(k,w) for w in B];dd=np.array(er["B7"])-np.array(er[k]);print(f"  SASC {R('B7',one):.2f} vs {k} {R(k,one):.2f}: {R('B7',one)-R(k,one):+.2f} [{np.percentile(x,2.5):+.2f},{np.percentile(x,97.5):+.2f}]  orders SASC lower {np.mean(dd<0):.3f} tie {np.mean(dd==0):.3f} | single-order diffs 2.5-97.5: {np.percentile(dd,2.5):+.2f} {np.percentile(dd,97.5):+.2f}")
    print("  sd",{k:round(np.std(er[k]),2) for k in er})
    print("RANGE",{k:[round(float(v),2) for v in (np.mean(er[k]),*np.percentile(er[k],[2.5,97.5]))] for k in er})
