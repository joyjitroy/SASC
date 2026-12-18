import copy,dataclasses,numpy as np,common,glob,json
from common import P,DATA,S
def sent(a,b,rv,df): return np.where(df,-1,np.where(rv,b,a))
def e(s,Y): k=s>=0;return 100*(s[k]!=Y[k]).mean()
def boot(s1,s0,Y,g,R=4000):
    u,ix=np.unique(g,return_inverse=True);rs=np.random.RandomState(1);f=lambda x:np.bincount(ix,x.astype(float),len(u))
    n1,d1,n0,d0=[f(z) for z in((s1!=Y)&(s1>=0),s1>=0,(s0!=Y)&(s0>=0),s0>=0)];o=[]
    for _ in range(R): w=np.bincount(rs.randint(0,len(u),len(u)),minlength=len(u));o.append(100*((w@n1)/(w@d1)-(w@n0)/(w@d0)))
    return np.percentile(o,[2.5,97.5])
def rank(rv,t,n,c):
    df=np.zeros(n,bool)
    for st in range(0,n,c.batch): I=np.arange(st,min(st+c.batch,n));df[I[np.argsort(-t[I],kind="stable")[:int(c.rho*len(I))]]]=1
    return df
if __name__=="__main__":
    for d,(D,Y) in DATA.items():
        p=P[d];D=S.norm(D);E=p.est(D);n=len(Y);a,b=p.decide(D);g=D["g"].astype(str);rv,df=p.route("B7",E,n);base=sent(a,b,rv,df);print(d,"SASC %.2f crit %.3f lam %.3f"%(e(base,Y),rv.mean(),p.lam))
        def show(nm,s,r): lo,hi=boot(s,base,Y,g);print(f"  {nm:22s} {e(s,Y):6.2f} diff {e(s,Y)-e(base,Y):+.2f} [{lo:+.2f},{hi:+.2f}] crit {r.mean():.3f} same-critique {np.mean(r==rv):.3f}")
        for nm,ch in(("no harm",dict(h=0)),("no gain",dict(g=0)),("no withhold v",dict(v=0))):
            E2=dict(E);[E2.__setitem__(k,np.zeros(n)) for k in ch];r,f=p.route("B7",E2,n);show(nm,sent(a,b,r,f),r)
        for m in(.5,.75,1.25,1.5):
            q=copy.copy(p);q.lam=p.lam*m;r,f=q.route("B7",E,n);show(f"lambda x{m}",sent(a,b,r,f),r)
        rs=np.random.RandomState(7);er=[];S1=[]
        for _ in range(1000):
            r=np.zeros(n,bool)
            for st in range(0,n,50): I=np.arange(st,min(st+50,n));r[rs.choice(I,int(rv[I].sum()),replace=False)]=1
            s=sent(a,b,r,rank(r,np.where(r,E["r1"],E["r0"]),n,p.cfg));er.append(e(s,Y))
        print("  random critique mean %.2f [2.5-97.5 over draws %.2f %.2f] share of draws below SASC %.3f"%(np.mean(er),*np.percentile(er,[2.5,97.5]),np.mean(np.array(er)<=e(base,Y))))
        # reuse critique only for ranking (same r1), send the original draft
        show("rank only, draft sent",sent(a,a,rv,df),rv)
        # batch order
        er={k:[] for k in S.ARMS}
        for s0 in range(500):
            o=np.random.RandomState(1000+s0).permutation(n);T=S.take(D,o);O=p.run(T)
            for k in er: er[k].append(e(O[k]["sent"],Y[o]))
        print("  order:",{k:(round(np.mean(v),2),*np.round(np.percentile(v,[2.5,97.5]),2)) for k,v in er.items()}," SASC<AoD %.3f <UG %.3f <BG %.3f <Alw %.3f"%tuple(np.mean(np.array(er["B7"])<np.array(er[k])) for k in("B5","B4","B6","B3")))
        for bs in(10,25,50,100,250):
            q=copy.copy(p);q.cfg=dataclasses.replace(p.cfg,batch=bs);O=q.run(D);print("  batch",bs,{k:round(e(O[k]["sent"],Y),2) for k in S.ARMS if k!="B1"},O["B7"]["ref"].mean().round(3))
