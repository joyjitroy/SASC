"""SASC evaluation. Policy is fitted on one set of cases, frozen, then applied without seeing answers."""
import json,sys,numpy as np,warnings;warnings.filterwarnings("ignore")
from dataclasses import dataclass,asdict
from sklearn.linear_model import LogisticRegression,Ridge
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
LAB={"persius":("UPHELD","OVERTURNED"),"housing":("YES","NO")};ARMS=("B1","B3","B4","B5","B6","B7")
@dataclass(frozen=True)
class Cfg: rho:float=.20;kappa:float=.30;mu:float=.01;batch:int=50
lg=lambda p:np.log(np.clip(p,1e-6,1-1e-6)/(1-np.clip(p,1e-6,1-1e-6)))
def folds(g,s,n=5):
    u=np.unique(g);f=dict(zip(u,np.random.RandomState(s).permutation(len(u))%n));return np.array([f[i] for i in g])
class M:                                               # small model that survives one-class data
    def __init__(s,X,y,kind="p",C=.3):
        y=np.asarray(y,float);s.c=y.mean() if kind=="p" and (len(set(y))<2) else None
        if s.c is None: s.m=make_pipeline(StandardScaler(),LogisticRegression(C=C) if kind=="p" else Ridge(10.)).fit(X,y)
        s.k=kind
    def __call__(s,X): return np.full(len(X),s.c) if s.c is not None else s.m.predict_proba(X)[:,1] if s.k=="p" else s.m.predict(X)
def load(path,d,rk):
    raw=json.load(open(path)) if path.endswith(".json") else [json.loads(l) for l in open(path)];a,b=LAB[d];out=[]
    for r in raw:
        ref=r["reference"].strip().upper()
        if ref not in (a,b): raise ValueError(f"unknown reference {ref!r} in {r['case_id']}")
        k=("small_1","small_2") if "small_1" in r else (None,"swapped_probs");P=lambda x:(r["draft"]["probs"] if x is None else r[x])[b]
        d1,d2=lg(P(k[0])),lg(P(k[1]));rv=np.mean([lg(r[x][b]) for x in rk])
        if not np.isfinite([d1,d2,rv]).all(): raise ValueError(r["case_id"])
        shown=r["draft"].get("decision") if "small_1" in r and "draft" in r else None
        out.append((r["case_id"],r.get("family_id"),ref==b,(d1+d2)/2,abs(d1-d2),rv,-1 if shown is None else int(shown==b)))
    c=list(zip(*out));return dict(id=np.array(c[0]),g=np.array(c[1]),Y=np.array(c[2]).astype(int),d=np.array(c[3]),dis=np.array(c[4]),r=np.array(c[5]),shown=np.array(c[6]))
take=lambda D,i:{k:v[i] for k,v in D.items()}
def thr(x,Y):
    if len(set(Y))<2: raise ValueError("calibration needs both answers")
    m=LogisticRegression(C=1e6).fit(x[:,None],Y)
    if m.coef_[0,0]<=0: raise ValueError("scores point the wrong way")
    return float(-m.intercept_[0]/m.coef_[0,0])
class Policy:
    """fit() is the only place that reads answers."""
    def __init__(s,D,cfg,seed=0,lam=None):
        s.cfg=cfg;Y=D["Y"];s.td,s.tr=thr(D["d"],Y),thr(D["r"],Y);k=folds(D["g"],seed);n=len(Y)
        a,b=s.decide(D);e0,e1=(a!=Y),(b!=Y);X,Z=s.X(D),s.Z(D)
        s.r0,s.r1,s.g,s.h=M(X,e0),M(Z,e1),M(X,e0&~e1),M(X,~e0&e1)
        O={q:np.zeros(n) for q in("r0","r1","g","h")}                  # inner out-of-fold values, used only to fit v and lambda
        for i in range(5):
            t,v=k!=i,k==i
            for q,(F,y) in dict(r0=(X,e0),r1=(Z,e1),g=(X,e0&~e1),h=(X,~e0&e1)).items(): O[q][v]=M(F[t],y[t])(F[v])
        def at(l): s.lam=l;s.v=M(X,np.maximum(O["r1"]-l,0),"r");return s
        if lam is None:
            # price of a review slot = the risk of the last case that still earns one, found by fixed point on development data
            lam=float(np.quantile(O["r0"],1-cfg.rho))
            for _ in range(25):
                at(lam);O["v"]=np.clip(s.v(X),0,None);rv,_=s.route("B7",O,n);new=float(np.quantile(np.where(rv,O["r1"],O["r0"]),1-cfg.rho))
                if abs(new-lam)<1e-4: break
                lam=.5*lam+.5*new
        at(float(lam))
    def decide(s,D): D=norm(D);return np.where(D["shown"]>=0,D["shown"],D["d"]>s.td).astype(int),np.where(D["rdec"]>=0,D["rdec"],D["r"]>s.tr).astype(int)
    def X(s,D): z=np.abs(D["d"]-s.td);return np.c_[z,D["d"],D["dis"]]
    def Z(s,D): return np.c_[np.abs(D["r"]-s.tr),D["r"],np.abs(D["d"]-s.td),(D["r"]>s.tr)!=(D["d"]>s.td)]
    def est(s,D): X=s.X(D);return dict(r0=s.r0(X),r1=s.r1(s.Z(D)),g=s.g(X),h=s.h(X),v=np.clip(s.v(X),0,None))
    def route(s,arm,E,n,match=None):
        """Every arm sees the whole frozen batch. Critique slots go to the best candidates, referral slots to the highest remaining risk."""
        c=s.cfg;rev,df=np.zeros(n,bool),np.zeros(n,bool)
        for bi,st in enumerate(range(0,n,c.batch)):
            I=np.arange(st,min(st+c.batch,n));R=int(c.rho*len(I));K=int(c.kappa*len(I))
            if arm=="B1": continue
            r0=E["r0"][I]
            if arm=="B3": rv=np.ones(len(I),bool)
            elif arm=="B5": rv=np.zeros(len(I),bool)
            else:
                if arm=="B7": gain=np.minimum(r0,s.lam)-(r0-E["g"][I]+E["h"][I]-E["v"][I]+c.mu);ok=gain>0
                else: gain=r0 if arm=="B4" else E["g"][I]-E["h"][I];ok=np.ones(len(I),bool)
                o=[j for j in np.argsort(-gain,kind="stable") if ok[j]][:K];rv=np.zeros(len(I),bool);rv[o]=1
            rev[I]=rv;t=np.where(rv,E["r1"][I],r0);o=np.argsort(-t,kind="stable")
            o=o[:match[bi]] if arm=="B5" and match is not None else o[:R]
            df[I[o]]=1
        return rev,df
    def run(s,D):
        """Routes from records alone. 1 = referred. sent is -1 whenever a person decides."""
        D=norm(D);ok=~D["nodraft"];J=np.where(ok)[0];n=len(D["d"]);T=take(D,J);E=s.est(T);m=len(J);W={"B7":s.route("B7",E,m)};q=[int(W["B7"][1][i:i+s.cfg.batch].sum()) for i in range(0,m,s.cfg.batch)]
        for a in ARMS: W.setdefault(a,s.route(a,E,m,q))
        a,b=s.decide(T);out={}
        for k,(rev,df) in W.items():
            forced=(rev&T["norev"])|T["block"];sent=np.where(df|forced,-1,np.where(rev,b,a));o={x:np.full(n,v) for x,v in dict(rev=0,ref=1,sent=-1,draft=-1,forced=1).items()}
            for x,v in dict(rev=rev,ref=df|forced,sent=sent,draft=a,forced=forced&~df).items(): o[x][J]=v
            out[k]=o
        return out
def norm(D):
    n=len(D["d"]);D=dict(D)
    for k,v in dict(rdec=-1,nodraft=False,norev=False,block=False,shown=-1).items(): D.setdefault(k,np.full(n,v))
    return D
def cross(D,cfg,seed):
    D=norm(D);return _cross(D,cfg,seed)
def _cross(D,cfg,seed):
    """Development estimate: every fitted part, including lambda, comes from the other folds."""
    k=folds(D["g"],seed);n=len(k);out={a:{q:np.zeros(n,int) for q in("rev","ref","sent","draft","forced")} for a in ARMS}
    for i in range(5):
        v=np.where(k==i)[0];v=np.random.RandomState(seed).permutation(v);P=Policy(take(D,k!=i),cfg,seed);T=take(D,v);T.pop("Y")
        for a,o in P.run(T).items():
            for q in o: out[a][q][v]=o[q]
    return out
def summary(D,O,cfg):
    Y=D["Y"];S={}
    for a,o in O.items(): s=o["ref"]==0;S[a]=dict(err=(o["sent"]!=Y)[s].mean(),ref=1-s.mean(),crit=o["rev"].mean(),cost=((o["sent"]!=Y)&s).mean())
    s=O["B7"]["ref"]==0;b=O["B7"];S["B7-B1 same sent cases"]=float(((b["sent"]!=Y).astype(int)-(b["draft"]!=Y))[s].mean());S["B7-B5"]=S["B7"]["err"]-S["B5"]["err"];S["B7-B3"]=S["B7"]["err"]-S["B3"]["err"]
    return S
def table(D,title,cfg=Cfg(),reps=10):
    T=[summary(D,cross(D,cfg,s),cfg) for s in range(reps)];print(f"\n{title} n={len(D['Y'])}\n  arm  sent-case error  referred  critiqued")
    for a in ARMS: m=[np.mean([t[a][q] for t in T]) for q in("err","ref","crit")];print(f"  {a}   {m[0]:.3f}            {m[1]:.2f}      {m[2]:.2f}")
    for q in("B7-B1 same sent cases","B7-B5","B7-B3"): print(f"  {q}: {np.mean([t[q] for t in T]):+.3f} (spread across refits {np.std([t[q] for t in T]):.3f})")


# ---------- new-format records ----------
def load_run(folder,domain,block=()):
    """Reads the model run WITHOUT answers."""
    R=sorted((r for r in json.load(open(f"{folder}/records.json")) if r["domain"]==domain),key=lambda r:__import__("hashlib").sha256(("batch"+r["case_id"]).encode()).hexdigest());b=LAB[domain][1]
    if len({r["case_id"] for r in R})!=len(R): raise ValueError("duplicate ids")
    g=lambda r,s,k,d=0.:r[s][k] if s in r else d
    return dict(id=np.array([r["case_id"] for r in R]),g=np.array([r["family_id"] for r in R]),cl=np.array([r.get("cluster","") for r in R]),d=np.array([g(r,"draft","logit") for r in R]),dis=np.array([g(r,"draft","gap") for r in R]),
        r=np.array([g(r,"revision","logit") for r in R]),shown=np.array([int(r["shown"]["decision"]==b) if "shown" in r else -1 for r in R]),rdec=np.full(len(R),-1),nodraft=np.array(["shown" not in r for r in R]),norev=np.array(["revision" not in r for r in R]),block=np.array([r["case_id"] in block for r in R]))
def join(D,folder,domain):
    A=json.load(open(f"{folder}/answers.json"));y=[A[i] for i in D["id"]]
    if not set(y)<=set(LAB[domain]): raise ValueError("unknown answer label")
    return np.array([int(v==LAB[domain][1]) for v in y])
# ---------- endpoints with clustered intervals ----------
NI=.02                                                                  # non-inferiority margin against B3, fixed before the final run
def endpoints(O,Y,g,reps=4000,seed=1,prices=None):
    e={a:(o["sent"]!=Y)&(o["sent"]>=0) for a,o in O.items()};S={a:o["sent"]>=0 for a,o in O.items()};de=(O["B7"]["draft"]!=Y)&S["B7"];u,ix=np.unique(g,return_inverse=True);R=np.random.RandomState(seed)
    sm=lambda x:np.bincount(ix,x.astype(float),len(u));num={a:sm(e[a]) for a in e};den={a:sm(S[a]) for a in e};nd=sm(de)
    def st(w): r={a:(w@num[a])/(w@den[a]) for a in e};return {**r,"B7-B1 (same sent cases)":(w@num["B7"]-w@nd)/(w@den["B7"]),**{f"B7-{a}":r["B7"]-r[a] for a in("B3","B4","B5","B6")}}
    p=st(np.ones(len(u)));W=[st(np.bincount(R.randint(0,len(u),len(u)),minlength=len(u)).astype(float)) for _ in range(reps)]
    return {k:(p[k],*np.percentile([w[k] for w in W],[2.5,97.5])) for k in p}
def report(O,Y,g,title,out=None):
    E=endpoints(O,Y,g);print(f"\n{title}  n={len(Y)} families={len(set(g))}\n  arm  sent-case error [95% CI]      referred  forced  critiqued")
    for a in ARMS: print(f"  {a}   {E[a][0]:.3f} [{E[a][1]:.3f}, {E[a][2]:.3f}]        {O[a]['ref'].mean():.3f}     {O[a]['forced'].mean():.3f}   {O[a]['rev'].mean():.3f}")
    for k in E:
        if k.startswith("B7-"): a=k[3:5];gap=abs(O["B7"]["ref"].mean()-O[a]["ref"].mean());print(f"  {k:26s} {E[k][0]:+.3f} [{E[k][1]:+.3f}, {E[k][2]:+.3f}]"+("" if a=="B1" or gap<=.02 else f"  UNMATCHED referral rates ({gap:.2f}), no claim"))
    return E
