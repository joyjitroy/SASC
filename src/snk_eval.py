"""Scores the underwriting run. For each group of 13 companies, every fitted part (draft cut, training drafts, controller)
comes from the other four groups. Review slots are ranked inside the group under quotas fixed in advance, 19 critiques and 13 referrals in total."""
import hashlib,json,sys,numpy as np,sasc_eval as S
F=5;QC=(4,4,4,4,3);QR=(3,3,3,2,2);KEYS=("draft","shown","critique","revision")
_t=S.thr
def thr(x,Y):                                          # fixed before the run: neutral cut if the fit is not usable
    try: return _t(x,Y)
    except ValueError: return 0.0
S.thr=thr
def groups(ids,A):
    h=lambda i:hashlib.sha256(("uw"+i).encode()).hexdigest();o=sorted(ids,key=lambda i:(A[i]!="NO",h(i)));k={i:n%F for n,i in enumerate(o)};return np.array([k[i] for i in ids])
def load(path,answers):
    """Stops on any missing, failed or malformed record. Nothing is filled in."""
    R=json.load(open(path+"/records.json"));A=json.load(open(answers));by={r["case_id"]:r for r in R};want={f"{i}|{d}" for i in A for d in("uwyes","uwno")}
    if len(A)!=65 or len(R)!=130 or set(by)!=want: sys.exit(f"STOP: expected 130 records for 65 companies, got {len(R)}")
    if not set(A.values())<={"YES","NO"}: sys.exit("STOP: bad answer")
    for k,r in by.items():
        if "failed" in r or any(x not in r for x in KEYS): sys.exit(f"STOP: incomplete record {k}")
        if not np.isfinite([r["draft"]["logit"],r["draft"]["gap"],r["revision"]["logit"]]).all(): sys.exit(f"STOP: bad score {k}")
        if r["shown"]["decision"]!=("YES" if k.endswith("uwyes") else "NO") or not r["critique"]["text"].strip(): sys.exit(f"STOP: wrong draft or empty critique {k}")
    ids=sorted(A,key=lambda i:hashlib.sha256(("batch"+i).encode()).hexdigest());g=lambda i,d,a,b:by[f"{i}|{d}"][a][b]
    D=dict(id=np.array(ids),g=np.array(ids),d=np.array([g(i,"uwyes","draft","logit") for i in ids]),dis=np.array([g(i,"uwyes","draft","gap") for i in ids]),rY=np.array([g(i,"uwyes","revision","logit") for i in ids]),rN=np.array([g(i,"uwno","revision","logit") for i in ids]),Y=np.array([int(A[i]=="NO") for i in ids]))
    gap=np.abs(D["d"]-np.array([g(i,"uwno","draft","logit") for i in ids])).max()
    if gap>.5: sys.exit(f"STOP: the two copies of a case disagree on the draft score by {gap:.2f}")
    D["fold"]=groups(ids,A);return D,by
def route(D):
    n=len(D["Y"]);z=lambda:np.zeros(n,int);out={k:dict(rev=z(),ref=z(),sent=z(),draft=z(),forced=z()) for k in S.ARMS};cut=np.zeros(n);fb=z()
    for f in range(F):
        v=np.where(D["fold"]==f)[0];t=np.where(D["fold"]!=f)[0];c=thr(D["d"][t],D["Y"][t]);cut[v]=c;pick=lambda i:dict(id=D["id"][i],g=D["g"][i],d=D["d"][i],dis=D["dis"][i],r=np.where(D["d"][i]>c,D["rN"][i],D["rY"][i]))
        P=S.Policy({**pick(t),"Y":D["Y"][t]},S.Cfg(batch=len(t)),0);V=pick(v);E=P.est(V);a,b=P.decide(V);fb[v]=b;m=len(v)
        P.cfg=S.Cfg(rho=(QR[f]+.5)/m,kappa=(QC[f]+.5)/m,batch=m)                              # exact slot counts for this group
        for k in S.ARMS:
            rv,df=P.route(k,E,m,[QR[f]])
            for q,x in dict(rev=rv,ref=df,sent=np.where(df,-1,np.where(rv,b,a)),draft=a).items(): out[k][q][v]=x
    return out,fb,cut
if __name__=="__main__":
    D,_=load(sys.argv[1],sys.argv[2]);O,b,cut=route(D);Y=D["Y"];a=O["B1"]["draft"];S.report(O,Y,D["g"],"underwriting")
    print("draft cuts by group",{f:round(float(cut[D["fold"]==f][0]),3) for f in range(F)})
    print("draft acc %.3f revised %.3f fixed %d broken %d"%((a==Y).mean(),(b==Y).mean(),((a!=Y)&(b==Y)).sum(),((a==Y)&(b!=Y)).sum()))
    for k,o in O.items(): s=o["sent"]>=0;print(k,"critiqued",o["rev"].sum(),"referred",o["ref"].sum(),"sent",s.sum(),"wrong",((o["sent"]!=Y)&s).sum(),"wrong drafts referred",((a!=Y)&~s).sum())
