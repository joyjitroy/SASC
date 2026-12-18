import numpy as np,common,re,collections as c
from common import P,DATA,S,REC
for d,(D,Y) in DATA.items():
    D=S.norm(D);p=P[d];O=p.run(D)["B7"];a,b=p.decide(D);E=p.est(D);rv=O["rev"]==1;sn=O["sent"]>=0;w=sn&(O["sent"]!=Y);L=S.LAB[d]
    print(d,"wrong sent",w.sum());A=w&~rv;B=w&rv&(a!=Y);C_=w&rv&(a==Y);print("  not critiqued",A.sum(),"critiqued, still wrong",B.sum(),"critiqued, broken",C_.sum())
    print("  of not critiqued: critique would fix",(A&(b==Y)).sum(),"not fix",(A&(b!=Y)).sum())
    for nm,m in(("wrong sent",w),("sent",sn)): print("  ",nm,"answers given",{L[k]:int((O["sent"][m]==k).sum()) for k in(0,1)},"truth",{L[k]:int((Y[m]==k).sum()) for k in(0,1)})
    for k in(0,1): m=sn&(O["sent"]==k);print("   error when answer",L[k],round(100*(O["sent"]!=Y)[m].mean(),1),m.sum())
    z=np.abs(D["d"]-p.td);q=np.quantile(z,[1/3,2/3]);t=np.digitize(z,q);print("  err of drafts by distance tercile",[round(100*(a!=Y)[t==k].mean(),1) for k in range(3)],"wrong sent by tercile",[int((w&(t==k)).sum()) for k in range(3)],"mean risk of wrong sent %.3f right sent %.3f"%(E["r0"][w].mean(),E["r0"][sn&~w].mean()))
    ref=~sn;fin=np.where(rv,b,a);print("  referred",ref.sum(),"final correct (unneeded)",(ref&(fin==Y)).sum(),"final wrong",(ref&(fin!=Y)).sum())
    none=np.array([bool(re.search(r"no (material )?error",REC[i]["critique"]["text"].lower())) for i in D["id"]]);print("  critic says no error: overall %.3f, wrong drafts %.3f, right drafts %.3f"%(none.mean(),none[a!=Y].mean(),none[a==Y].mean()))
    u,n=np.unique(D["g"][w],return_counts=True);o=np.argsort(-n);print("  top groups among wrong sent",list(zip(u[o][:6],n[o][:6])),"groups with any",len(u),"of",len(set(D["g"])), "share of top5",n[o][:5].sum()/w.sum())
