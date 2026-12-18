import sys,common,sasc_eval as S,pickle
from common import P,DATA
for d,(D,Y) in DATA.items():
    E=S.endpoints(P[d].run(D),Y,D["g"].astype(str));print(d)
    for k,v in E.items(): print("  %-26s %7.2f [%7.2f, %7.2f]"%(k,*[100*x for x in v]))
