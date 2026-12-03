import numpy as np
from scipy.stats import norm
rng=np.random.default_rng(1)
# rough lines from win probs (MIA 80.6, CLE 61.3 away, POR 78.2), sd 12.5
games=[('MIA',norm.ppf(.806)*12.5,'WAS'),('CLE',norm.ppf(.613)*12.5,'CHI'),('POR',norm.ppf(.782)*12.5,'UTA')]
N=400000
def outc(x): return (x<0)*6+np.digitize(np.abs(x),[5.5,10.5,15.5,20.5,25.5])
def comp(x,c,q):  # garbage-time compression on big favs
    if abs(c)<8: return x
    m=(np.sign(x)==np.sign(c))&(np.abs(x)>15); x=x.copy(); x[m]=np.sign(x[m])*(15+(np.abs(x[m])-15)*q); return x
for q in (1.0,0.4):
    O=[]
    for f,c,u in games:
        x=np.round(rng.normal(c,12.5,N)); x[x==0]=1; O.append(outc(comp(x,c,q)))
    O=np.array(O); key=O[0]*144+O[1]*12+O[2]
    p=np.sort(np.bincount(key,minlength=1728))[::-1]/N
    print(f"compression {q}: lines {[round(g[1],1) for g in games]}")
    for k in (5,10,15,20,30): print(f"  best {k} slips: {p[:k].sum():.1%}  (top slip 1 in {1/p[0]:.0f}, #{k} slip 1 in {1/p[k-1]:.0f})")
