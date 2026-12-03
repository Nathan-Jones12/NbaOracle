exec(open('method.py').read().split('# ---- Today')[0])
import numpy as np
from scipy.stats import norm
def stats_med(t,before):
    g=[x for x in logs[t] if x[0]<before]
    w=[m for _,_,m in g if m>0]; l=[-m for _,_,m in g if m<0]
    return (np.median(w) if len(w)>=3 else None, np.median(l) if len(l)>=3 else None)
h=n=0
for (d,a,b),(t,o,m) in sorted(games.items()):
    if d<'2026-11-08' or o not in logs: continue
    w,l=(t,o) if m>0 else (o,t)
    ww,_=stats_med(w,d); _,ll=stats_med(l,d)
    if ww is None or ll is None: continue
    n+=1; h+= band((ww+ll)/2)==band(abs(m))
print(f"median version: {h}/{n} = {h/n:.0%}")
# how often is the actual margin within 1-10 overall, by exact margin
import collections
c=collections.Counter(abs(v[2]) for v in games.values())
print("exact margins 1..12:", [c[i] for i in range(1,13)], "of", sum(c.values()))
# calibrate a 'late-foul' push on the normal model: typical |spread| ~6
rng=np.random.default_rng(3); N=400000
s=rng.choice([1.5,3,4.5,6,7.5,9,11,13],N); m=np.round(rng.normal(s,12.5)); m[m==0]=1
def dist(m):
    a=np.abs(m); return [np.mean((a>=lo)&(a<=hi)) for lo,hi in [(1,5),(6,10),(11,15),(16,20),(21,25),(26,999)]]
print("plain normal model:", [f"{x:.0%}" for x in dist(m)])
for p in (0.3,0.4,0.5):
    mm=m.copy(); a=np.abs(mm); push=(a<=3)&(rng.random(N)<p)
    mm[push]=np.sign(mm[push])*(a[push]+rng.integers(3,6,push.sum()))
    print(f"push p={p}:", [f"{x:.0%}" for x in dist(mm)])
