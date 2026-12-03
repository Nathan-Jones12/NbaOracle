exec(open('../data/style.py').read().split("F={")[0])
import pickle
from scipy.stats import norm
# band calibration across all 201 replayed games (fav view)
pr=collections.defaultdict(float) if False else {}
import collections
P=collections.defaultdict(float); A=collections.defaultdict(float)
def bandprob(c,lo,hi): return norm.cdf(hi+0.5,c,13)-norm.cdf(lo-0.5,c,13)
for r in rows:
    c=centre(r); ac=abs(c); fm=r['m']*(1 if c>=0 else -1)
    for nm,lo,hi in (('fav 1-5',1,5),('fav 6-10',6,10),('fav 11-15',11,15),('fav 16-20',16,20),('fav 21+',21,80),('dog 1-5',-5,-1),('dog 6+',-80,-6)):
        P[nm]+=bandprob(ac,lo,hi); A[nm]+=float(lo<=fm<=hi)
print("band calibration over 201 replayed games (plain bell curve, no tweaks): predicted vs actual count")
for k in P: print(f"  {k:10} predicted {P[k]:5.1f}  actual {A[k]:4.0f}")
print("\ntonight's teams, steals per game (league avg %.1f, sd %.1f):"%(np.mean([S[t]['STL'] for t in S]),np.std([S[t]['STL'] for t in S])), {t:S[t]['STL'] for t in ['WAS','CHI','UTA','MIA','CLE','POR']})
