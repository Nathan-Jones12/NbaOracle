import numpy as np, json, collections
exec(open('patterns.py').read().split('print(f"{len(rows)} games')[0].replace("print(","(lambda *a,**k:None)("))
rv=[r for r in rows if r['revenge']!=0]
eff=[r['res']*r['revenge'] for r in rv]   # residual from revenge team's perspective
print(f"Rematch games: {len(rv)} of {len(rows)}")
print(f"Revenge team beat expectations by {np.mean(eff):+.1f} pts on avg (median {np.median(eff):+.1f}); revenge team covered expectation in {np.mean(np.array(eff)>0):.0%}")
# THE ARTIFACT TEST: re-rate teams WITHOUT the earlier meeting, then recheck
Gs2=sorted(G); eff2=[]
for r in rv:
    d,h,a=r['d'],r['h'],r['a']
    prior=[g for g in Gs2 if g[0][0]<d and not ({g[0][1],g[0][2]}=={h,a})]
    mu_,hca_,O_,D_=fit(prior); R_=O_+D_
    exp=hca_+R_[ix[h]]-R_[ix[a]]
    m=games[(d,h,a)][0]-games[(d,h,a)][1]
    eff2.append((m-exp)*r['revenge'])
print(f"Same test but ratings IGNORE the first meeting: revenge team beat expectations by {np.mean(eff2):+.1f} pts (covered {np.mean(np.array(eff2)>0):.0%})")
# Size of first-meeting blowout vs revenge effect
first=[]
for r in rv:
    prev=[(g[0][0],g[1][0]-g[1][1] if g[0][1]==r['h'] else g[1][1]-g[1][0]) for g in Gs2 if g[0][0]<r['d'] and {g[0][1],g[0][2]}=={r['h'],r['a']}]
    first.append(abs(prev[-1][1]))
first=np.array(first); e=np.array(eff)
print(f"When the first meeting was a 15+ blowout: revenge edge {e[first>=15].mean():+.1f} (n={sum(first>=15)}); when it was closer: {e[first<15].mean():+.1f} (n={sum(first<15)})")
home=np.array([ (r['h'] if r['revenge']>0 else r['a'])==r['h'] for r in rv])
print(f"\nRevenge team at HOME in rematch: {home.mean():.0%} of games | edge at home {e[home].mean():+.1f} (n={home.sum()}), on road {e[~home].mean():+.1f} (n={(~home).sum()})")
import datetime as dt
gap=[]
for r in rv:
    prev=[g[0][0] for g in Gs2 if g[0][0]<r['d'] and {g[0][1],g[0][2]}=={r['h'],r['a']}][-1]
    gap.append((dt.date.fromisoformat(r['d'])-dt.date.fromisoformat(prev)).days)
gap=np.array(gap)
print(f"Rematch within 7 days: edge {e[gap<=7].mean():+.1f} (n={sum(gap<=7)}); 8+ days later: {e[gap>7].mean():+.1f} (n={sum(gap>7)})")
# compare: non-rematch games — does the team that lost its PREVIOUS game (vs anyone) beat expectation? (general bounce-back control)
ctrl=[r['res']*(1 if r['fh']['lastm']<0 and r['fa']['lastm']>0 else -1 if r['fa']['lastm']<0 and r['fh']['lastm']>0 else 0) for r in rows if r['revenge']==0]
ctrl=[c for c in ctrl if c!=0]
print(f"Control (non-rematch): team coming off a loss vs team off a win: edge {np.mean(ctrl):+.1f} (n={len(ctrl)})")
# permutation p-value for the revenge effect
rng=np.random.default_rng(3); allres=np.array([r['res'] for r in rows]); obs=np.mean(eff)
sims=[np.mean(rng.choice(allres,len(rv),replace=False)*np.array([r['revenge'] for r in rv])) for _ in range(20000)]
print(f"Chance of a +{obs:.1f} edge by luck alone: {np.mean(np.array(sims)>=obs):.2%}")
