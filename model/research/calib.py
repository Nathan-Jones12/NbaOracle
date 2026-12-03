import numpy as np, json
from scipy.stats import norm, t as tdist
exec(open('patterns.py').read().split('print(f"{len(rows)} games')[0].replace("print(","(lambda *a,**k:None)("))
exp=np.array([r['exp'] for r in rows]); m=np.array([r['m'] for r in rows]); n=len(m)
def outcome(x): return (x<0)*6+np.digitize(np.abs(x),[5.5,10.5,15.5,20.5,25.5])
obs=outcome(m)
rng=np.random.default_rng(0); K=40000
def probs_for(c,sd,p,dist='normal',df=6):
    if dist=='normal': x=np.round(rng.normal(c,sd,K))
    else: x=np.round(c+sd*np.sqrt((df-2)/df)*rng.standard_t(df,K))
    x[x==0]=np.sign(c+1e-9)
    aa=np.abs(x); pu=(aa<=3)&(rng.random(K)<p); x[pu]=np.sign(x[pu])*(aa[pu]+rng.integers(3,6,pu.sum()))
    return (np.bincount(outcome(x),minlength=12)+0.5)/(K+6)
models={'sd 12.5, no close-game fix':(12.5,0,'normal'),'sd 12.5, medium fix (0.3)':(12.5,.3,'normal'),'sd 12.5, full fix (0.5)':(12.5,.5,'normal'),
        'sd 11, medium fix':(11,.3,'normal'),'sd 14, medium fix':(14,.3,'normal'),'fat tails (t), medium fix':(12.5,.3,'t')}
print(f"Grading the SIMULATOR on {n} real games (pre-game predictions). Higher score = better fit.\n")
res={}
for name,(sd,p,dist) in models.items():
    ll=np.mean([np.log(probs_for(c,sd,p,dist)[o]) for c,o in zip(exp,obs)])
    res[name]=ll; print(f"  {name:32} score {ll:+.4f}")
best=max(res,key=res.get); print(f"\n  best fit: {best}")
# big favourites: does the margin really spread evenly?
big=np.abs(exp)>=8; side=np.sign(exp)
fm=m*side   # margin from favourite's view
print(f"\nBIG FAVORITES (expected margin 8+, n={big.sum()}): actual favorite-margin bands")
bands=[('lost',fm<0),('1-5',(fm>=1)&(fm<=5)),('6-10',(fm>=6)&(fm<=10)),('11-15',(fm>=11)&(fm<=15)),('16-20',(fm>=16)&(fm<=20)),('21-25',(fm>=21)&(fm<=25)),('26+',fm>=26)]
pred=np.mean([probs_for(abs(c),12.5,.3) for c in exp[big]],axis=0)
predb=[pred[6:].sum()]+list(pred[:6])
for (nm,msk),pb in zip(bands,predb): print(f"  {nm:6} actual {np.mean(msk[big]):5.0%}   model said {pb:5.0%}")
res_sd=lambda msk: np.std((m-exp)[msk])
print(f"\nHow wide are surprises? close games (exp<4): sd {res_sd(np.abs(exp)<4):.1f} | medium (4-8): {res_sd((np.abs(exp)>=4)&(np.abs(exp)<8)):.1f} | big favs (8+): {res_sd(big):.1f}")
# same-night correlation (are games independent?)
from collections import defaultdict
byd=defaultdict(list)
for r in rows: byd[r['d']].append(r['m']-r['exp'])
pairs=[(a,b) for v in byd.values() for i,a in enumerate(v) for b in v[i+1:]]
print(f"Same-night games independent? correlation of surprises between games on the same night: {np.corrcoef(np.array(pairs).T)[0,1]:+.2f} (n={len(pairs)} pairs)")
# Is it real blowout-compression, or just my predictions being too extreme? Re-scale predictions to fit reality, then re-check.
k=np.polyfit(exp,m,1); print(f"\nreal margin ≈ {k[0]:.2f} x predicted {k[1]:+.1f}  (1.00 would mean my predictions aren't too extreme)")
exp2=k[0]*exp+k[1]; sd2=np.std(m-exp2)
fm=m*np.sign(exp2); big2=np.abs(exp2)>=8
pred=np.mean([probs_for(abs(c),sd2,.3) for c in exp2[big2]],axis=0); predb=[pred[6:].sum()]+list(pred[:6])
print(f"After correcting (sd {sd2:.1f}), big favorites n={big2.sum()}:")
for (nm,_),pb in zip(bands,predb):
    msk={'lost':fm<0,'1-5':(fm>=1)&(fm<=5),'6-10':(fm>=6)&(fm<=10),'11-15':(fm>=11)&(fm<=15),'16-20':(fm>=16)&(fm<=20),'21-25':(fm>=21)&(fm<=25),'26+':fm>=26}[nm]
    print(f"  {nm:6} actual {np.mean(msk[big2]):5.0%}   model said {pb:5.0%}")
b16=(fm>=16)&big2; pb16=sum(predb[4:])
print(f"16+ blowouts: actual {b16.sum()}/{big2.sum()} = {b16.sum()/big2.sum():.0%} vs model {pb16:.0%}  (gap = {(pb16-b16.sum()/big2.sum())/np.sqrt(pb16*(1-pb16)/big2.sum()):.1f} standard errors)")
