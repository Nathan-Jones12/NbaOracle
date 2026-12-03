import csv, numpy as np
from collections import defaultdict
R=list(csv.DictReader(open('../data/season_2026_27.csv')))
LN={(r['date'],r['home'],r['away']):float(r['total']) for r in csv.DictReader(open('../data/lines_2026_27.csv')) if r['total']}
R.sort(key=lambda r:r['date'])
pf=defaultdict(list); pa=defaultdict(list)
rows=[]
allT=[]
for r in R:
    h,a=r['home'],r['away']; hp,ap=int(r['home_pts']),int(r['away_pts']); T=hp+ap
    key=(r['date'],h,a)
    if len(pf[h])>=5 and len(pf[a])>=5:
        lg=np.mean(allT)/2
        # homemade: each team's expected pts = (own pf avg + opp pa avg)/2
        eh=(np.mean(pf[h])+np.mean(pa[a]))/2; ea=(np.mean(pf[a])+np.mean(pa[h]))/2
        # recent form (last5)
        eh5=(np.mean(pf[h][-5:])+np.mean(pa[a][-5:]))/2; ea5=(np.mean(pf[a][-5:])+np.mean(pa[h][-5:]))/2
        rows.append((key,T,eh+ea,eh5+ea5,LN.get(key)))
    pf[h].append(hp); pa[h].append(ap); pf[a].append(ap); pa[a].append(hp); allT.append(T)
T=np.array([r[1] for r in rows]); H=np.array([r[2] for r in rows]); H5=np.array([r[3] for r in rows])
print("games",len(rows),"avg total",T.mean().round(1),"sd",T.std().round(1))
print("homemade miss sd",np.std(T-H).round(1),"bias",np.mean(T-H).round(1))
m=[r for r in rows if r[4]]
Tm=np.array([r[1] for r in m]); Mk=np.array([r[4] for r in m]); Hm=np.array([r[2] for r in m]); H5m=np.array([r[3] for r in m])
print("lined",len(m),"market miss sd",np.std(Tm-Mk).round(1),"bias",np.mean(Tm-Mk).round(1),"homemade miss sd",np.std(Tm-Hm).round(1))
d=Hm-Mk
for thr in [3,5,7]:
    s=np.abs(d)>=thr; o=np.sign(d[s])==np.sign(Tm[s]-Mk[s]); push=Tm[s]==Mk[s]
    print(f"homemade disagrees by {thr}+: {s.sum()} games, homemade side won {o.sum()}-{(~o&~push).sum()}")
d5=H5m-Mk
for thr in [3,5,7]:
    s=np.abs(d5)>=thr; o=np.sign(d5[s])==np.sign(Tm[s]-Mk[s])
    print(f"last5 disagrees by {thr}+: {s.sum()} games, won {o.sum()}-{s.sum()-o.sum()}")
print("overs vs market:",np.sum(Tm>Mk),"unders:",np.sum(Tm<Mk))
print("--- tonight")
for h,a,mk in [('MIA','WAS',231.5),('CHI','CLE',238.5),('POR','UTA',224.5)]:
    eh=(np.mean(pf[h])+np.mean(pa[a]))/2; ea=(np.mean(pf[a])+np.mean(pa[h]))/2
    eh5=(np.mean(pf[h][-5:])+np.mean(pa[a][-5:]))/2; ea5=(np.mean(pf[a][-5:])+np.mean(pa[h][-5:]))/2
    print(f"{a}@{h} market {mk} season-avg {eh+ea:.1f} last5 {eh5+ea5:.1f} | {h} last5 pf {np.mean(pf[h][-5:]):.0f} pa {np.mean(pa[h][-5:]):.0f}  {a} last5 pf {np.mean(pf[a][-5:]):.0f} pa {np.mean(pa[a][-5:]):.0f}")
# big-favorite games: total vs market
big=[(r[1],r[4]) for r in m]
print("--- bigger test, all 244 games: does last5 beat season avg?")
d=H5-H; act=T-H
for thr in [3,5,8,10]:
    s=np.abs(d)>=thr; o=np.sign(d[s])==np.sign(act[s]); print(thr,s.sum(),f"{o.mean():.0%}")
b=np.polyfit(d,act,1); print("slope",b.round(2))
# combo blend vs market on lined games
for w in [0,.3,.5,.7,1]:
    p=Mk+w*(H5m-Mk); print("blend w",w,"miss sd",np.std(Tm-p).round(2))
