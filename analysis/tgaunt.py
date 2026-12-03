import csv, numpy as np, collections
from scipy.stats import binomtest, norm, kstest, pearsonr
S=sorted(csv.DictReader(open('../data/season_2026_27.csv')),key=lambda r:r['date'])
L={(r['date'],r['home'],r['away']):(float(r['home_line']),float(r['total'])) for r in csv.DictReader(open('../data/lines_2026_27_full.csv'))}
G=[]
for r in S:
    k=(r['date'],r['home'],r['away'])
    if k in L: G.append(dict(d=r['date'],h=r['home'],a=r['away'],hp=int(r['home_pts']),ap=int(r['away_pts']),line=L[k][0],tot=L[k][1]))
for g in G: g['T']=g['hp']+g['ap']; g['e']=g['T']-g['tot']; g['m']=g['hp']-g['ap']
E=np.array([g['e'] for g in G])
def rep(nm,sel):
    e=np.array([g['e'] for g in sel]); o=np.sum(e>0); u=np.sum(e<0); n=o+u
    p=2*min(binomtest(o,n,.5,alternative='greater').pvalue,binomtest(u,n,.5,alternative='greater').pvalue) if n else 1
    flag=' <--' if p<.05 else ''
    print(f"  {nm:44} n={len(e):3} over-under {o}-{u} ({o/max(n,1):.0%} over) avg vs total {e.mean():+5.1f}  p={min(p,1):.2f}{flag}")
print("1) BASELINE: how good is the market total?")
print(f"  miss sd {E.std():.1f}, avg {E.mean():+.1f}; normal fit KS p={kstest((E-E.mean())/E.std(),'norm').pvalue:.2f}; tails |miss|>30: {np.mean(abs(E)>30):.1%} (normal {2*(1-norm.cdf(30/E.std())):.1%})")
rep("all games",G)
print("2) BY TOTAL SIZE")
q=np.percentile([g['tot'] for g in G],[33,67])
rep(f"low totals (<{q[0]})",[g for g in G if g['tot']<q[0]]); rep("middle",[g for g in G if q[0]<=g['tot']<q[1]]); rep(f"high totals (>={q[1]})",[g for g in G if g['tot']>=q[1]])
print("3) BY MONTH"); rep("October",[g for g in G if g['d']<'2026-11']); rep("Nov 1-15",[g for g in G if '2026-11'<=g['d']<'2026-11-16']); rep("Nov 16-Dec 2",[g for g in G if g['d']>='2026-11-16'])
print("4) CLOSE-GAME / LATE FOULS (pre-game: small spread)")
rep("spread <= 3 (expected close)",[g for g in G if abs(g['line'])<=3]); rep("spread 3.5-7.5",[g for g in G if 3<abs(g['line'])<8])
print("   after the fact: games decided by <=5 vs blowouts")
rep("   final margin <=5",[g for g in G if abs(g['m'])<=5]); rep("   final margin 16+",[g for g in G if abs(g['m'])>=16])
print("5) BLOWOUT RISK (big spread -> garbage time)"); rep("spread 8+",[g for g in G if abs(g['line'])>=8]); rep("spread 12+",[g for g in G if abs(g['line'])>=12])
# history-based features
last=collections.defaultdict(list); lastdate={}; meet={}; rev=[];  b2b=[]; rested=[]; streak_o=[]; streak_u=[]; bounce_lo=[]; bounce_hi=[]; rematch_lo=[]; rematch_hi=[]; tend_o=[]; tend_u=[]; road=[]; both_b2b=[]
teamE=collections.defaultdict(list); awaycount=collections.defaultdict(int)
for g in G:
    h,a=g['h'],g['a']; dd=np.datetime64(g['d'])
    bh=h in lastdate and (dd-lastdate[h]).astype(int)==1; ba=a in lastdate and (dd-lastdate[a]).astype(int)==1
    if bh or ba: b2b.append(g)
    if bh and ba: both_b2b.append(g)
    if (h in lastdate and (dd-lastdate[h]).astype(int)>=3) and (a in lastdate and (dd-lastdate[a]).astype(int)>=3): rested.append(g)
    key=frozenset((h,a))
    if key in meet:
        pw=meet[key]; rev.append(g)
        (rematch_hi if meet[(key,'T')]>g['tot'] else rematch_lo).append(g)
    # streaks: both teams' last 2 games over / under
    lh,la=teamE[h][-2:],teamE[a][-2:]
    if len(lh)==2 and len(la)==2:
        if all(x>0 for x in lh+la): streak_o.append(g)
        if all(x<0 for x in lh+la): streak_u.append(g)
    if teamE[h] and teamE[a]:
        s=teamE[h][-1]+teamE[a][-1]
        if s<=-20: bounce_lo.append(g)
        if s>=20: bounce_hi.append(g)
    if len(teamE[h])>=6 and len(teamE[a])>=6:
        t=np.mean(teamE[h])+np.mean(teamE[a])
        if t>=6: tend_o.append(g)
        if t<=-6: tend_u.append(g)
    if awaycount[a]>=3: road.append(g)
    meet[key]=g['h'] if g['m']>0 else g['a']; meet[(key,'T')]=g['T']
    lastdate[h]=dd; lastdate[a]=dd; teamE[h].append(g['e']); teamE[a].append(g['e'])
    awaycount[a]+=1; awaycount[h]=0
print("6) REVENGE / REMATCH"); rep("rematch games (any)",rev); rep("rematch, first meeting scored MORE than this total",rematch_hi); rep("rematch, first meeting scored LESS",rematch_lo)
print("7) REST"); rep("either team on back-to-back",b2b); rep("both on back-to-back",both_b2b); rep("both rested 2+ days",rested)
print("8) STREAKS (both teams' last 2 games went over/under)"); rep("both on over streaks",streak_o); rep("both on under streaks",streak_u)
print("9) BOUNCE-BACK (both teams' last games combined 20+ off)"); rep("after both went way UNDER",bounce_lo); rep("after both went way OVER",bounce_hi)
print("10) TEAM TENDENCY (season over/under lean so far, 6+ games)"); rep("both teams lean over (+6 combined)",tend_o); rep("both teams lean under (-6 combined)",tend_u)
print("11) ROAD TRIP (away team on 4th+ straight road game)"); rep("long road trip",road)
# same-night correlation
byd=collections.defaultdict(list)
for g in G: byd[g['d']].append(g['e'])
pairs=[(v[i],v[j]) for v in byd.values() for i in range(len(v)) for j in range(i+1,len(v))]
x,y=np.array(pairs).T; print(f"12) SAME-NIGHT: correlation of total misses between games on one night r={pearsonr(x,y)[0]:+.2f}")
nightavg=[np.mean(v) for v in byd.values() if len(v)>=4]; print(f"    nightly avg miss sd {np.std(nightavg):.1f} (pure noise would be ~{E.std()/np.sqrt(np.mean([len(v) for v in byd.values() if len(v)>=4])):.1f})")
print("13) DAY OF WEEK / SLATE SIZE")
wd=lambda g: np.datetime64(g['d']).astype('datetime64[D]').item().weekday()
rep("weekend (Fri-Sun)",[g for g in G if wd(g)>=4]); rep("weekdays",[g for g in G if wd(g)<4])
rep("big slates (8+ games)",[g for g in G if len(byd[g['d']])>=8]); rep("small slates (<=5)",[g for g in G if len(byd[g['d']])<=5])
print("14) SPREAD x TOTAL: does the margin miss link to the total miss?")
me=np.array([abs(g['m'])-abs(g['line']) for g in G]); print(f"    corr(favorite beat spread by, total miss) r={pearsonr(me,E)[0]:+.2f}")
import pickle; pickle.dump(G,open('Gt.pkl','wb'))
