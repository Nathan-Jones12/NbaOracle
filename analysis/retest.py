import csv, numpy as np
from scipy.stats import norm, binomtest
S=sorted(csv.DictReader(open('../data/season_2026_27.csv')),key=lambda r:r['date'])
L={(r['date'],r['home'],r['away']):(float(r['home_line']),float(r['total'])) for r in csv.DictReader(open('../data/lines_2026_27_full.csv'))}
G=[]
for r in S:
    k=(r['date'],r['home'],r['away'])
    if k in L: G.append(dict(d=r['date'],h=r['home'],a=r['away'],m=int(r['home_pts'])-int(r['away_pts']),T=int(r['home_pts'])+int(r['away_pts']),line=L[k][0],tot=L[k][1]))
print("games",len(G))
m=np.array([g['m'] for g in G]); ln=np.array([g['line'] for g in G]); T=np.array([g['T'] for g in G]); tot=np.array([g['tot'] for g in G])
print(f"margin miss sd {np.std(m-ln):.1f}, bias {np.mean(m-ln):+.1f} | total miss sd {np.std(T-tot):.1f}, bias {np.mean(T-tot):+.1f}, overs {np.sum(T>tot)}-{np.sum(T<tot)}")
# revenge
last={}
rv=[]
for g in G:
    key=frozenset((g['h'],g['a']))
    if key in last:
        prev_winner=last[key]
        rteam=g['a'] if prev_winner==g['h'] else g['h']
        s=1 if rteam==g['h'] else -1
        ats=s*(g['m']-g['line'])   # >0 revenge team beat line
        dog= s*g['line']<0
        rv.append((ats,dog,abs(g['line']),g,rteam))
    last[key]=g['h'] if g['m']>0 else g['a']
def rep(nm,sel):
    a=np.array([x[0] for x in sel]); w=np.sum(a>0); l=np.sum(a<0)
    p=binomtest(w,w+l,.5,alternative='greater').pvalue if w+l else 1
    print(f"{nm:38} n={len(a):3}  ATS {w}-{l}  avg vs line {a.mean():+.1f}  p={p:.3f}")
rep("all revenge teams",rv)
rep("revenge underdogs",[x for x in rv if x[1]])
rep("revenge favorites",[x for x in rv if not x[1]])
rep("revenge dogs of 8+",[x for x in rv if x[1] and x[2]>=8])
rep("revenge dogs of <8",[x for x in rv if x[1] and x[2]<8])
# out-of-sample: games not in the old 129-line set
OLD={(r['date'],r['home'],r['away']) for r in csv.DictReader(open('../data/lines_2026_27.csv'))}
new=[x for x in rv if (x[3]['d'],x[3]['h'],x[3]['a']) not in OLD]
rep("NEW games only: revenge underdogs",[x for x in new if x[1]])
rep("NEW games only: revenge dogs 8+",[x for x in new if x[1] and x[2]>=8])
# blowouts: favorites of 8+
big=[(abs(g['line']),g['m']*np.sign(g['line'])) for g in G if abs(g['line'])>=8]
bl=np.array(big)
fav_m=bl[:,1]; ln8=bl[:,0]
exp16=np.mean(1-norm.cdf((15.5-ln8)/13)); print(f"\nfavorites 8+: n={len(bl)}, won by 16+: {np.mean(fav_m>=16):.0%} (bell curve says {exp16:.0%}); won 6-15: {np.mean((fav_m>=6)&(fav_m<=15)):.0%} (bell {np.mean(norm.cdf((15.5-ln8)/13)-norm.cdf((5.5-ln8)/13)):.0%})")
import pickle; pickle.dump(G,open('G_full.pkl','wb'))
