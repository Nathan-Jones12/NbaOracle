import csv, numpy as np
R=sorted(csv.DictReader(open('../data/season_2026_27.csv')),key=lambda r:r['date'])
LN={(r['date'],r['home'],r['away']):(float(r['home_line']),float(r['total']) if r['total'] else None) for r in csv.DictReader(open('../data/lines_2026_27.csv'))}
teams=sorted({r['home'] for r in R}|{r['away'] for r in R}); ix={t:i for i,t in enumerate(teams)}; N=len(teams)
dates=sorted({r['date'] for r in R})
def fit(past,lam,decay,today):
    # rows: points scored by team = mu + home + O[team] - D[opp]   (opponent-adjusted offense/defense)
    X=[];y=[];w=[]
    for r in past:
        age=(np.datetime64(today)-np.datetime64(r['date'])).astype(int); wt=decay**age
        for t,o,pts,hm in [(r['home'],r['away'],int(r['home_pts']),1),(r['away'],r['home'],int(r['away_pts']),0)]:
            x=np.zeros(2*N+2); x[0]=1; x[1]=hm; x[2+ix[t]]=1; x[2+N+ix[o]]=-1; X.append(x); y.append(pts); w.append(wt)
    X=np.array(X);y=np.array(y);W=np.sqrt(np.array(w))
    P=np.eye(2*N+2)*lam; P[0,0]=P[1,1]=0
    b=np.linalg.solve((X*W[:,None]**2).T@X+P,(X*W[:,None]**2).T@y); return b
def pred(b,h,a):
    ph=b[0]+b[1]+b[2+ix[h]]-b[2+N+ix[a]]; pa=b[0]+b[2+ix[a]]-b[2+N+ix[h]]; return ph,pa
res={}
for lam in [2,5,10,20]:
  for decay in [1.0,0.98,0.95]:
    out=[]
    for d in dates:
        past=[r for r in R if r['date']<d]
        if len(past)<120: continue
        b=fit(past,lam,decay,d)
        for r in [r for r in R if r['date']==d]:
            ph,pa=pred(b,r['home'],r['away']); k=(d,r['home'],r['away'])
            out.append((int(r['home_pts']),int(r['away_pts']),ph,pa,LN.get(k)))
    res[(lam,decay)]=out
    T=np.array([o[0]+o[1] for o in out]); Pt=np.array([o[2]+o[3] for o in out]); M=np.array([o[0]-o[1] for o in out]); Pm=np.array([o[2]-o[3] for o in out])
    ln=[o for o in out if o[4] and o[4][1]]
    Tl=np.array([o[0]+o[1] for o in ln]); Pl=np.array([o[2]+o[3] for o in ln]); Ml=np.array([o[4][1] for o in ln])
    lm=[o for o in out if o[4]]
    Mm=np.array([o[0]-o[1] for o in lm]); Pmm=np.array([o[2]-o[3] for o in lm]); Lm=np.array([o[4][0] for o in lm])
    print(f"lam {lam:2} decay {decay}: n={len(out)} total miss {np.std(T-Pt):.1f} | lined totals n={len(ln)} ours {np.std(Tl-Pl):.2f} mkt {np.std(Tl-Ml):.2f} | lined margins n={len(lm)} ours {np.std(Mm-Pmm):.2f} mkt {np.std(Mm-Lm):.2f}")
import pickle; pickle.dump(res,open('rating_res.pkl','wb'))
