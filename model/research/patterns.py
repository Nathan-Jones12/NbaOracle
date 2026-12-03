import numpy as np, json, collections, datetime as dt
exec(open('matchup.py').read().split("pairs={")[0].replace("print(","(lambda *a,**k:None)("))
OPP=json.load(open('opp.json'))
for t,o in OPP.items():
    poss=o['FGA']+0.44*o['FTA']-o['OR']+o['TO']
    o.update(TP_RATE=o['TPA']/o['FGA']*100, FT_RATE=o['FTA']/o['FGA']*100, TWOp=(o['FGM']-o['TPM'])/(o['FGA']-o['TPA'])*100, TOVp=o['TO']/poss*100)
avgS={k:np.mean([S[t][k] for t in S]) for k in S['LAL']}; avgO={k:np.mean([OPP[t][k] for t in OPP]) for k in OPP['LAL']}
Gs=sorted(G); hist=collections.defaultdict(list)   # team -> list of (date, margin, residual, home?, opp)
rows=[]
D0=lambda s: dt.date.fromisoformat(s)
for idx,((d,h,a),(hp,ap)) in enumerate(Gs):
    m=hp-ap
    if d>='2026-11-05':
        mu_,hca_,O_,D_=fit(Gs[:idx]); R_=O_+D_
        exp=hca_+R_[ix[h]]-R_[ix[a]]; res=m-exp
        def f(t):
            H=hist[t]; last=H[-1] if H else None
            dd=D0(d)
            rest=(dd-D0(last[0])).days if last else 3
            games4=sum(1 for x in H if (dd-D0(x[0])).days<=3)
            l3=np.mean([x[2] for x in H[-3:]]) if len(H)>=3 else 0
            streak=0
            for x in reversed(H):
                if H and (x[1]>0)==(H[-1][1]>0): streak+= 1 if x[1]>0 else -1
                else: break
            road=0
            for x in reversed(H):
                if not x[3]: road+=1
                else: break
            home=0
            for x in reversed(H):
                if x[3]: home+=1
                else: break
            return dict(b2b=float(rest==1), rested=float(rest>=3), g3in4=float(games4>=2), lastm=last[1] if last else 0,
                        bigloss=float(last is not None and last[1]<=-15), bigwin=float(last is not None and last[1]>=15),
                        form3=l3, streak=streak, roadtrip=road, homestand=home, ngames=len(H))
        fh,fa=f(h),f(a)
        prev=[x for x in hist[h] if x[4]==a]
        revenge= (1.0 if prev and prev[-1][1]<0 else (-1.0 if prev and prev[-1][1]>0 else 0.0))
        rows.append(dict(d=d,h=h,a=a,res=res,exp=exp,m=m,fh=fh,fa=fa,revenge=revenge))
    for t,o,mm,hm in ((h,a,m,True),(a,h,-m,False)):
        hist[t].append((d,mm,None,hm,o))
    # store residual for form (computed vs current fit for simplicity)
    if d>='2026-11-05':
        hist[h][-1]=(d,m,res,True,a); hist[a][-1]=(d,-m,-res,False,h)
    else:
        hist[h][-1]=(d,m,0.0,True,a); hist[a][-1]=(d,-m,0.0,False,h)
print(f"{len(rows)} games with fair (before-the-game) info")
cand={}
sit=['b2b','rested','g3in4','lastm','bigloss','bigwin','form3','streak','roadtrip','homestand']
names={'b2b':'Back-to-back (tired)','rested':'2+ days rest','g3in4':'3rd game in 4 nights','lastm':'Last game margin (bounce-back?)',
       'bigloss':'Lost last game by 15+ (bounce-back)','bigwin':'Won last game by 15+ (letdown)','form3':'Hot/cold vs expectation last 3',
       'streak':'Win/loss streak','roadtrip':'Games into a road trip','homestand':'Games into a homestand'}
for k in sit: cand[names[k]]=np.array([r['fh'][k]-r['fa'][k] for r in rows])
cand['Revenge game (lost last meeting)']=np.array([r['revenge'] for r in rows])
for nm,k in [('Points','PTS'),('FG%','FGp'),('3-pt %','TPp'),('3-pt rate','TP_RATE'),('FT rate','FT_RATE'),('Off. rebounds','OR'),('Def. rebounds','DR'),
             ('Assists','AST'),('Turnover %','TOVp'),('Steals','STL'),('Blocks','BLK'),('Fouls','PF'),('Pace','POSS')]:
    cand['Stat: '+nm]=np.array([S[r['h']][k]-S[r['a']][k] for r in rows])
for nm,(ko,kd) in {'3P% vs 3P% D':('TPp','TPp'),'3P volume vs 3s allowed':('TP_RATE','TP_RATE'),'2P% vs 2P% D':('TWOp','TWOp'),
                   'TOs vs TOs forced':('TOVp','TOVp'),'FT rate vs fouls allowed':('FT_RATE','FT_RATE'),'Assists vs assists allowed':('AST','AST')}.items():
    cand['Matchup: '+nm]=np.array([(S[r['h']][ko]-avgS[ko])*(OPP[r['a']][kd]-avgO[kd])-(S[r['a']][ko]-avgS[ko])*(OPP[r['h']][kd]-avgO[kd]) for r in rows])
res=np.array([r['res'] for r in rows]); dates=np.array([r['d'] for r in rows])
A=dates<'2026-11-19'; B=~A
def corr(x,y):
    if np.std(x)==0 or np.std(y)==0: return 0.0
    return np.corrcoef(x,y)[0,1]
print(f"discovery half: {A.sum()} games, test half: {B.sum()} games. Noise level per half ≈ ±{2/np.sqrt(A.sum()):.2f}\n")
print(f"{'Pattern':42}{'1st half':>9}{'2nd half':>9}  verdict")
out=[]
for k,x in cand.items():
    c1=corr(x[A],res[A]); c2=corr(x[B],res[B]); out.append((k,c1,c2))
for k,c1,c2 in sorted(out,key=lambda z:-abs(z[1])):
    th=2/np.sqrt(A.sum())
    v='REAL CANDIDATE' if abs(c1)>th*0.75 and abs(c2)>th*0.75 and np.sign(c1)==np.sign(c2) else ('faded = coincidence' if abs(c1)>th*0.75 else '')
    print(f"{k:42}{c1:>+9.2f}{c2:>+9.2f}  {v}")
# shuffle test: how many 'strong in 1st half' patterns appear by pure chance?
rng=np.random.default_rng(1); th=2/np.sqrt(A.sum())*0.75; cnt=[];both=[]
for _ in range(500):
    p=rng.permutation(res)
    c1=[abs(corr(x[A],p[A]))>th for x in cand.values()]; c2=[abs(corr(x[B],p[B]))>th for x in cand.values()]
    cnt.append(sum(c1)); both.append(sum(a and b for a,b in zip(c1,c2)))
real1=sum(abs(c1)>th for _,c1,_ in out)
print(f"\nSHUFFLE TEST ({len(cand)} patterns): pure luck gives ~{np.mean(cnt):.1f} 'strong in 1st half' patterns and ~{np.mean(both):.2f} that also hold in the 2nd half.")
print(f"Real data: {real1} strong in 1st half.")
# margin-shape patterns across halves
def bands(mask):
    a=np.abs(np.array([r['m'] for r in rows]))[mask]
    return [np.mean((a>=lo)&(a<=hi)) for lo,hi in [(1,5),(6,10),(11,15),(16,20),(21,25),(26,999)]]
print("\nMARGIN SHAPE  (1-5 / 6-10 / 11-15 / 16-20 / 21-25 / 26+)")
print("  1st half:",' '.join(f"{x:.0%}" for x in bands(A)))
print("  2nd half:",' '.join(f"{x:.0%}" for x in bands(B)))
am=np.abs(np.array([r['m'] for r in rows])); 
print(f"  exact 1-2 point games: 1st half {np.mean((am[A]<=2)):.0%}, 2nd half {np.mean((am[B]<=2)):.0%};  exact 5-8: {np.mean((am[A]>=5)&(am[A]<=8)):.0%} / {np.mean((am[B]>=5)&(am[B]<=8)):.0%}")
json.dump({'rows':[{k:(v if not isinstance(v,dict) else v) for k,v in r.items()} for r in rows]},open('pat_rows.json','w'),default=float)
