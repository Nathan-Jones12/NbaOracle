exec(open('../data/common.py').read())
import collections, datetime as dt
order = sorted(GM)
teams = sorted({k[1] for k in GM}); ix={t:i for i,t in enumerate(teams)}
def fit(games, lam=8.0):
    X=np.zeros((len(games),31)); y=np.zeros(len(games))
    for n,(h,a,mm) in enumerate(games): X[n,ix[h]]=1; X[n,ix[a]]=-1; X[n,30]=1; y[n]=mm
    P=lam*np.eye(31); P[30,30]=0; return np.linalg.solve(X.T@X+P,X.T@y)
D0=lambda s: dt.date.fromisoformat(s)
hist=collections.defaultdict(list); last=collections.defaultdict(lambda:None); meet={}
rows=[]; fitcache={}
for k in order:
    d,h,a=k; hp,ap=GM[k]; m=hp-ap
    if d>='2026-11-05':
        if d not in fitcache: fitcache[d]=fit([(kk[1],kk[2],GM[kk][0]-GM[kk][1]) for kk in order if kk[0]<d])
        b=fitcache[d]; pred=b[30]+b[ix[h]]-b[ix[a]]
        def feat(t):
            H=hist[t]; lg=H[-1] if H else None
            rest=(D0(d)-D0(lg[0])).days if lg else 3
            w=[x[1] for x in H if x[1]>0]; l=[-x[1] for x in H if x[1]<0]
            streak=0
            for x in reversed(H):
                if (x[1]>0)==(H[-1][1]>0): streak+=1 if x[1]>0 else -1
                else: break
            road=0
            for x in reversed(H):
                if not x[2]: road+=1
                else: break
            return dict(b2b=float(rest==1), rest=min(rest,4), lastm=lg[1] if lg else 0, streak=streak, roadtrip=road,
                        avgw=np.mean(w) if w else 8, avgl=np.mean(l) if l else 8, pace=np.mean([x[3] for x in H[-10:]]) if H else 225,
                        form5=np.mean([x[1] for x in H[-5:]]) if H else 0)
        fh,fa=feat(h),feat(a); p=meet.get(frozenset((h,a)))
        rev=0 if p is None else (1 if p==a else -1)
        rows.append(dict(k=k,m=m,pred=pred,line=LN[k][0] if k in LN else None,total=LN[k][1] if k in LN else None,fh=fh,fa=fa,rev=rev))
    hist[h].append((d,m,True,hp+ap)); hist[a].append((d,-m,False,hp+ap)); meet[frozenset((h,a))]=h if m>0 else a
print(f"games with pre-game info: {len(rows)}, with market line: {sum(r['line'] is not None for r in rows)}")
# ---------- P21: averaging method vs always-6-10 (per leg: right winner AND right band) ----------
def evalm(sel, centre):
    hitA=hit6=hitK=0; n=0
    for r in sel:
        c=centre(r); fav_home=c>0
        fav,dog=(r['fh'],r['fa']) if fav_home else (r['fa'],r['fh'])
        avg=(fav['avgw']+dog['avgl'])/2
        true=code(r['m']); base=0 if fav_home else 6
        hitA+= true==base+band(avg); hit6+= true==base+1
        sims=kit.simulate([('H','A',c,r['rev'])],20000,7,q=.2)[0]; hitK+= true==np.bincount(sims,minlength=12).argmax()
        n+=1
    return n, hitA/n, hit6/n, hitK/n
for name,sel,cen in [("all games, ratings favorite",rows,lambda r:r['pred']),("market-line games",[r for r in rows if r['line'] is not None],lambda r:r['line'])]:
    n,a,s,k=evalm(sel,cen); print(f"P21 {name} (n={n}): averaging method leg hit {a:.0%} | always 6-10 {s:.0%} | kit's top band {k:.0%}")
# ---------- P24/27-30: pattern elimination against MARKET residuals and ratings residuals ----------
feats={'home b2b':lambda r:r['fh']['b2b'],'away b2b':lambda r:r['fa']['b2b'],'rest edge':lambda r:r['fh']['rest']-r['fa']['rest'],
 'last-game margin edge':lambda r:r['fh']['lastm']-r['fa']['lastm'],'streak edge':lambda r:r['fh']['streak']-r['fa']['streak'],
 'away road-trip length':lambda r:r['fa']['roadtrip'],'form last 5 edge':lambda r:r['fh']['form5']-r['fa']['form5'],
 'avg win margin edge':lambda r:r['fh']['avgw']-r['fa']['avgw'],'avg loss margin edge':lambda r:r['fh']['avgl']-r['fa']['avgl'],'revenge':lambda r:r['rev']}
mk=[r for r in rows if r['line'] is not None]
print(f"\nP27-30 patterns: effect on how much home beat the LINE (n={len(mk)}) and beat RATINGS (n={len(rows)})")
for nm,f in feats.items():
    out=[]
    for sel,cen in ((mk,lambda r:r['line']),(rows,lambda r:r['pred'])):
        x=np.array([f(r) for r in sel],float); y=np.array([r['m']-cen(r) for r in sel])
        if x.std()==0: out.append("  n/a"); continue
        bb=np.polyfit(x,y,1)[0]; res=y-np.polyval(np.polyfit(x,y,1),x); se=np.sqrt(res@res/(len(y)-2)/((x-x.mean())@(x-x.mean())))
        out.append(f"{bb:+6.2f} (t={bb/se:+.1f})")
    print(f"  {nm:24} vs line {out[0]:16} vs ratings {out[1]}")
# pace -> spread of margins (pace test from earlier, now with market totals)
tt=[r for r in mk if r['total']]; tot=np.array([r['total'] for r in tt]); err=np.array([r['m']-r['line'] for r in tt]); hi=tot>=np.median(tot)
print(f"P30 pace: miss sd in high-total games {err[hi].std():.1f} vs low-total {err[~hi].std():.1f} (n={len(tt)})")
import pickle; pickle.dump(rows,open('../data/rows.pkl','wb'))
