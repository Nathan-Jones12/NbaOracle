exec(open('../data/common.py').read())
import pickle, collections, time
kit.SD=13.0
rows=pickle.load(open('rows.pkl','rb'))
def centre(r):
    c=r['line'] if r['line'] is not None else 0.8*r['pred']+0.6
    if r['rev']!=0:
        rev_team_is_dog = (r['rev']==1 and c<0) or (r['rev']==-1 and c>0)
        c+= r['rev']*(4.0 if rev_team_is_dog else 1.5)
    return c
def sim_night(cs,lines,n,seed):
    rng=np.random.default_rng(seed); out=np.zeros((len(cs),n),np.int8)
    for g,(c,l) in enumerate(zip(cs,lines)):
        m=rng.normal(c,13.0,n); cl=np.abs(m)<=3; pu=cl&(rng.random(n)<.3); m[pu]+=np.sign(m[pu])*rng.uniform(3,5,pu.sum())
        if abs(l)>=8:
            fs=np.sign(l); h=(m*fs>=16)&(rng.random(n)<.25); m[h]=fs*rng.uniform(9,15.99,h.sum())
        m=np.round(m); m[m==0]=1; out[g]=(m<0)*6+np.digitize(np.abs(m),[5.5,10.5,15.5,20.5,25.5])
    return out
bydate=collections.defaultdict(list)
for r in rows: bydate[r['k'][0]].append(r)
res=[]; t0=time.time()
for d in sorted(bydate):
    R=bydate[d]
    if len(R)<3: continue
    cs=[centre(r) for r in R]; ls=[r['line'] if r['line'] is not None else 0.8*r['pred']+0.6 for r in R]
    sl=[(r['k'][1],r['k'][2],c,0) for r,c in zip(R,cs)]
    tr=sim_night(cs,ls,100_000,1); B=kit.Builder(sl,tr); S=B.build(39,{})
    p=kit.grade(sim_night(cs,ls,100_000,2),S)
    actual=np.array([[code(r['m'])] for r in R],np.int8)
    win=[s for s in S if actual[s[0],0]==s[1] and actual[s[2],0]==s[3] and actual[s[4],0]==s[5]]
    lab=kit.labels(sl)
    res.append(dict(d=d,n=len(R),p=p,win=[" · ".join(lab[g][c] for g,c in ((s[0],s[1]),(s[2],s[3]),(s[4],s[5]))) for s in win],
                    legs_right=[(R[g]['k'],lab[g][actual[g,0]]) for g in range(len(R))], S=S, R=R, lab=lab, actual=actual))
    print(f"{d} ({len(R)} games): model {p:.0%} -> {len(win)} hit(s) {res[-1]['win']}", flush=True)
print(f"\nNIGHTS {len(res)} | expected nights with a hit {sum(x['p'] for x in res):.1f} | actual {sum(1 for x in res if x['win'])} | total winning slips {sum(len(x['win']) for x in res)}  ({time.time()-t0:.0f}s)")
pickle.dump(res,open('bt.pkl','wb'))
