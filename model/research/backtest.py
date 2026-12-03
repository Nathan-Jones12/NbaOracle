import numpy as np, collections, json
from itertools import combinations
exec(open('patterns.py').read().split('print(f"{len(rows)} games')[0].replace("print(","(lambda *a,**k:None)("))
byn=collections.defaultdict(list)
for r in rows: byn[r['d']].append(r)
nights=[d for d in sorted(byn) if len(byn[d])>=5]
print(f"{len(nights)} past nights with 5+ games ({sum(len(byn[d]) for d in nights)} games)")
def outcome(x): return (x<0)*6+np.digitize(np.abs(x),[5.5,10.5,15.5,20.5,25.5])
rng=np.random.default_rng(1); NS=40000
def simnight(gs):
    O=np.zeros((len(gs),NS),np.int8)
    for g,r in enumerate(gs):
        c=r['exp']+2.5*r['revenge']; m=np.round(rng.normal(c,12.5,NS)); m[m==0]=np.sign(c+1e-9)
        aa=np.abs(m); pu=(aa<=3)&(rng.random(NS)<.3); m[pu]=np.sign(m[pu])*(aa[pu]+rng.integers(3,6,pu.sum()))
        O[g]=outcome(m)
    return O
def build(O,strategy):
    ng=O.shape[0]; probs=[np.bincount(O[g],minlength=12)/NS for g in range(ng)]
    favside=[0 if probs[g][:6].sum()>=.5 else 1 for g in range(ng)]; winp=[max(probs[g][:6].sum(),probs[g][6:].sum()) for g in range(ng)]
    if strategy=='6-10 on favorites':
        allowed={g:[favside[g]*6+1] for g in range(ng)}
    elif strategy=='top-2 bands (current method)':
        allowed={g:list(np.argsort(probs[g])[::-1][:2]) for g in range(ng)}
    elif strategy=='skip coin flips + top-2':
        keepg=sorted(range(ng),key=lambda g:-winp[g])[:max(4,ng-2)]
        allowed={g:(list(np.argsort(probs[g])[::-1][:2]) if g in keepg else []) for g in range(ng)}
    elif strategy=='anchor ladder':
        anc=int(np.argmax(winp)); allowed={g:list(np.argsort(probs[g])[::-1][:2]) for g in range(ng)}
        allowed[anc]=[favside[anc]*6+b for b in range(1,6)]
    elif strategy=='6-10/11-15 only (garbage-time view)':
        allowed={g:[favside[g]*6+1,favside[g]*6+2] for g in range(ng)}
    cands=[(i,a,j,b,k,c) for (i,j,k) in combinations(range(ng),3) for a in allowed[i] for b in allowed[j] for c in allowed[k]]
    if not cands: return []
    H=np.stack([(O[i]==a)&(O[j]==b)&(O[k]==c) for (i,a,j,b,k,c) in cands])
    S=[]; m=np.zeros(NS,bool)
    force_anchor = strategy=='anchor ladder'
    for _ in range(min(30,len(cands))):
        g=(H & ~m).sum(1).astype(float)
        if force_anchor and len(S)<25: g=g*np.array([1.0 if anc in (s[0],s[2],s[4]) else 0.0 for s in cands])
        g[S]=-1; n=int(np.argmax(g)); S.append(n); m|=H[n]
    return [cands[n] for n in S], m.mean()
strats=['top-2 bands (current method)','6-10 on favorites','skip coin flips + top-2','anchor ladder','6-10/11-15 only (garbage-time view)']
res={s:dict(hits=0,nights_hit=0,pred=[],legs=0,legtot=0,two=0) for s in strats}
for d in nights:
    gs=byn[d]; O=simnight(gs); real=[outcome(np.array([r['m']]))[0] for r in gs]
    for s in strats:
        out=build(O,s)
        if not out: continue
        sl,pp=out; res[s]['pred'].append(pp)
        h=[sum(real[g]==o for g,o in ((x[0],x[1]),(x[2],x[3]),(x[4],x[5]))) for x in sl]
        res[s]['hits']+=sum(v==3 for v in h); res[s]['nights_hit']+=any(v==3 for v in h)
        res[s]['two']+=sum(v==2 for v in h); res[s]['legs']+=sum(h); res[s]['legtot']+=3*len(sl)
print(f"\n{'Strategy':38}{'nights w/ hit':>14}{'model expected':>15}{'total hits':>11}{'2-of-3 slips':>13}{'leg accuracy':>13}")
for s in strats:
    r=res[s]; print(f"{s:38}{r['nights_hit']:>8}/{len(nights)}{np.sum(r['pred']):>13.1f}{r['hits']:>11}{r['two']:>13}{r['legs']/r['legtot']:>13.1%}")
