exec(open('comp.py').read().split('# caps per leg according to confidence')[0].replace('print(','(lambda *a,**k:None)('))
import numpy as np
from itertools import combinations
trip=list(combinations(range(len(G)),3))
probs=[np.bincount(OL[g],minlength=12)/N for g in range(len(G))]
def build(allowed,O,caps):
    mask=np.ones(N,bool); out=[]; lc={}
    for _ in range(30):
        best=(-1,None)
        for (i,j,k) in trip:
            for a in allowed[i]:
                if lc.get((i,a),0)>=caps[(i,a)]: continue
                for b in allowed[j]:
                    if lc.get((j,b),0)>=caps[(j,b)]: continue
                    for c in allowed[k]:
                        if lc.get((k,c),0)>=caps[(k,c)] or (i,a,j,b,k,c) in out: continue
                        v=(mask&(O[i]==a)&(O[j]==b)&(O[k]==c)).sum()
                        if v>best[0]: best=(v,(i,a,j,b,k,c))
        if best[1] is None: break
        i,a,j,b,k,c=best[1]; out.append(best[1]); mask&=~((O[i]==a)&(O[j]==b)&(O[k]==c))
        for x in [(i,a),(j,b),(k,c)]: lc[x]=lc.get(x,0)+1
    return out
def cov(O,out):
    m=np.zeros(N,bool)
    for (i,a,j,b,k,c) in out: m|=(O[i]==a)&(O[j]==b)&(O[k]==c)
    return m.mean()
def setup(kfun):
    allowed={};caps={}
    for g in range(len(G)):
        k=kfun(g); top=list(np.argsort(probs[g])[::-1][:k]); allowed[g]=top
        w=probs[g][top]/probs[g][top].sum()
        for o,ww in zip(top,w): caps[(g,o)]=max(1,int(np.ceil(9*ww)))
    return allowed,caps
gap=[probs[g][np.argsort(probs[g])[::-1][0]]-probs[g][np.argsort(probs[g])[::-1][1]] for g in range(len(G))]
tests={'1 band per game':lambda g:1,'2 bands per game':lambda g:2,'3 bands per game':lambda g:3,'4 bands per game':lambda g:4,
       'adaptive: 1 if clear favorite band, 3 if near-tie, else 2':lambda g:1 if gap[g]>=.05 else (3 if gap[g]<=.015 else 2)}
print("gap between top-2 bands per game:",[f"{G[g][1]}@{G[g][0]} {gap[g]:.3f}" for g in range(len(G))])
for name,f in tests.items():
    al,cp=setup(f); out=build(al,OL,cp)
    print(f"{name:58} logic {cov(OL,out):.1%}  market {cov(OM,out):.1%}  ({len(out)} slips)")
al,cp=setup(tests['adaptive: 1 if clear favorite band, 3 if near-tie, else 2']); out=build(al,OL,cp)
print("\nADAPTIVE SET")
for n,(i,a,j,b,k,c) in enumerate(out,1):
    p=((OL[i]==a)&(OL[j]==b)&(OL[k]==c)).mean(); print(f"{n} | {lab[i][a]} | {lab[j][b]} | {lab[k][c]} | 1 in {1/p:.0f}")
print({G[g][1]+'@'+G[g][0]:[lab[g][o] for o in al[g]] for g in al})
