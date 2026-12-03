import sys,numpy as np,itertools
sys.path.insert(0,'../model'); import kit
kit.SD=13.0; SL=kit.DEC2
T=kit.simulate(SL,300_000,88,4,.3,.25); N=T.shape[1]; lab=kit.labels(SL)
B=kit.Builder(SL,kit.simulate(SL,240_000,9,4,.3,.25))
pv=np.array([((T[i]==a)&(T[j]==b)&(T[k]==c)).mean() for (i,a,j,b,k,c) in B.cands])
def stats(S):
    hits=np.zeros(N,np.int16); legs={}
    for (i,a,j,b,k,c) in S:
        hits+=(T[i]==a)&(T[j]==b)&(T[k]==c)
        for g,cd in ((i,a),(j,b),(k,c)): legs[(g,cd)]=legs.get((g,cd),0)+1
    p=[((T[i]==a)&(T[j]==b)&(T[k]==c)).mean() for (i,a,j,b,k,c) in S]; mx=sorted(legs,key=legs.get,reverse=True)[:3]
    return np.mean(p),hits.mean(),(hits>=1).mean(),(hits>=2).mean(),hits[hits>=1].mean(),", ".join(f"{lab[g][c]} x{legs[(g,c)]}" for g,c in mx),len(legs)
top=[B.cands[x] for x in np.argsort(-pv)[:39]]
opt=B.build(39,{})
def capped(cap):
    S=[];legs={}
    for x in np.argsort(-pv):
        s=B.cands[x]; L=[(s[0],s[1]),(s[2],s[3]),(s[4],s[5])]
        if all(legs.get(l,0)<cap for l in L): S.append(s); [legs.__setitem__(l,legs.get(l,0)+1) for l in L]
        if len(S)==39: break
    return S
print(f"Dec 2 slate (11 games), 39 slips. Expected hits = sum of slip chances; P(1+) = chance the NIGHT has a hit")
print(f"{'set':30}{'avg slip':>10}{'exp hits':>9}{'P(1+)':>7}{'P(2+)':>7}{'hits|hit':>9}  legs  top legs")
for nm,S in [('Most likely slips (anchors)',top)]+[(f'Cap: no leg in >{c} slips',capped(c)) for c in (15,10,7,5)]+[('Coverage optimizer (kit)',opt)]:
    a,e,p1,p2,cnd,tl,nl=stats(S); print(f"{nm:30}{'1 in %d'%(1/a):>10}{e:9.3f}{p1:7.1%}{p2:7.1%}{cnd:9.2f}  {nl:4}  {tl}")
