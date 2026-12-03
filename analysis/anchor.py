import sys,pickle,numpy as np,itertools
sys.path.insert(0,'../model'); import kit
kit.SD=13.0
SL=[('MIA','WAS',10.5,0),('CHI','CLE',-3.5,-1),('POR','UTA',10.5,-1)]
T=kit.simulate(SL,400_000,77,4,.3,.25); N=T.shape[1]
cands=list(itertools.product(range(12),range(12),range(12)))
P={c:((T[0]==c[0])&(T[1]==c[1])&(T[2]==c[2])).mean() for c in cands}
toS=lambda c:(0,c[0],1,c[1],2,c[2])
top39=[toS(c) for c in sorted(cands,key=lambda c:-P[c])[:39]]
old=pickle.load(open('sets.pkl','rb'))['new (Q 0/.2/.4)']
def stats(S):
    hits=np.zeros(N,np.int16)
    for (i,a,j,b,k,c) in S: hits+=(T[i]==a)&(T[j]==b)&(T[k]==c)
    p=[P[(s[1],s[3],s[5])] for s in S]
    legs={}
    for s in S:
        for g in range(3): legs[(g,s[2*g+1])]=legs.get((g,s[2*g+1]),0)+1
    lab=kit.labels(SL); mx=max(legs,key=legs.get)
    return dict(avg_slip=f"1 in {1/np.mean(p):.0f}", exp_hits=hits.mean(), p1=(hits>=1).mean(), p2=(hits>=2).mean(),
                cond=hits[hits>=1].mean(), top_leg=f"{lab[mx[0]][mx[1]]} in {legs[mx]}/39", distinct=len(legs))
B=kit.Builder(SL,kit.simulate(SL,240_000,5,4,.3,.25))
# trade-off curve: objective = P(>=1) + lam * expected hits
def build_lam(lam):
    pv=np.array([P[(c[1],c[3],c[5])] for c in B.cands]); S=[]; cov=np.zeros(B.C.shape[1],np.uint64)
    for _ in range(39):
        g=np.bitwise_count(B.C&~cov).sum(1)/ (B.C.shape[1]*64) + lam*pv; g[S]=-1
        n=int(np.argmax(g)); S.append(n); cov|=B.C[n]
    return [B.cands[x] for x in S]
rows=[('Max single-slip accuracy (top 39)',top39),('Your tracker set (well-rounded)',old)]+[(f"blend lam={l}",build_lam(l)) for l in (0.5,1,2,4)]
print(f"{'set':34}{'avg slip':>11}{'exp hits':>9}{'P(1+)':>7}{'P(2+)':>7}{'hits|hit':>9}  {'most-used leg':>18} legs")
for nm,S in rows:
    s=stats(S); print(f"{nm:34}{s['avg_slip']:>11}{s['exp_hits']:9.3f}{s['p1']:7.1%}{s['p2']:7.1%}{s['cond']:9.2f}  {s['top_leg']:>18} {s['distinct']}")
# rule-of-thumb: cap how many slips may share one leg, then take the most likely slips
def capped(cap):
    S=[];legs={}
    for c in sorted(cands,key=lambda c:-P[c]):
        if all(legs.get((g,c[g]),0)<cap for g in range(3)):
            S.append(toS(c)); [legs.__setitem__((g,c[g]),legs.get((g,c[g]),0)+1) for g in range(3)]
        if len(S)==39: break
    return S
print("\nsimple rule: take the most likely slips, but no leg in more than X slips")
for cap in (39,20,15,12,10,8):
    s=stats(capped(cap)); print(f"  X={cap:2}: P(1+) {s['p1']:.1%}  exp hits {s['exp_hits']:.3f}  avg slip {s['avg_slip']}")
