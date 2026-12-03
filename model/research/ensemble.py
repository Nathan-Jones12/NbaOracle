import numpy as np, pickle, collections, time
from itertools import combinations
exec(open('ga_setup.py').read())
t0=time.time()
# ---------- 1. SMALL DATASET: every final slip we've built ----------
COMP=parse("""SAS 26+,LAL 6-10,ATL 6-10;DET 6-10,SAS 26+,PHX 6-10;DEN 6-10,LAL 6-10,MIN 6-10;DET 6-10,LAL 6-10,NYK 6-10;SAS 26+,LAL 11-15,ATL 6-10;DET 6-10,ATL 6-10,MIN 6-10;DEN 6-10,SAS 26+,NYK 6-10;OKC 6-10,LAL 6-10,PHX 6-10;SAS 11-15,LAL 6-10,ATL 6-10;DEN 6-10,ATL 6-10,PHX 6-10;DET 6-10,OKC 6-10,LAL 11-15;NYK 6-10,PHX 6-10,MIN 6-10;DEN 6-10,LAL 11-15,MIN 6-10;DEN 6-10,DET 6-10,PHX 11-15;DAL 6-10,OKC 6-10,NYK 6-10;ORL 6-10,OKC 6-10,NYK 6-10;OKC 6-10,NYK 11-15,MIN 6-10;DAL 6-10,OKC 11-15,PHX 6-10;ORL 6-10,OKC 11-15,PHX 11-15;BOS 11-15,DAL 6-10,PHX 11-15;ORL 6-10,SAS 11-15,LAL 11-15;BOS 16-20,DAL 6-10,PHX 11-15;DAL 6-10,NYK 11-15,MIN 11-15;BOS 11-15,OKC 11-15,SAS 11-15;BOS 11-15,ORL 6-10,ATL 1-5;BOS 16-20,OKC 11-15,ATL 1-5;DEN 11-15,DET 1-5,BOS 11-15;DEN 11-15,DET 1-5,BOS 16-20;SAS 11-15,NYK 11-15,ATL 1-5;DET 1-5,SAS 11-15,MIN 11-15""")
v=pickle.load(open('verify.pkl','rb')); A=pickle.load(open('ga_pool.pkl','rb')); B=pickle.load(open('ga_pool_nosas.pkl','rb'))
SETS={'Mixed':v['sets']['Mixed (earlier)'],'Revenge':REV,'CompFactor':COMP,'Spurs':v['sets']['Search #5 (train 13.9%)']}
for n,(b,S) in enumerate(A['pool'][:6]): SETS[f'SpursRun{n}']=[A['cands'][x] for x in S]
for n,(b,S) in enumerate(B['pool'][:6]): SETS[f'NoSpursRun{n}']=[B['cands'][x] for x in S]
seed_slips=sorted(set(s for st in SETS.values() for s in st))
print(f"Small dataset: {len(SETS)} final sets -> {len(seed_slips)} distinct slips")
# ---------- 3. ENSEMBLE SIMS: blend 9 versions of tonight ----------
scen=[(s,p) for s in (0,2.5,5) for p in (0.0,0.3,0.5)]
w={(s,p):{0:.3,2.5:.4,5:.3}[s]*{0.0:.25,0.3:.5,0.5:.25}[p] for s,p in scen}
def mixture(N,seed):
    parts=[sim(int(round(N*w[sp])),seed*100+i,*sp) for i,sp in enumerate(scen)]
    return np.concatenate(parts,axis=1)
NB=160_000
# ---------- 2. EXPAND: neighbors + crossovers ----------
def nb_band(o):  # adjacent bands same side (+ flip side only for 1-5)
    side,b=o//6,o%6; out=[side*6+x for x in (b-1,b+1) if 0<=x<=5]
    if b==0: out.append((1-side)*6)
    return out
probe=sim(200_000,31337,2.5,0.3)
gprob=[np.bincount(probe[g],minlength=12)/probe.shape[1] for g in range(len(G))]
top4=[list(np.argsort(gprob[g])[::-1][:4]) for g in range(len(G))]
def norm(legs):
    legs=sorted(legs); return tuple(x for l in legs for x in l)
big=set(seed_slips)
for s in seed_slips:
    legs=[(s[0],s[1]),(s[2],s[3]),(s[4],s[5])]
    for i in range(3):
        g,o=legs[i]
        for o2 in nb_band(o): big.add(norm(legs[:i]+[(g,o2)]+legs[i+1:]))         # move one leg a band
        used={l[0] for l in legs}
        for g2 in range(len(G)):
            if g2 in used: continue
            for o2 in top4[g2]: big.add(norm(legs[:i]+[(g2,o2)]+legs[i+1:]))      # swap one game
rng=np.random.default_rng(8)
for _ in range(20000):                                                            # crossovers
    a,b=rng.choice(len(seed_slips),2,replace=False)
    L=[(seed_slips[a][0],seed_slips[a][1]),(seed_slips[a][2],seed_slips[a][3]),(seed_slips[a][4],seed_slips[a][5]),
       (seed_slips[b][0],seed_slips[b][1]),(seed_slips[b][2],seed_slips[b][3]),(seed_slips[b][4],seed_slips[b][5])]
    pick=[L[x] for x in rng.choice(6,3,replace=False)]
    if len({p[0] for p in pick})==3: big.add(norm(pick))
big=sorted(big)
print(f"Expanded dataset: {len(big)} candidate slips ({time.time()-t0:.0f}s)")
# ---------- 4. BAGGING: optimize on several different sim batches ----------
def pack(O,slips):
    LEG={}
    def leg(g,o):
        if (g,o) not in LEG: LEG[(g,o)]=np.packbits(O[g]==o)
        return LEG[(g,o)]
    return np.stack([leg(s[0],s[1])&leg(s[2],s[3])&leg(s[4],s[5]) for s in slips]).view(np.uint64)
def optimize(C,passes=6):
    S=[]; m=np.zeros(C.shape[1],np.uint64)
    for _ in range(30):
        g=np.bitwise_count(C & ~m).sum(1).astype(np.int64); g[S]=-1; n=int(np.argmax(g)); S.append(n); m|=C[n]
    for _ in range(passes):
        imp=False
        for pos in range(30):
            others=np.bitwise_or.reduce(C[S[:pos]+S[pos+1:]],axis=0)
            g=np.bitwise_count(C & ~others).sum(1).astype(np.int64); g[S]=-1
            cur=np.bitwise_count(C[S[pos]] & ~others).sum()
            n=int(np.argmax(g))
            if g[n]>cur: S[pos]=n; imp=True
        if not imp: break
    return S, np.bitwise_count(np.bitwise_or.reduce(C[S],axis=0)).sum()/(C.shape[1]*64)
# prefilter: keep 12k slips with highest ensemble hit prob
Opre=mixture(NB,7); Cpre=pack(Opre,big); hp=np.bitwise_count(Cpre).sum(1)
keep=np.argsort(hp)[::-1][:12000]; big=[big[i] for i in keep]
print(f"Kept top {len(big)} by ensemble hit chance ({time.time()-t0:.0f}s)")
votes=collections.Counter(); runs=[]
for b in range(5):
    O=mixture(NB,200+b); C=pack(O,big); S,sc=optimize(C)
    runs.append([big[i] for i in S]); votes.update(big[i] for i in S)
    print(f"  bag {b+1}: train {sc:.2%} ({time.time()-t0:.0f}s)")
# ---------- 5. DISTILL: slips picked most often, then finish on a separate batch ----------
Osel=mixture(NB,999); cand=list(votes.keys()); Cs=pack(Osel,cand)
S=[]; m=np.zeros(Cs.shape[1],np.uint64)
order=sorted(range(len(cand)),key=lambda i:-votes[cand[i]])
for _ in range(30):
    g=np.bitwise_count(Cs & ~m).sum(1).astype(np.float64)
    g=g*(1+0.04*np.array([votes[c] for c in cand]))   # tie-break toward slips many runs agreed on
    g[S]=-1; n=int(np.argmax(g)); S.append(n); m|=Cs[n]
FINAL=[cand[i] for i in S]
print(f"Distilled from {len(cand)} voted slips; {sum(votes[c]>=3 for c in FINAL)} of 30 were picked in 3+ of 5 runs")
pickle.dump(dict(FINAL=FINAL,runs=runs,votes=votes,SETS=SETS),open('ensemble.pkl','wb'))
# ---------- 6. VERIFY on fresh sims ----------
def cov(O,sl):
    mm=np.zeros(O.shape[1],bool)
    for (i,a,j,b,k,c) in sl: mm|=(O[i]==a)&(O[j]==b)&(O[k]==c)
    return mm.mean()
Of=mixture(400_000,4444)
print(f"\nFRESH blended sims:")
for k,sl in [('Ensemble FINAL',FINAL),('Spurs anchor',SETS['Spurs']),('No-Spurs',SETS['NoSpursRun0']),('Revenge',REV),('Mixed',SETS['Mixed']),('CompFactor',COMP)]+[(f'bag run {i+1}',r) for i,r in enumerate(runs)]:
    print(f"  {k:16} {cov(Of,k=='x' or sl):.2%}")
print(f"\n{'':16}"+"".join(f"{s}/{p}".rjust(9) for s,p in scen))
Os={sp:sim(150_000,5000+i,*sp) for i,sp in enumerate(scen)}
for k,sl in [('Ensemble FINAL',FINAL),('Spurs anchor',SETS['Spurs'])]:
    print(f"{k:16}"+"".join(f"{cov(Os[sp],sl):9.1%}" for sp in scen))
print(f"done {time.time()-t0:.0f}s")
