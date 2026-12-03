import numpy as np, time, pickle
exec(open('ga_setup.py').read())
NTR=120_000
O=sim(NTR,1)                      # TRAINING sims (search happens here)
probs=[np.bincount(O[g],minlength=12)/NTR for g in range(len(G))]
TOP=5
top=[list(np.argsort(probs[g])[::-1][:TOP]) for g in range(len(G))]
LEG={(g,o):np.packbits(O[g]==o) for g in range(len(G)) for o in top[g]}
cands=[(i,a,j,b,k,c) for (i,j,k) in combinations([g for g in range(len(G)) if g!=5],3) for a in top[i] for b in top[j] for c in top[k]]
C=np.stack([LEG[(i,a)]&LEG[(j,b)]&LEG[(k,c)] for (i,a,j,b,k,c) in cands]).view(np.uint64)
cnt=np.bitwise_count(C).sum(1)
keep=cnt>0; cands=[x for x,kp in zip(cands,keep) if kp]; C=C[keep]; cnt=cnt[keep]
cidx={s:n for n,s in enumerate(cands)}
print(f"candidate slips: {len(cands)}  (top {TOP} margins per game)")
def score(S): 
    m=np.bitwise_or.reduce(C[S],axis=0); return np.bitwise_count(m).sum()/NTR
def local_search(S,maxpass=8):
    S=list(S); best=score(S)
    for _ in range(maxpass):
        improved=False
        for pos in range(30):
            others=np.bitwise_or.reduce(C[S[:pos]+S[pos+1:]],axis=0)
            gain=np.bitwise_count(C & ~others).sum(1).astype(np.int64)
            gain[S]=-1
            cur=np.bitwise_count(C[S[pos]] & ~others).sum()
            nb=int(np.argmax(gain))
            if gain[nb]>cur: S[pos]=nb; improved=True
        new=score(S)
        if not improved or new<=best+1e-9: best=new; break
        best=new
    return S,best
rng=np.random.default_rng(5)
# --- batch 1: thousands of starting sets ---
wprob=[probs[g] for g in range(len(G))]
def winners_first():
    S=set()
    while len(S)<30:
        gs=tuple(sorted(rng.choice(len(G),3,replace=False)))
        legs=[]
        for g in gs:
            pg=np.array([wprob[g][o] for o in top[g]]); o=top[g][rng.choice(len(pg),p=pg/pg.sum())]; legs+= [g,o]
        s=tuple(legs)
        if s in cidx: S.add(cidx[s])
    return list(S)
def random_set(): return list(rng.choice(len(cands),30,replace=False))
def greedy(noise=0.0):
    S=[]; m=np.zeros(C.shape[1],np.uint64)
    for _ in range(30):
        g=np.bitwise_count(C & ~m).sum(1).astype(np.float64)
        if noise: g*=rng.uniform(1-noise,1+noise,len(g))
        g[S]=-1; n=int(np.argmax(g)); S.append(n); m|=C[n]
    return S
t=time.time()
starts=[('winners-first',winners_first()) for _ in range(1500)]+[('random',random_set()) for _ in range(1000)]
sc=[(score(S),kind,S) for kind,S in starts]
sc.sort(key=lambda z:-z[0])
print(f"BATCH 1: {len(starts)} starting sets scored in {time.time()-t:.0f}s")
for kind in ('winners-first','random'):
    v=[s for s,k,_ in sc if k==kind]; print(f"  {kind:14} best {max(v):.1%}  avg {np.mean(v):.1%}")
REVi=[cidx[s] for s in REV if s in cidx]
print(f"  current revenge set (greedy) on same sims: {score(REVi):.1%}  ({len(REVi)}/30 slips in pool)")
# --- batch 2: improve top starts + greedy variants with local search ---
t=time.time(); pool=[]
seeds=[S for _,_,S in sc[:4]]+[greedy(0)]+[greedy(0.15) for _ in range(3)]+[REVi+list(rng.choice(len(cands),30-len(REVi)))]
for n,S in enumerate(seeds):
    S2,b=local_search(S); pool.append((b,S2))
pool.sort(key=lambda z:-z[0])
print(f"\nBATCH 2: local search on {len(seeds)} sets ({time.time()-t:.0f}s): best {pool[0][0]:.2%}, worst {pool[-1][0]:.2%}")
# --- batch 3+: recombine best sets until no improvement ---
best_overall=pool[0][0]; rnd=3
while True:
    t=time.time(); elite=[S for _,S in pool[:6]]; children=[]
    for _ in range(5):
        a,b=rng.choice(len(elite),2,replace=False)
        union=list(set(elite[a])|set(elite[b]))
        # greedy pick 30 from union, then local search
        S=[]; m=np.zeros(C.shape[1],np.uint64)
        for _ in range(30):
            g=np.bitwise_count(C[union] & ~m).sum(1).astype(np.int64); g=[(v if union[i] not in S else -1) for i,v in enumerate(g)]
            n=union[int(np.argmax(g))]; S.append(n); m|=C[n]
        children.append(local_search(S))
    pool=sorted(pool+[(b,S) for S,b in children],key=lambda z:-z[0])[:12]
    print(f"BATCH {rnd}: recombined 5 children ({time.time()-t:.0f}s) -> best {pool[0][0]:.2%}")
    if pool[0][0]<=best_overall+0.0005 or rnd>=6: break
    best_overall=pool[0][0]; rnd+=1
pickle.dump(dict(pool=pool,cands=cands,top=top),open('ga_pool_nosas.pkl','wb'))
