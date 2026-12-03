exec(open('../data/common.py').read())
import pickle, collections
SLATE=[('MIA','WAS',10.0,0),('CHI','CLE',-3.0,-1),('POR','UTA',9.5,-1)]
def mix(slate,n,seed,wq={0:.35,.2:.4,.4:.25},wr={0:.3,2.5:.4,5:.3}):
    parts=[];k=0
    for s,ws in wr.items():
        for p,wp in {0:.25,.3:.5,.5:.25}.items():
            for q,w in wq.items(): parts.append(kit.simulate(slate,max(1,int(n*ws*wp*w)),seed+k,s,p,q)); k+=1
    return np.concatenate(parts,axis=1)
# real-error grader: resample actual market misses (big-favorite pool kept separate, oriented to the favourite)
K=sorted(LN); ln=np.array([LN[k][0] for k in K]); mm=np.array([GM[k][0]-GM[k][1] for k in K])
big=np.abs(ln)>=8; e_big=(mm-ln)[big]*np.sign(ln[big]); e_oth=(mm-ln)[~big]
def empsim(slate,n=300_000,seed=5,shift=2.5):
    rng=np.random.default_rng(seed); out=np.zeros((len(slate),n),np.int8)
    for g,(h,a,l,rv) in enumerate(slate):
        e=rng.choice(e_big,n)*np.sign(l) if abs(l)>=8 else rng.choice(e_oth,n)
        m=np.round(l+shift*rv+e); m[m==0]=np.sign(l+1e-9)
        out[g]=(m<0)*6+np.digitize(np.abs(m),[5.5,10.5,15.5,20.5,25.5])
    return out
T={'Q0':kit.simulate(SLATE,300_000,901,q=0),'Q.2':kit.simulate(SLATE,300_000,902,q=.2),'Q.4':kit.simulate(SLATE,300_000,904,q=.4),'real errors':empsim(SLATE)}
base=pickle.load(open('../data/sets.pkl','rb'))['new (Q 0/.2/.4)']
train=mix(SLATE,240_000,1); Bd=kit.Builder(SLATE,train)
sets={'baseline 39 (rows 41-79)':base}
# P4/P5: more WAS/UTA upset slips, more CHI slips
sets['P4 +more upsets (4 each)']=Bd.build(39,{('upset',0):4,('upset',2):4,('blowout',0):2,('blowout',2):2})
sets['P5 +CHI forced (12 CHI)']=Bd.build(39,{('upset',0):2,('upset',2):2,('blowout',0):2,('blowout',2):2,('upset',1):12})
# P32: many restarts (random starts + swap search), keep best on training sims
best=None;bs=-1;rng=np.random.default_rng(0)
for r in range(40):
    S=list(rng.choice(len(Bd.cands),39,replace=False))
    for _ in range(10):
        imp=False
        for pos in range(39):
            others=np.bitwise_or.reduce(Bd.C[S[:pos]+S[pos+1:]],axis=0)
            gain=np.bitwise_count(Bd.C&~others).sum(1).astype(np.int64); gain[S]=-1
            nb=int(np.argmax(gain))
            if gain[nb]>np.bitwise_count(Bd.C[S[pos]]&~others).sum(): S[pos]=nb; imp=True
        if not imp: break
    sc=Bd.score(S)
    if sc>bs: bs,best=sc,S
sets['P32 40 random restarts']=[Bd.cands[x] for x in best]
# P34: bagging - rebuild on 25 resampled model settings, keep the slips that show up most
cnt=collections.Counter(); rng=np.random.default_rng(3)
for b in range(25):
    q=rng.choice([0,.2,.4,.6]); s=rng.choice([0,2.5,5]); p=rng.choice([0,.3,.5])
    tr=kit.simulate(SLATE,120_000,100+b,s,p,q); cnt.update(kit.Builder(SLATE,tr).build(39,{}))
sets['P34 bagged (most common 39)']=[s for s,_ in cnt.most_common(39)]
# P35: same baseline graded with revenge off (in case revenge is priced in)
print(f"{'set':30}"+"".join(f"{k:>12}" for k in T))
for nm,s in sets.items(): print(f"{nm:30}"+"".join(f"{kit.grade(t,s):12.1%}" for t in T.values()))
print(f"\nreal-error pools: big favs n={len(e_big)} (avg vs line {e_big.mean():+.1f}, sd {e_big.std():.1f}), others n={len(e_oth)} (sd {e_oth.std():.1f})")
