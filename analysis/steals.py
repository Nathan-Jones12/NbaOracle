exec(open('../data/pick.py').read().split("parts=[];k=0")[0])
import pickle
PICK=pickle.load(open('pick.pkl','rb'))
def squeeze(out,games,drop,seed):
    # make close finishes (1-5 either side) rarer in the given games: drop that share of them, redraw from the same game's non-close outcomes
    rng=np.random.default_rng(seed); out=out.copy()
    for g in games:
        close=np.isin(out[g],[0,6]); idx=np.where(close&(rng.random(out.shape[1])<drop))[0]
        pool=out[g][~close]; out[g,idx]=rng.choice(pool,len(idx))
    return out
def world(r,q,n,seed,drop): return squeeze(sim([10.5,np.array([-7.0,-3.0]),10.5-r],q,n,seed),[0,2],drop,seed+1)
def mixture(drop,n=900_000):
    parts=[];k=0
    for r,wr in {2.5:.3,4:.4,6:.3}.items():
        for q,wq in {0:.3,.25:.4,.4:.3}.items(): parts.append(world(r,q,int(n*wr*wq),k+50,drop)); k+=1
    return np.concatenate(parts,axis=1)
for drop in (0,.2,.4):
    M=mixture(drop); c=M[0]*144+M[1]*12+M[2]; P=np.bincount(c,minlength=1728)/M.shape[1]
    S=[(0,int(x//144),1,int(x//12%12),2,int(x%12)) for x in np.argsort(-P)[:39]]
    T0=mixture(0,300_000); T4=mixture(.4,300_000)
    print(f"built assuming {int(drop*100)}% fewer close MIA/POR games: changes {len(set(S)-set(PICK))} slips | if no effect {kit.grade(T0,S):.1%} (pick {kit.grade(T0,PICK):.1%}) | if full effect {kit.grade(T4,S):.1%} (pick {kit.grade(T4,PICK):.1%})")
    if drop==.2:
        lab=kit.labels(SL); f=lambda s:" · ".join(lab[g][cc] for g,cc in ((s[0],s[1]),(s[2],s[3]),(s[4],s[5])))
        print("   drop:",[PICK.index(s)+1 for s in PICK if s not in S]); print("   add:",[f(s) for s in S if s not in PICK]); pickle.dump(S,open('pick_steals.pkl','wb'))
