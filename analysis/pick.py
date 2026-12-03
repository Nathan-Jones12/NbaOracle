import sys,pickle,numpy as np,itertools
sys.path.insert(0,'../model'); import kit
SL=[('MIA','WAS',10.5,0),('CHI','CLE',-3.5,-1),('POR','UTA',10.5,-1)]
def sim(centres,q,n,seed):
    rng=np.random.default_rng(seed); out=np.zeros((3,n),np.int64)
    for g,c in enumerate(centres):
        cc=rng.choice(np.atleast_1d(c),n); m=rng.normal(cc,13.0,n)
        cl=np.abs(m)<=3; pu=cl&(rng.random(n)<.3); m[pu]+=np.sign(m[pu])*rng.uniform(3,5,pu.sum())
        if abs(SL[g][2])>=8 and q>0:
            fs=np.sign(SL[g][2]); fm=m*fs; h=(fm>=16)&(rng.random(n)<q); m[h]=fs*rng.uniform(9,15.99,h.sum())
        m=np.round(m); m[m==0]=1; out[g]=(m<0)*6+np.digitize(np.abs(m),[5.5,10.5,15.5,20.5,25.5])
    return out
def world(uta_rev,q,n,seed): return sim([10.5,np.array([-3.5-1.5-2,-3.5-1.5+2]),10.5-uta_rev],q,n,seed)
parts=[];k=0
for r,wr in {2.5:.3,4:.4,6:.3}.items():
    for q,wq in {0:.3,.25:.4,.4:.3}.items(): parts.append(world(r,q,int(900_000*wr*wq),k)); k+=1
M=np.concatenate(parts,axis=1); code=M[0]*144+M[1]*12+M[2]; P=np.bincount(code,minlength=1728)/M.shape[1]
top=np.argsort(-P)[:39]; S=[(0,int(c//144),1,int(c//12%12),2,int(c%12)) for c in top]
old=pickle.load(open('sets.pkl','rb'))['new (Q 0/.2/.4)']
truths={f"UTA rev {r}, Q {q}":world(r,q,300_000,500+int(r*10+q*100)) for r in (2.5,4,6) for q in (0,.25,.4)}
g=lambda X:[kit.grade(t,X) for t in truths.values()]
for nm,X in (('original 41-79',old),('PICK',S)): v=g(X); print(f"{nm:16} avg {np.mean(v):.1%}  worst {min(v):.1%}  best {max(v):.1%}  (mixture {kit.grade(M,X):.1%})")
lab=kit.labels(SL); f=lambda s:" · ".join(lab[gg][c] for gg,c in ((s[0],s[1]),(s[2],s[3]),(s[4],s[5])))
odds=lambda s:int(round(1/P[s[1]*144+s[3]*12+s[5]]))
print("\nPICK in order:"); [print(f"{n}|{f(s)}|{odds(s)}") for n,s in enumerate(S,1)]
print("\nsame as original:",len(set(S)&set(old)))
pickle.dump(S,open('pick.pkl','wb'))
