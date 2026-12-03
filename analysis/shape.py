exec(open('../data/common.py').read())
import collections
from scipy.optimize import minimize
from scipy.special import expit
kit.SD=13.0
# ordered index: away 26+ ... away 1-5, home 1-5 ... home 26+  (0..11)
def oidx(code): return 5+(code+1) if code<6 else 11-code
def ocode(i): return i-6 if i>=6 else 11-i
meet={}; rev={}
for k in sorted(GM):
    p=meet.get(frozenset(k[1:])); rev[k]=0 if p is None else (1 if p==k[2] else -1); meet[frozenset(k[1:])]=k[1] if GM[k][0]>GM[k][1] else k[2]
K=sorted(LN); X=np.array([[LN[k][0],rev[k]] for k in K]); Y=np.array([oidx(code(GM[k][0]-GM[k][1])) for k in K])
# --- model A: current kit (normal 13 + push + compression .25 + revenge 4) -> band probs per game
def probA(line,rv,n=60000,seed=0):
    s=kit.simulate([('H','A',line,rv)],n,seed,4,.3,.25)[0]; p=np.bincount(s,minlength=12)/n
    return np.array([p[ocode(i)] for i in range(12)])
# --- model B: ordered logit, latent = b*line + c*rev, 11 free cutpoints (learned band widths)
def unpack(th): b,c=th[:2]; cut=np.cumsum(np.r_[th[2],np.exp(th[3:])]); return b,c,cut
def probB(th,x):
    b,c,cut=unpack(th); eta=b*x[:,0]+c*x[:,1]; s=0.13  # scale fixed via b
    F=expit((cut[None,:]-eta[:,None])); F=np.c_[np.zeros(len(x)),F,np.ones(len(x))]; return np.clip(np.diff(F,axis=1),1e-6,1)
def fitB(x,y):
    th0=np.r_[0.13,0.3,-3.0,np.log(np.full(10,0.55))]
    nll=lambda th:-np.log(probB(th,x)[np.arange(len(y)),y]).sum()+0.5*np.sum((th[3:]-np.log(0.55))**2)  # mild smoothing of band widths
    return minimize(nll,th0,method='L-BFGS-B').x
# --- model C: resample real line misses (smoothed), no other tweaks
def probC(errs,line,rv,n=60000,seed=0):
    rng=np.random.default_rng(seed); m=np.round(line+4*rv+rng.choice(errs,n)+rng.normal(0,2,n)); m[m==0]=1
    s=(m<0)*6+np.digitize(np.abs(m),[5.5,10.5,15.5,20.5,25.5]); p=np.bincount(s,minlength=12)/n
    return np.array([p[ocode(i)] for i in range(12)])
rng=np.random.default_rng(7); folds=rng.permutation(len(Y))%10
ll={'A current':[], 'B learned bands':[], 'C real misses':[]}; top={k:[] for k in ll}
PA=np.array([probA(l,r,seed=i) for i,(l,r) in enumerate(X)])
for f in range(10):
    tr,te=folds!=f,folds==f
    th=fitB(X[tr],Y[tr]); PB=probB(th,X[te])
    errs=np.array([GM[K[i]][0]-GM[K[i]][1]-LN[K[i]][0]-4*rev[K[i]] for i in np.where(tr)[0]])
    PC=np.array([probC(errs,l,r,seed=j) for j,(l,r) in enumerate(X[te])])
    for nm,P in (('A current',PA[te]),('B learned bands',PB),('C real misses',PC)):
        ll[nm]+=list(np.log(np.clip(P[np.arange(te.sum()),Y[te]],1e-6,1))); top[nm]+=list(P.argmax(1)==Y[te])
base=np.log(np.bincount(Y,minlength=12)/len(Y))[Y].mean()
print(f"{'model':18}{'avg log-score':>15}{'vs A':>8}{'top band right':>16}   (higher is better; 'just use season band shares' = {base:.3f})")
for nm in ll:
    a=np.array(ll[nm]); d=a-np.array(ll['A current'])
    print(f"{nm:18}{a.mean():15.3f}{d.mean():+8.3f} (se {d.std(ddof=1)/np.sqrt(len(d)):.3f}){np.mean(top[nm]):10.0%}")
th=fitB(X,Y); b,c,cut=unpack(th)
print("\nB fitted on all 129: revenge worth", f"{c/b:+.1f} pts", "| learned band chances for a -10.5 favourite (no revenge):")
pb=probB(th,np.array([[10.5,0]]))[0]; pa=probA(10.5,0)
for i in range(11,5,-1): print(f"   fav {kit.BANDS[i-6]:6} B {pb[i]:.0%}  A {pa[i]:.0%}")
print(f"   fav loses  B {pb[:6].sum():.0%}  A {pa[:6].sum():.0%}")
np.save('thB.npy',th)
