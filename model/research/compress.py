import numpy as np, pickle
exec(open('ga_setup.py').read())
def simc(N,seed,q,shift=2.5,p=0.3):
    rng=np.random.default_rng(seed); O=np.zeros((len(G),N),np.int8)
    for g,(h,a,mk,rv) in enumerate(G):
        c=mk+shift*rv; m=np.round(rng.normal(c,12.5,N))
        while (m==0).any(): z=m==0; m[z]=np.round(rng.normal(c,12.5,z.sum()))
        aa=np.abs(m); push=(aa<=3)&(rng.random(N)<p); m[push]=np.sign(m[push])*(aa[push]+rng.integers(3,6,push.sum()))
        aa=np.abs(m); gt=(aa>=16)&(rng.random(N)<q); m[gt]=np.sign(m[gt])*rng.integers(9,16,gt.sum())   # garbage-time compression
        O[g]=(m<0)*6+np.digitize(np.abs(m),[5.5,10.5,15.5,20.5,25.5])
    return O
E=pickle.load(open('ensemble.pkl','rb')); S=E['SETS']
sets={'Expand-and-shrink':E['FINAL'],'Spurs anchor':S['Spurs'],'No-Spurs':S['NoSpursRun0'],'Revenge':REV,'Mixed':S['Mixed']}
def cov(O,sl):
    mm=np.zeros(O.shape[1],bool)
    for (i,a,j,b,k,c) in sl: mm|=(O[i]==a)&(O[j]==b)&(O[k]==c)
    return mm.mean()
qs=[0.0,0.2,0.4,0.6]
Os={q:simc(250_000,77+int(q*10),q) for q in qs}
for q in qs:
    pr=np.bincount(Os[q][5],minlength=12)/Os[q].shape[1]
    print(f"compression {q:.1f}: Spurs 16+ = {pr[3:6].sum():.0%}, 11-15 = {pr[2]:.0%}")
print(f"\n{'Set':20}"+"".join(f"comp {q:.1f}".rjust(11) for q in qs))
for k,sl in sets.items(): print(f"{k:20}"+"".join(f"{cov(Os[q],sl):11.1%}" for q in qs))
