import numpy as np, pickle
exec(open('patterns.py').read().split('print(f"{len(rows)} games')[0].replace("print(","(lambda *a,**k:None)("))
exp=np.array([r['exp'] for r in rows]); m=np.array([r['m'] for r in rows])
k=np.polyfit(exp,m,1); e2=k[0]*exp+k[1]; resid=(m-e2)*np.sign(e2+1e-9)   # error from favourite's view
bigpool=resid[np.abs(e2)>=6]; smallpool=resid[np.abs(e2)<6]
print(f"real error pools: big favs n={len(bigpool)} (sd {bigpool.std():.1f}), others n={len(smallpool)} (sd {smallpool.std():.1f})")
exec(open('ga_setup.py').read())
E=pickle.load(open('ensemble.pkl','rb')); S=E['SETS']
sets={'Expand-and-shrink':E['FINAL'],'Spurs anchor':S['Spurs'],'No-Spurs':S['NoSpursRun0'],'Revenge':REV,'Mixed':S['Mixed'],'CompFactor':S['CompFactor']}
def outcome(x): return (x<0)*6+np.digitize(np.abs(x),[5.5,10.5,15.5,20.5,25.5])
def empsim(N,seed,scale):
    rng=np.random.default_rng(seed); O=np.zeros((len(G),N),np.int8)
    for g,(h,a,mk,rv) in enumerate(G):
        c=mk+2.5*rv; pool=bigpool if abs(c)>=6 else smallpool
        sd_target=12.5 if scale else pool.std()
        e=rng.choice(pool,N)*(sd_target/pool.std())
        x=np.round(c+np.sign(c)*e); x[x==0]=np.sign(c)
        O[g]=outcome(x)
    return O
def cov(O,sl):
    mm=np.zeros(O.shape[1],bool)
    for (i,a,j,b,kk,c) in sl: mm|=(O[i]==a)&(O[j]==b)&(O[kk]==c)
    return mm.mean()
Oa=empsim(300_000,1,True); Ob=empsim(300_000,2,False)
pr=np.bincount(Oa[5],minlength=12)/Oa.shape[1]
print(f"Spurs under real-error grader: 16+ = {pr[3:6].sum():.0%}, 11-15 = {pr[2]:.0%}, 6-10 = {pr[1]:.0%}")
print(f"\n{'Set':20}{'real errors (line-accuracy)':>30}{'real errors (raw width)':>26}")
for kk,sl in sets.items(): print(f"{kk:20}{cov(Oa,sl):>30.1%}{cov(Ob,sl):>26.1%}")
