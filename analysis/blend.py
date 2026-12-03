exec(open('../data/shape.py').read().split("rng=np.random.default_rng(7)")[0])
rng=np.random.default_rng(7); folds=rng.permutation(len(Y))%10
PA=np.array([probA(l,r,seed=i) for i,(l,r) in enumerate(X)]); PB=np.zeros_like(PA)
for f in range(10):
    tr,te=folds!=f,folds==f; PB[te]=probB(fitB(X[tr],Y[tr]),X[te])
for w in (0,.1,.2,.3,.5):
    P=(1-w)*PA+w*PB; s=np.log(P[np.arange(len(Y)),Y])
    d=s-np.log(PA[np.arange(len(Y)),Y]); print(f"{int(w*100)}% learned + {int((1-w)*100)}% current: log-score {s.mean():.3f}  vs current {d.mean():+.3f} (se {d.std(ddof=1)/np.sqrt(len(d)):.3f})")
