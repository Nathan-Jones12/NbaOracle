import time
exec(open('ga2.py').read().split("rng=np.random.default_rng(5)")[0].replace("print(","(lambda *a,**k:None)("))
S=list(range(0,30*600,600))
t=time.time(); others=np.bitwise_or.reduce(C[S[1:]],axis=0); gain=np.bitwise_count(C & ~others).sum(1); print("one position eval:",round(time.time()-t,3),"s")
