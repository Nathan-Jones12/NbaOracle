import numpy as np
rng=np.random.default_rng(1); n=1_000_000
def game(center,fav_home,q=.25,push=.3):
    m=rng.normal(center,13,n); m=np.where(m==0,0.1,m)
    cl=(np.abs(m)<=3)&(rng.random(n)<push); m[cl]=np.sign(m[cl])*rng.uniform(3.5,5.5,cl.sum())
    fs=1 if fav_home else -1; h=(m*fs>=16)&(rng.random(n)<q); m[h]=fs*rng.uniform(9,15.99,h.sum()); return m
bands=[(0.5,5.5,'1-5'),(5.5,10.5,'6-10'),(10.5,15.5,'11-15'),(15.5,20.5,'16-20'),(20.5,99,'21-25+')]
for nm,home,away,mod,mkt,fh in [('POR game','POR','UTA',6.5,10.5,True),('MIA game','MIA','WAS',10.5,10.5,True),('CHI game','CHI','CLE',-5,-3.5,False)]:
    M=game(mod,fh); K=game(mkt,fh)
    print(nm)
    for t,s in [(home,1),(away,-1)]:
        for lo,hi,b in bands:
            pm=np.mean((s*M>lo)&(s*M<hi)); pk=np.mean((s*K>lo)&(s*K<hi))
            if pm>.03: print(f"  {t} {b:7} model {pm:5.1%} book-ish {pk:5.1%} ratio {pm/pk:4.2f} -> value {pm/pk*0.74-1:+.2f}")
