import numpy as np
from itertools import combinations
G=[('PHI','DEN',-6.5,0),('DET','MEM',7.5,0),('BOS','CHA',12.5,-1),('DAL','ORL',1.5,0),('OKC','BKN',11.5,-1),
   ('SAS','TOR',13.5,0),('NOP','LAL',-9.5,0),('MIL','NYK',-8.5,+1),('ATL','IND',6.0,-1),('PHX','SAC',10.5,-1),('LAC','MIN',-5.5,+1)]
bl=['1-5','6-10','11-15','16-20','21-25','26+']
lab=[[f"{h} {b}" for b in bl]+[f"{a} {b}" for b in bl] for h,a,*_ in G]
def sim(N,seed,shift=2.5,p=0.3):
    rng=np.random.default_rng(seed); O=np.zeros((len(G),N),np.int8)
    for g,(h,a,mk,rv) in enumerate(G):
        c=mk+shift*rv; m=np.round(rng.normal(c,12.5,N))
        while (m==0).any(): z=m==0; m[z]=np.round(rng.normal(c,12.5,z.sum()))
        aa=np.abs(m); push=(aa<=3)&(rng.random(N)<p); m[push]=np.sign(m[push])*(aa[push]+rng.integers(3,6,push.sum()))
        O[g]=(m<0)*6+np.digitize(np.abs(m),[5.5,10.5,15.5,20.5,25.5])
    return O
def code(l):
    for g in range(len(G)):
        if l in lab[g]: return g,lab[g].index(l)
def parse(txt): return [tuple(x for l in s.split(',') for x in code(l.strip())) for s in txt.strip().split(';')]
REV=parse("""DET 6-10,OKC 6-10,NYK 6-10;DEN 6-10,BOS 6-10,LAL 6-10;DEN 6-10,SAS 26+,PHX 6-10;DET 6-10,LAL 6-10,PHX 6-10;BOS 6-10,OKC 6-10,ATL 6-10;DEN 6-10,NYK 6-10,MIN 6-10;OKC 6-10,SAS 26+,LAL 6-10;DEN 6-10,OKC 6-10,SAS 6-10;DAL 6-10,NYK 6-10,ATL 6-10;DET 6-10,LAL 11-15,PHX 6-10;BOS 6-10,SAS 11-15,MIN 6-10;BOS 6-10,SAS 26+,MIN 6-10;DET 6-10,LAL 6-10,PHX 11-15;DEN 6-10,OKC 6-10,SAS 11-15;BOS 11-15,ATL 6-10,PHX 6-10;BOS 6-10,SAS 6-10,PHX 6-10;OKC 11-15,SAS 26+,NYK 6-10;SAS 6-10,LAL 6-10,MIN 6-10;DEN 6-10,DET 6-10,OKC 11-15;OKC 11-15,SAS 11-15,NYK 6-10;LAL 11-15,ATL 6-10,PHX 11-15;BOS 11-15,DAL 6-10,MIN 6-10;BOS 11-15,NYK 6-10,MIN 1-5;OKC 11-15,NYK 11-15,ATL 6-10;DAL 6-10,LAL 11-15,ATL 1-5;DET 11-15,BOS 11-15,ATL 1-5;DAL 6-10,NYK 11-15,MIN 1-5;DEN 11-15,DET 11-15,DAL 6-10;DEN 11-15,DAL 1-5,LAL 11-15;BOS 11-15,LAL 11-15,NYK 11-15""")
