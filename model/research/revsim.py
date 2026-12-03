import numpy as np
from itertools import combinations
rng=np.random.default_rng(21); N=300_000
# home, away, market home margin, revenge sign (+1 home is revenge team, -1 away is revenge team, 0 none)
G=[('PHI','DEN',-6.5,0),('DET','MEM',7.5,0),('BOS','CHA',12.5,-1),('DAL','ORL',1.5,0),('OKC','BKN',11.5,-1),
   ('SAS','TOR',13.5,0),('NOP','LAL',-9.5,0),('MIL','NYK',-8.5,+1),('ATL','IND',6.0,-1),('PHX','SAC',10.5,-1),('LAC','MIN',-5.5,+1)]
bl=['1-5','6-10','11-15','16-20','21-25','26+']
lab=[[f"{h} {b}" for b in bl]+[f"{a} {b}" for b in bl] for h,a,*_ in G]
def sim(shift,p):
    O=np.zeros((len(G),N),np.int16)
    for g,(h,a,mk,rv) in enumerate(G):
        c=mk+shift*rv
        m=np.round(rng.normal(c,12.5,N))
        while (m==0).any(): z=m==0; m[z]=np.round(rng.normal(c,12.5,z.sum()))
        aa=np.abs(m); push=(aa<=3)&(rng.random(N)<p); m[push]=np.sign(m[push])*(aa[push]+rng.integers(3,6,push.sum()))
        O[g]=(m<0)*6+np.digitize(np.abs(m),[5.5,10.5,15.5,20.5,25.5])
    return O
models={(s,p):sim(s,p) for s in (0,2.5,5) for p in (0.0,0.3,0.5)}
trip=list(combinations(range(len(G)),3))
def build(O):
    probs=[np.bincount(O[g],minlength=12)/N for g in range(len(G))]
    al={};cp={}
    for g in range(len(G)):
        srt=np.argsort(probs[g])[::-1]; gap=probs[g][srt[0]]-probs[g][srt[1]]
        k=1 if gap>=.05 else (3 if gap<=.015 else 2); top=list(srt[:k]); al[g]=top
        w=probs[g][top]/probs[g][top].sum()
        for o,ww in zip(top,w): cp[(g,o)]=max(1,int(np.ceil(9*ww)))
    mask=np.ones(N,bool); out=[]; lc={}
    for _ in range(30):
        best=(-1,None)
        for (i,j,k) in trip:
            for a in al[i]:
                if lc.get((i,a),0)>=cp[(i,a)]: continue
                for b in al[j]:
                    if lc.get((j,b),0)>=cp[(j,b)]: continue
                    for c in al[k]:
                        if lc.get((k,c),0)>=cp[(k,c)] or (i,a,j,b,k,c) in out: continue
                        v=(mask&(O[i]==a)&(O[j]==b)&(O[k]==c)).sum()
                        if v>best[0]: best=(v,(i,a,j,b,k,c))
        if best[1] is None: break
        i,a,j,b,k,c=best[1]; out.append(best[1]); mask&=~((O[i]==a)&(O[j]==b)&(O[k]==c))
        for x in [(i,a),(j,b),(k,c)]: lc[x]=lc.get(x,0)+1
    return out,al
def cov(O,out):
    m=np.zeros(N,bool)
    for (i,a,j,b,k,c) in out: m|=(O[i]==a)&(O[j]==b)&(O[k]==c)
    return m.mean()
def code(l):
    for g in range(len(G)):
        if l in lab[g]: return g,lab[g].index(l)
mixed="""SAS 26+,LAL 6-10,ATL 6-10;DET 6-10,SAS 26+,PHX 6-10;DEN 6-10,LAL 6-10,MIN 6-10;DET 6-10,LAL 6-10,NYK 6-10;SAS 26+,LAL 11-15,ATL 6-10;DET 6-10,ATL 6-10,MIN 6-10;DEN 6-10,SAS 26+,NYK 6-10;OKC 6-10,LAL 6-10,PHX 6-10;SAS 11-15,LAL 6-10,ATL 6-10;DEN 6-10,ATL 6-10,PHX 6-10;OKC 6-10,SAS 26+,MIN 6-10;LAL 11-15,NYK 6-10,MIN 6-10;DEN 6-10,DET 6-10,OKC 6-10;SAS 11-15,NYK 6-10,PHX 6-10;DET 6-10,SAS 26+,PHX 11-15;OKC 6-10,LAL 11-15,PHX 6-10;BOS 26+,OKC 11-15,MIN 6-10;BOS 6-10,DAL 6-10,MIN 6-10;SAS 11-15,LAL 11-15,ATL 6-10;DEN 6-10,DET 6-10,OKC 11-15;ORL 6-10,OKC 6-10,NYK 6-10;DET 6-10,BOS 11-15,DAL 6-10;DEN 6-10,BOS 26+,DAL 6-10;BOS 6-10,ORL 6-10,ATL 6-10;DET 6-10,BOS 26+,ORL 6-10;BOS 11-15,ATL 6-10,PHX 11-15;DET 6-10,BOS 6-10,NYK 11-15;BOS 6-10,DAL 6-10,MIN 11-15;BOS 26+,ATL 6-10,PHX 11-15;BOS 11-15,ORL 6-10,NYK 11-15"""
mixed=[tuple(x for l in s.split(',') for x in code(l)) for s in mixed.split(';')]
rev,al=build(models[(2.5,0.3)])
print("Picked bands with half-strength revenge shift (2.5 pts):")
for g in al: print("  ",G[g][1]+'@'+G[g][0],[lab[g][o] for o in al[g]])
print(f"\n{'P(at least 1 hit) under ->':34}"+"".join(f"rev{s}/push{p}".rjust(14) for (s,p) in models))
for name,st in [('MIXED set (current)',mixed),('REVENGE-adjusted set',rev)]:
    print(f"{name:34}"+"".join(f"{cov(O,st):14.1%}" for O in models.values()))
print("\nREVENGE SET")
for n,(i,a,j,b,k,c) in enumerate(rev,1):
    p=((models[(2.5,0.3)][i]==a)&(models[(2.5,0.3)][j]==b)&(models[(2.5,0.3)][k]==c)).mean()
    print(f"| {n} | {lab[i][a]} | {lab[j][b]} | {lab[k][c]} | 1 in {1/p:.0f} |")
