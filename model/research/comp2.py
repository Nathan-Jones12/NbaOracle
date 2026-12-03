import numpy as np
from itertools import combinations
rng=np.random.default_rng(11); N=300_000
# (home, away, market home margin, LOGIC home margin, logic sd, primary, secondary, conf_primary)
G=[('PHI','DEN',-6.5,-7.5,12.5,'DEN 6-10','DEN 11-15',.55),
   ('DET','MEM', 7.5, 6.0,12.0,'DET 6-10','DET 1-5',.60),
   ('BOS','CHA',12.5,13.5,12.5,'BOS 16-20','BOS 11-15',.55),
   ('DAL','ORL', 1.5, 0.5,12.5,'DAL 6-10','ORL 6-10',.55),
   ('OKC','BKN',11.5,10.5,12.5,'OKC 6-10','OKC 11-15',.55),
   ('SAS','TOR',13.5,15.0,12.5,'SAS 26+','SAS 11-15',.50),
   ('NOP','LAL',-9.5,-9.5,11.5,'LAL 6-10','LAL 11-15',.55),
   ('MIL','NYK',-8.5,-8.5,12.5,'NYK 6-10','NYK 11-15',.60),
   ('ATL','IND', 6.0, 5.0,12.0,'ATL 6-10','ATL 1-5',.55),
   ('PHX','SAC',10.5, 9.5,12.5,'PHX 6-10','PHX 11-15',.55),
   ('LAC','MIN',-5.5,-6.5,12.5,'MIN 6-10','MIN 11-15',.55)]
bl=['1-5','6-10','11-15','16-20','21-25','26+']
lab=[[f"{h} {b}" for b in bl]+[f"{a} {b}" for b in bl] for h,a,*_ in G]
def sim(which):
    O=np.zeros((len(G),N),np.int16)
    for g,(h,a,mk,lg,sd,*_) in enumerate(G):
        c,s=(mk,12.5) if which=='market' else (lg,sd)
        m=np.round(rng.normal(c,s,N))
        while (m==0).any(): z=m==0; m[z]=np.round(rng.normal(c,s,z.sum()))
        aa=np.abs(m); push=(aa<=3)&(rng.random(N)<0.5); m[push]=np.sign(m[push])*(aa[push]+rng.integers(3,6,push.sum()))
        O[g]=(m<0)*6+np.digitize(np.abs(m),[5.5,10.5,15.5,20.5,25.5])
    return O
OM=sim('market'); OL=sim('logic')
def code(l):
    for g in range(len(G)):
        if l in lab[g]: return g,lab[g].index(l)
print("Band odds (logic model):")
for g,(h,a,mk,lg,sd,p1,p2,cf) in enumerate(G):
    pr=np.bincount(OL[g],minlength=12)/N; top=np.argsort(pr)[::-1][:4]
    print(f"  {a}@{h}: "+"  ".join(f"{lab[g][o]} {pr[o]:.0%}" for o in top),f"| PICKS: {p1} ({cf:.0%}) + {p2} ({1-cf:.0%})")
# caps per leg according to confidence (each game ~8 legs)
caps={}
for g,(h,a,mk,lg,sd,p1,p2,cf) in enumerate(G):
    tot=9
    caps[code(p1)]=round(tot*cf); caps[code(p2)]=tot-round(tot*cf)
allowed={g:[code(G[g][5])[1],code(G[g][6])[1]] for g in range(len(G))}
trip=list(combinations(range(len(G)),3))
def build(O):
    mask=np.ones(N,bool); out=[]; lc={}
    need={code('DET 1-5'):3, code('ATL 1-5'):3}
    for step in range(30):
        unmet=[l for l,v in need.items() if lc.get(l,0)<v]
        must = sum(need[l]-lc.get(l,0) for l in unmet) >= 30-step
        best=(-1,None)
        for (i,j,k) in trip:
            for a in allowed[i]:
                if lc.get((i,a),0)>=caps[(i,a)]: continue
                for b in allowed[j]:
                    if lc.get((j,b),0)>=caps[(j,b)]: continue
                    for c in allowed[k]:
                        if lc.get((k,c),0)>=caps[(k,c)]: continue
                        if (i,a,j,b,k,c) in [s for s,_ in out]: continue
                        if must and not any(x in unmet for x in [(i,a),(j,b),(k,c)]): continue
                        hit=mask&(O[i]==a)&(O[j]==b)&(O[k]==c); v=hit.sum()
                        if v>best[0]: best=(v,(i,a,j,b,k,c))
        s=best[1]; i,a,j,b,k,c=s
        h=(O[i]==a)&(O[j]==b)&(O[k]==c); out.append((s,h.mean())); mask&=~h
        for x in [(i,a),(j,b),(k,c)]: lc[x]=lc.get(x,0)+1
    return out,lc
new,lc=build(OL)
def cover(O,slips):
    cov=np.zeros(N,bool)
    for sl in slips:
        h=np.ones(N,bool)
        for (g,o) in sl: h&=O[g]==o
        cov|=h
    return cov.mean()
newsl=[[(s[0],s[1]),(s[2],s[3]),(s[4],s[5])] for s,_ in new]
cur="""DEN 6-10,DET 6-10,LAL 6-10;NYK 6-10,ATL 6-10,MIN 6-10;DET 6-10,NYK 6-10,PHX 6-10;DEN 6-10,BOS 6-10,MIN 6-10;OKC 6-10,ATL 6-10,PHX 6-10;DEN 6-10,DAL 6-10,ATL 6-10;SAS 26+,LAL 6-10,NYK 6-10;LAL 6-10,PHX 6-10,MIN 6-10;DET 6-10,DAL 6-10,OKC 6-10;BOS 6-10,OKC 6-10,SAS 26+;BOS 6-10,DAL 6-10,SAS 6-10;OKC 11-15,SAS 26+,LAL 11-15;BOS 11-15,OKC 11-15,SAS 6-10;BOS 11-15,OKC 11-15,SAS 11-15;BOS 16-20,SAS 6-10,LAL 11-15;SAS 11-15,LAL 11-15,PHX 11-15;BOS 11-15,SAS 16-20,PHX 11-15;BOS 26+,ORL 6-10,PHX 11-15;ORL 6-10,OKC 16-20,NYK 11-15;DEN 11-15,DET 11-15,BOS 26+;ORL 6-10,OKC 26+,NYK 11-15;DAL 1-5,OKC 16-20,NYK 11-15;PHI 6-10,DET 11-15,ATL 11-15;ATL 11-15,PHX 16-20,LAC 6-10;DET 11-15,IND 6-10,MIN 11-15;DEN 11-15,ATL 1-5,LAC 6-10;DEN 11-15,IND 6-10,PHX 16-20;PHI 6-10,PHX 16-20,MIN 11-15;DEN 1-5,ATL 1-5,LAC 6-10;MEM 6-10,LAL 16-20,MIN 11-15"""
cursl=[[code(l) for l in s.split(',')] for s in cur.split(';')]
print("\nNEW 30 (competitiveness factor):")
for n,(s,p) in enumerate(new,1):
    i,a,j,b,k,c=s; print(f"{n:2} {lab[i][a]} | {lab[j][b]} | {lab[k][c]}  1 in {1/p:.0f}" )
print("\nleg counts:",{lab[g][o]:v for (g,o),v in sorted(lc.items())})
print(f"\nP(at least 1 hit)        logic model   market model")
print(f"  NEW 30 (comp. factor)    {cover(OL,newsl):.1%}        {cover(OM,newsl):.1%}")
print(f"  CURRENT 30 (placed?)     {cover(OL,cursl):.1%}        {cover(OM,cursl):.1%}")
