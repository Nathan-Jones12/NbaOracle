import numpy as np
rng=np.random.default_rng(7); N=300_000; SD=12.5
# home-team expected margin from market spreads (Dec 2)
G=[('PHI','DEN',-6.5),('DET','MEM',7.5),('BOS','CHA',12.5),('DAL','ORL',1.5),
   ('OKC','BKN',11.5),('SAS','TOR',13.5),('NOP','LAL',-9.5),('MIL','NYK',-8.5),
   ('ATL','IND',6.0),('PHX','SAC',10.5),('LAC','MIN',-5.5)]
bands=[(1,5),(6,10),(11,15),(16,20),(21,25),(26,999)]
bl=['1-5','6-10','11-15','16-20','21-25','26+']
O=np.zeros((len(G),N),np.int16); lab=[]
for g,(h,a,s) in enumerate(G):
    m=np.round(rng.normal(s,SD,N)); 
    while (m==0).any(): z=m==0; m[z]=np.round(rng.normal(s,SD,z.sum()))
    side=(m<0).astype(int); am=np.abs(m)
    b=np.digitize(am,[5.5,10.5,15.5,20.5,25.5])
    O[g]=side*6+b
    lab.append([f"{h} {x}" for x in bl]+[f"{a} {x}" for x in bl])
# single-leg probs
P=[np.bincount(O[g],minlength=12)/N for g in range(len(G))]
from itertools import combinations
trip=list(combinations(range(len(G)),3))
def best_slip(mask, legcount, cap):
    best=(0,None)
    for (i,j,k) in trip:
        idx=(O[i][mask].astype(np.int32)*144+O[j][mask]*12+O[k][mask])
        c=np.bincount(idx,minlength=1728)
        for t in np.argsort(c)[::-1][:40]:
            a,b,cc=t//144,(t//12)%12,t%12
            if legcount.get((i,a),0)>=cap or legcount.get((j,b),0)>=cap or legcount.get((k,cc),0)>=cap: continue
            if c[t]>best[0]: best=(c[t],(i,a,j,b,k,cc))
            break
    return best
def build(n,cap):
    mask=np.ones(N,bool); slips=[]; lc={}; gc={}
    for _ in range(n):
        c,s=best_slip(mask,lc,cap)
        i,a,j,b,k,cc=s
        hit=(O[i]==a)&(O[j]==b)&(O[k]==cc)
        slips.append((s,hit.mean())); mask&=~hit
        for key in [(i,a),(j,b),(k,cc)]: lc[key]=lc.get(key,0)+1
        for g in (i,j,k): gc[G[g][0]]=gc.get(G[g][0],0)+1
    return slips,1-mask.mean(),gc
slips,cov,gc=build(30,4)
for n,(s,p) in enumerate(slips,1):
    i,a,j,b,k,cc=s
    print(n, lab[i][a],'|',lab[j][b],'|',lab[k][cc], f"{p:.3%}")
print("P(>=1 hit)",cov); print("games used",gc)
# compare: 30 slips that just maximize individual prob (old style)
import heapq

print("\n===== CONSTRAINED =====")
dogside={g:(1 if G[g][2]>0 else 0) for g in range(len(G)) if abs(G[g][2])>=4}  # side index of underdog: 0=home,1=away
def is_dog(g,o): return g in dogside and o//6==dogside[g] and o%6<=1  # dog wins by 1-10
def best2(mask,lc,gc,legcap,gamecap,need_dog):
    best=(0,None)
    for (i,j,k) in trip:
        if any(gc.get(g,0)>=gamecap for g in (i,j,k)): continue
        idx=(O[i][mask].astype(np.int32)*144+O[j][mask]*12+O[k][mask])
        c=np.bincount(idx,minlength=1728)
        for t in np.argsort(c)[::-1][:300]:
            a,b,cc=t//144,(t//12)%12,t%12
            if any(lc.get(x,0)>=legcap for x in [(i,a),(j,b),(k,cc)]): continue
            nd=is_dog(i,a)+is_dog(j,b)+is_dog(k,cc)
            if need_dog and nd!=1: continue
            if not need_dog and nd>0: continue
            if c[t]>best[0]: best=(c[t],(i,a,j,b,k,cc))
            break
    return best
mask=np.ones(N,bool); out=[]; lc={}; gc={}
plan=[False]*22+[True]*8
for nd in plan:
    c,s=best2(mask,lc,gc,3,9,nd); i,a,j,b,k,cc=s
    hit=(O[i]==a)&(O[j]==b)&(O[k]==cc); out.append((s,hit.mean(),nd)); mask&=~hit
    for x in [(i,a),(j,b),(k,cc)]: lc[x]=lc.get(x,0)+1
    for g in (i,j,k): gc[g]=gc.get(g,0)+1
for n,(s,p,nd) in enumerate(out,1):
    i,a,j,b,k,cc=s; print(n,'DOG' if nd else '   ',lab[i][a],'|',lab[j][b],'|',lab[k][cc],f"{p:.3%}")
print("P(>=1 hit)",1-mask.mean())
print({G[g][0]+'/'+G[g][1]:v for g,v in gc.items()})
# 2+ hits
hits=np.zeros(N,int)
for (s,p,nd) in out:
    i,a,j,b,k,cc=s; hits+=(O[i]==a)&(O[j]==b)&(O[k]==cc)
print("P(>=2)",(hits>=2).mean())
for g in range(len(G)): print(G[g][0],G[g][1],' '.join(f"{lab[g][o]}:{P[g][o]:.0%}" for o in np.argsort(P[g])[::-1][:6]))

print("\n===== SWAP 2 dog legs to 6-10 =====")
def code(lbl):
    for g in range(len(G)):
        if lbl in lab[g]: return g,lab[g].index(lbl)
final=[[lab[s[0]][s[1]],lab[s[2]][s[3]],lab[s[4]][s[5]]] for s,p,nd in out]
final[26][2]='LAC 6-10'; final[29][0]='MEM 6-10'
hits=np.zeros(N,int)
for n,sl in enumerate(final,1):
    h=np.ones(N,bool)
    for l in sl: g,o=code(l); h&=O[g]==o
    hits+=h
    if n in (27,30): print(n,sl,f"{h.mean():.3%}")
print("P(>=1)",(hits>0).mean(),"P(>=2)",(hits>1).mean())
