exec(open('opt2.py').read().split('mask=np.ones(N,bool); out=[]')[0])
import collections
def run(legcap,gamecap,plan):
    mask=np.ones(N,bool); out=[]; lc={}; gc={}
    for nd in plan:
        c,s=best2(mask,lc,gc,legcap,gamecap,nd); i,a,j,b,k,cc=s
        hit=(O[i]==a)&(O[j]==b)&(O[k]==cc); out.append((s,hit.mean(),nd)); mask&=~hit
        for x in [(i,a),(j,b),(k,cc)]: lc[x]=lc.get(x,0)+1
        for g in (i,j,k): gc[g]=gc.get(g,0)+1
    return out,1-mask.mean(),lc
def show_counts(lc):
    per=collections.defaultdict(list)
    for (g,o),v in sorted(lc.items()): per[lab[g][o].split()[0]].append(f"{lab[g][o].split()[1]} x{v}")
    for t in sorted(per): print(f"  {t}: "+", ".join(per[t]))
plan=[False]*22+[True]*8
out3,cov3,lc3=run(3,9,plan); print(f"CURRENT (max 3 per band): P>=1 {cov3:.2%}"); show_counts(lc3)
out2,cov2,lc2=run(2,9,plan); print(f"\nLADDER (max 2 per band): P>=1 {cov2:.2%}"); show_counts(lc2)
print()
for n,(s,p,nd) in enumerate(out2,1):
    i,a,j,b,k,cc=s; print(n,'DOG' if nd else '   ',lab[i][a],'|',lab[j][b],'|',lab[k][cc],f"{p:.3%}")
