exec(open('kbands.py').read().split("tests={")[0])
gapf=lambda g:1 if gap[g]>=.05 else (3 if gap[g]<=.015 else 2)
base_al,base_cp=setup(gapf)
# dog bands per game (dog = side with lower win prob)
dogb={}
for g in range(len(G)):
    pr=probs[g]; homewin=pr[:6].sum(); side=1 if homewin>0.5 else 0
    dogb[g]=[side*6+0, side*6+1]   # dog 1-5, dog 6-10
    print(f"{G[g][1]}@{G[g][0]}: underdog wins {min(homewin,1-homewin):.0%}  | {lab[g][dogb[g][0]]} {pr[dogb[g][0]]:.1%}  {lab[g][dogb[g][1]]} {pr[dogb[g][1]]:.1%}")
def build_forced(allowed,caps,O,n_up,upset_games):
    mask=np.ones(N,bool); out=[]; lc={}
    for step in range(30):
        need_dog = step>=30-n_up
        best=(-1,None)
        for (i,j,k) in trip:
            for a in allowed[i]:
                if lc.get((i,a),0)>=caps[(i,a)]: continue
                for b in allowed[j]:
                    if lc.get((j,b),0)>=caps[(j,b)]: continue
                    for c in allowed[k]:
                        if lc.get((k,c),0)>=caps[(k,c)] or (i,a,j,b,k,c) in out: continue
                        nd=sum(1 for (g,o) in [(i,a),(j,b),(k,c)] if o in dogb[g])
                        if need_dog and nd!=1: continue
                        if (not need_dog) and nd>0 and n_up>=0: continue
                        v=(mask&(O[i]==a)&(O[j]==b)&(O[k]==c)).sum()
                        if v>best[0]: best=(v,(i,a,j,b,k,c))
        if best[1] is None: break
        i,a,j,b,k,c=best[1]; out.append(best[1]); mask&=~((O[i]==a)&(O[j]==b)&(O[k]==c))
        for x in [(i,a),(j,b),(k,c)]: lc[x]=lc.get(x,0)+1
    return out
def with_dogs(games, bands=(0,1), cap=2):
    al={g:list(base_al[g]) for g in base_al}; cp=dict(base_cp)
    for g in games:
        for bi in bands:
            o=dogb[g][bi]
            if o not in al[g]: al[g].append(o); cp[(g,o)]=cap
    return al,cp
order=sorted(range(len(G)),key=lambda g:-min(probs[g][:6].sum(),1-probs[g][:6].sum()))
top5=order[:5]
print("\nmost likely upsets:",[G[g][1]+'@'+G[g][0] for g in top5])
res={}
res['A) no upset legs (current mixed set)']=build_forced(base_al,base_cp,OL,0,[])
al,cp=with_dogs(top5); res['B) upset legs allowed, sim decides']=build_forced(al,cp,OL,-1,top5)
for nu in (3,6,9):
    al,cp=with_dogs(top5); res[f'C) force {nu} upset slips (top-5 upset games)']=build_forced(al,cp,OL,nu,top5)
al,cp=with_dogs(range(len(G))); res['D) force 6 upset slips (any game)']=build_forced(al,cp,OL,6,list(range(len(G))))
print()
for k,out in res.items():
    nd=sum(1 for s in out for (g,o) in [(s[0],s[1]),(s[2],s[3]),(s[4],s[5])] if o in dogb[g])
    print(f"{k:48} logic {cov(OL,out):.1%}  market {cov(OM,out):.1%}  ({nd} upset legs)")
import pickle; pickle.dump(res,open('upres.pkl','wb'))
