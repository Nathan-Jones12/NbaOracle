exec(open('../data/steals.py').read().split("for drop in")[0])
M=mixture(.2,2_000_000); c=M[0]*144+M[1]*12+M[2]; P=np.bincount(c,minlength=1728)/M.shape[1]
lab=kit.labels(SL); order=np.argsort(-P)
cat=lambda x:('WAS' if x//144>=6 else 'UTA' if x%12>=6 else 'CHI' if (x//12%12)<6 else 'FAV')
def build(q):
    S=[];cnt={k:0 for k in q}
    for x in order:
        k=cat(x)
        if cnt[k]<q[k]: S.append(int(x)); cnt[k]+=1
        if len(S)==sum(q.values()): break
    return S
f=lambda x:f"{lab[0][x//144]} · {lab[1][x//12%12]} · {lab[2][x%12]}"
pure=[int(x) for x in order[:39]]
WAS=M[0]>=6; UTA=M[2]>=6; CHI=M[1]<6; FAV=~WAS&~UTA&~CHI
def report(nm,S):
    hit=np.isin(c,S); print(f"{nm:28} hit {hit.mean():.1%} | if WAS wins {hit[WAS].mean():.1%} | if UTA wins {hit[UTA].mean():.1%} | if CHI wins {hit[CHI].mean():.1%} | if all favs win {hit[FAV].mean():.1%}")
report("pure most-likely 39",pure)
for q in ({'FAV':22,'CHI':7,'WAS':5,'UTA':5},{'FAV':20,'CHI':7,'WAS':6,'UTA':6},{'FAV':17,'CHI':8,'WAS':7,'UTA':7}):
    report(str(q),build(q))
S=build({'FAV':20,'CHI':7,'WAS':6,'UTA':6})
print(f"\nscenario chances: WAS wins {WAS.mean():.0%}, UTA {UTA.mean():.0%}, CHI {CHI.mean():.0%}, all favs {FAV.mean():.0%}")
for k in ('FAV','CHI','WAS','UTA'):
    print(f"--{k}"); [print(f"{f(x)}|{1/P[x]:.0f}") for x in S if cat(x)==k]
pickle.dump([(0,x//144,1,x//12%12,2,x%12) for x in S],open('upset39.pkl','wb'))
