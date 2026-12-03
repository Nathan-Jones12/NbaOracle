exec(open('../data/parlay.py').read().split("def plan")[0].replace("for k,(w,d) in L.items()","for k,(w,d) in []"))
games={'MIA':['WAS +10.5','MIA -10.5','WAS ML'],'CHI':['CHI +3.5','CLE -3.5','CHI ML','CLE ML'],'POR':['UTA +10.5','UTA ML','POR -10.5']}
L['WAS ML']=(MIA<0,dec(360)); L['CHI ML']=(CHI>0,dec(140)); L['CLE ML']=(CHI<0,dec(-167))
out=[]
for a,b,c in itertools.product(*games.values()):
    w=L[a][0]&L[b][0]&L[c][0]; d=L[a][1]*L[b][1]*L[c][1]; out.append((w.mean()*d-1,w.mean(),d,f"{c} + {a} + {b}"))
out.sort(reverse=True)
print("all 36 three-leg parlays (one leg per game), best value first:")
for v,p,d,nm in out[:8]: print(f"  {nm:38} wins {p:5.1%}  pays {d:5.1f}x  value per $1 {v:+.2f}")
print("  ...worst:"); [print(f"  {nm:38} wins {p:5.1%}  pays {d:5.1f}x  value per $1 {v:+.2f}") for v,p,d,nm in out[-3:]]
print(f"\n{sum(v>0 for v,*_ in out)} of 36 have positive value; every positive one has a UTA leg: {all('UTA' in nm for v,p,d,nm in out if v>0)}")
