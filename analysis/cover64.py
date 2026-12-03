exec(open('../data/steals.py').read().split("for drop in")[0])
M=mixture(.2,1_500_000)
ok=[np.isin(M[g],[0,1,6,7]) for g in range(3)]
for g,nm in enumerate(['WAS-MIA','CLE-CHI','UTA-POR']): print(f"{nm}: lands in 1-10 either way {ok[g].mean():.0%}")
allin=ok[0]&ok[1]&ok[2]; print(f"all three: {allin.mean():.1%}")
c=M[0]*144+M[1]*12+M[2]; P=np.bincount(c,minlength=1728)/M.shape[1]
lab=kit.labels(SL)
combos=[(a,b,d) for a in (0,1,6,7) for b in (0,1,6,7) for d in (0,1,6,7)]
ps=sorted([P[a*144+b*12+d] for a,b,d in combos],reverse=True)
print(f"best of the 64: 1 in {1/ps[0]:.0f}, worst: 1 in {1/ps[-1]:,.0f}")
S=pickle.load(open('final39.pkl','rb')); key=lambda s:s[1]*144+s[3]*12+s[5]
print(f"your current 39: {sum(P[key(s)] for s in S):.1%}; top 64 any bands: {np.sort(P)[::-1][:64].sum():.1%}")
