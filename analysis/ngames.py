exec(open('../data/common.py').read())
import pickle
res=pickle.load(open('bt.pkl','rb'))
print("REAL BACKTEST (26 nights, Nov 6 - Dec 2, pre-game info only):")
for lo,hi,nm in ((3,5,'3-5 games'),(6,8,'6-8 games'),(9,12,'9-12 games')):
    R=[r for r in res if lo<=r['n']<=hi]
    print(f"  {nm:10}: {len(R):2} nights | model expected {sum(r['p'] for r in R):.1f} hit nights ({np.mean([r['p'] for r in R]):.0%} each) | actual {sum(1 for r in R if r['win'])}")
# SIMULATION: random slates built from this season's real lines, 39 slips, coverage optimizer
lines=np.array([LN[k][0] for k in LN]); rng=np.random.default_rng(3); kit.SD=13.0
print("\nSIMULATION (random slates drawn from this season's real lines, 39 slips each):")
for n in (3,4,5,6,7,8,10,12):
    ps=[]
    for t in range(12 if n<=6 else 8):
        sl=[(f"H{i}",f"A{i}",float(rng.choice(lines)),0) for i in range(n)]
        tr=kit.simulate(sl,60_000,t,0,.3,.25); S=kit.Builder(sl,tr).build(39,{})
        ps.append(kit.grade(kit.simulate(sl,60_000,100+t,0,.3,.25),S))
    print(f"  {n:2} games: chance of a hit {np.mean(ps):.1%}  (range {min(ps):.0%}-{max(ps):.0%})", flush=True)
