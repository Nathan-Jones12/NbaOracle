exec(open('../data/common.py').read())
M = np.array([h-a for h,a in GM.values()])
print("P2 band shares, 322 games:", dict(zip(kit.BANDS, np.round(np.bincount([band(x) for x in M],minlength=6)/len(M),3))))
K = sorted(LN); line=np.array([LN[k][0] for k in K]); m=np.array([GM[k][0]-GM[k][1] for k in K])
tot=np.array([LN[k][1] if LN[k][1] else np.nan for k in K]); pts=np.array([sum(GM[k]) for k in K])
ok=~np.isnan(tot); print(f"P10 overs: {np.mean(pts[ok]>tot[ok]):.0%} of {ok.sum()} games went over; avg total miss sd {np.std(pts[ok]-tot[ok]):.1f}")
fm=m*np.sign(line); al=np.abs(line)
for lo,hi in [(0,4),(4,8),(8,12),(12,30)]:
    s=(al>=lo)&(al<hi)&(al>0)
    if s.sum(): print(f"P11-13 favorite by {lo}-{hi}: n={s.sum()}, won {np.mean(fm[s]>0):.0%}, by band: "+", ".join(f"{b} {np.mean((fm[s]>0)&(np.array([band(x) for x in fm[s]])==i)):.0%}" for i,b in enumerate(kit.BANDS)))
# model's prediction per bucket for comparison
rng=np.random.default_rng(0)
for lo,hi in [(0,4),(4,8),(8,12),(12,30)]:
    s=(al>=lo)&(al<hi)&(al>0)
    sims=np.concatenate([kit.simulate([('H','A',c,0)],20000,int(c*10)+i,q=.2)[0] for i,c in enumerate(al[s])])
    print(f"   model for {lo}-{hi}: won {np.mean(sims<6):.0%}, "+", ".join(f"{b} {np.mean(sims==i):.0%}" for i,b in enumerate(kit.BANDS)))
print("P11-13 safe slip tonight: MIA+POR both win =", f"{.806*.785:.0%}", "| MIA+POR+CLE all win =", f"{.806*.785*.593:.0%}")
