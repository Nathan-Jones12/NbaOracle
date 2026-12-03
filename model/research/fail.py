exec(open('ga_setup.py').read())
O=sim(400_000,99); W=(O>=6).astype(np.int8)  # winner side
win=np.zeros(len(REV)); full=np.zeros(len(REV)); anyw=np.zeros(O.shape[1],bool); anyh=np.zeros(O.shape[1],bool)
for n,(i,a,j,b,k,c) in enumerate(REV):
    ww=(W[i]==a//6)&(W[j]==b//6)&(W[k]==c//6); hh=ww&(O[i]==a)&(O[j]==b)&(O[k]==c)
    win[n]=ww.mean(); full[n]=hh.mean(); anyw|=ww; anyh|=hh
print("PER SLIP (average of the 30):")
print(f"  Failure point 1 - all 3 winners right:            {win.mean():.1%}")
print(f"  Failure point 2 - all 3 margins right, given winners right: {(full/win).mean():.1%}")
print(f"  => slip hits:                                     {full.mean():.2%}  (1 in {1/full.mean():.0f})")
print("\nWHOLE SET:")
print(f"  At least one slip with all 3 WINNERS right:       {anyw.mean():.1%}")
print(f"  At least one slip fully right (winners+margins):  {anyh.mean():.1%}")
# how many distinct winner-combos the set covers
combos=set((i,a//6,j,b//6,k,c//6) for (i,a,j,b,k,c) in REV)
print(f"  Distinct 'winner combos' used: {len(combos)} of 30 slips")
# which failure kills nights: when no slip hits, why?
miss=~anyh
print(f"  On nights with 0 hits: {np.mean(~anyw[miss]):.0%} had NO slip with all winners right; {np.mean(anyw[miss]):.0%} had winners right somewhere but margins missed")
