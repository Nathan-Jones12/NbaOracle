exec(open('../data/sets2.py').read().split("T={'Q0'")[0])
for l in (10.0,9.5):
    mod=kit.simulate([('H','A',l,0)],300_000,3,q=.2)[0]; emp=empsim([('H','A',l,0)],300_000,3,shift=0)[0]
    print(f"fav -{l}: "+" | ".join(f"{b} model {np.mean(mod==i):.0%} real {np.mean(emp==i):.0%}" for i,b in enumerate(kit.BANDS))+f" | fav loses model {np.mean(mod>=6):.0%} real {np.mean(emp>=6):.0%}")
# P36 backtest: every past night where >=3 games have lines -> build 39 slips with the kit, see if any hit
bydate=collections.defaultdict(list)
for k in sorted(LN): bydate[k[0]].append(k)
rev={}; meet={}
for k in sorted(GM):
    p=meet.get(frozenset(k[1:])); rev[k]=0 if p is None else (1 if p==k[2] else -1); meet[frozenset(k[1:])]=k[1] if GM[k][0]>GM[k][1] else k[2]
pred=[];hit=[];names=[]
for d,ks in bydate.items():
    if len(ks)<3: continue
    sl=[(k[1],k[2],LN[k][0],rev[k]) for k in ks]
    B2=kit.Builder(sl,mix(sl,60_000,11)); S=B2.build(39,{})
    p=kit.grade(kit.simulate(sl,100_000,12,q=.2),S)
    actual=np.array([[code(GM[k][0]-GM[k][1])] for k in ks],np.int8)
    h=kit.grade(actual,S)>0; pred.append(p); hit.append(h); names.append(f"{d} ({len(ks)} games)")
for n,p,h in zip(names,pred,hit): print(f"  {n}: model said {p:.0%}, {'HIT' if h else 'miss'}")
print(f"P36 backtest: {len(pred)} nights, model expected {sum(pred):.1f} nights with a hit, actual {sum(hit)}")
