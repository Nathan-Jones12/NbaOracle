import numpy as np, itertools
rng=np.random.default_rng(11); n=1_000_000
def game(center,fav_home,q):
    m=rng.normal(center,13.5,n); m=np.where(m==0,.1,m)
    cl=(np.abs(m)<=3)&(rng.random(n)<.3); m[cl]=np.sign(m[cl])*rng.uniform(3.5,5.5,cl.sum())
    fs=1 if fav_home else -1; h=(m*fs>=16)&(rng.random(n)<q); m[h]=fs*rng.uniform(9,15.99,h.sum()); return m
POR=game(10.5-5,True,.26); MIA=game(10.5,True,.26); CHI=game(-4.0,False,0)
dec=lambda a:1+(100/abs(a) if a<0 else a/100)
L={'UTA +10.5':(POR<10.5,dec(-110)),'UTA +4.5':(POR<4.5,dec(180)),'UTA ML':(POR<0,dec(325)),'UTA -1.5':(POR<-1.5,dec(340)),
   'WAS +10.5':(MIA<10.5,dec(-112)),'MIA -10.5':(MIA>10.5,dec(-112)),'WAS ML':(MIA<0,dec(360)),
   'CLE ML':(CHI<0,dec(-167)),'CLE -3.5':(CHI<-3.5,dec(-115)),'CHI +3.5':(CHI>-3.5,dec(-107)),'CHI ML':(CHI>0,dec(140))}
def ev(legs):
    w=np.ones(n,bool); d=1.0
    for l in legs: w&=L[l][0]; d*=L[l][1]
    return w,d
ladder=[['UTA +10.5','WAS +10.5'],['UTA +10.5','MIA -10.5'],['UTA +4.5','WAS +10.5','CLE ML'],['UTA +4.5','MIA -10.5','CLE ML'],
        ['UTA ML','WAS +10.5'],['UTA ML','MIA -10.5'],['UTA ML','WAS +10.5','CLE ML'],['UTA ML','MIA -10.5','CLE -3.5'],['UTA ML','WAS ML','CLE ML']]
lotto5=[['UTA ML','WAS ML','CLE -3.5'],['UTA -1.5','WAS ML','CLE -3.5'],['UTA -1.5','WAS ML','CLE ML'],['UTA +4.5','WAS ML','CLE -3.5'],['UTA ML','WAS ML','CHI +3.5']]
used={tuple(sorted(x)) for x in ladder+lotto5}
# candidate replacements: payout >= 15x, not already used, spreads/ML only
cands=[]
games={'P':['UTA +10.5','UTA +4.5','UTA ML','UTA -1.5'],'M':['WAS +10.5','MIA -10.5','WAS ML',None],'C':['CLE ML','CLE -3.5','CHI +3.5','CHI ML',None]}
for a,b,c in itertools.product(*games.values()):
    legs=[x for x in (a,b,c) if x]
    if tuple(sorted(legs)) in used: continue
    w,d=ev(legs)
    if d>=15: cands.append((w.mean()*d-1,w.mean(),d,legs))
cands.sort(key=lambda x:-x[0])
for c in cands[:12]: print(f"{c[0]:+.2f} {c[1]:.1%} {c[2]:.1f}x {' + '.join(c[3])}")
import pickle; pickle.dump((ladder,lotto5,cands),open('/tmp/lad.pkl','wb'))
def show(nm,sets):
    ret=np.zeros(n); print('==',nm)
    for s in sets:
        w,d=ev(s); ret+=w*d; print(f"  {w.mean():5.1%} ${d:6.2f} {w.mean()*d-1:+.2f}  {' + '.join(s)}")
    k=len(sets); print(f"  any {np.mean(ret>0):.0%} ahead {np.mean(ret>k):.0%} avg ${ret.mean():.2f} per ${k}")
    return ret
r1=show('ladder',ladder)
new4=[['UTA ML','WAS ML'],['UTA ML','WAS +10.5','CLE -3.5'],['UTA ML','WAS +10.5','CHI ML'],['UTA -1.5','MIA -10.5','CLE -3.5']]
r2=show('lottery 9',lotto5+new4)
tot=r1+r2; print(f"ALL 18: any {np.mean(tot>0):.0%} ahead of $18 {np.mean(tot>18):.0%} avg ${tot.mean():.2f}  $50+ {np.mean(tot>=50):.0%}  UTA covers +10.5 but no win {np.mean(POR<10.5):.0%}")
print("lose everything if POR wins by 11+:", f"{np.mean(POR>=10.5):.0%}")
print("\n=== simultaneous hits")
allsets=ladder+lotto5+new4
H=np.zeros(n,int); R=np.zeros(n)
for s in allsets:
    w,d=ev(s); H+=w; R+=w*d
for k in range(0,19):
    p=np.mean(H==k)
    if p>0: print(f"{k:2} hit: {p:6.2%}   avg payout ${R[H==k].mean():7.2f}")
print("max",H.max(), "payout at max", R[H==H.max()].mean())
# scenarios
sc={'UTA wins, WAS covers (MIA by <=10), CLE wins by 4+':(POR<0)&(MIA<10.5)&(MIA>0)&(CHI<-3.5),
    'UTA wins, WAS wins, CLE wins by 4+':(POR<0)&(MIA<0)&(CHI<-3.5),
    'UTA wins, WAS wins, CHI wins':(POR<0)&(MIA<0)&(CHI>0),
    'UTA wins, MIA by 11+, CLE by 4+':(POR<0)&(MIA>10.5)&(CHI<-3.5),
    'UTA loses by 1-4, WAS covers, CLE wins':(POR>0)&(POR<4.5)&(MIA<10.5)&(MIA>0)&(CHI<0),
    'UTA loses by 5-10, WAS covers':(POR>4.5)&(POR<10.5)&(MIA<10.5)&(MIA>0),
    'POR wins by 11+':(POR>10.5)}
for k,v in sc.items(): print(f"{k:45} chance {v.mean():5.1%}  tickets hit {H[v].mean():4.1f}  payout ${R[v].mean():6.2f}")
print("\n=== compare")
def plan(nm,bets):
    R=np.zeros(n); cost=0
    for amt,s in bets:
        w,d=ev(s); R+=amt*w*d; cost+=amt
    print(f"{nm:28} cost ${cost} | lose all {np.mean(R==0):.0%} | ahead {np.mean(R>cost):.0%} | avg back ${R.mean():.2f} ({R.mean()/cost-1:+.0%}) | median ${np.median(R):.2f} | $50+ {np.mean(R>=50):.0%}")
    for lab,v in [('POR by 11+',POR>=10.5),('UTA loses by 5-10',(POR>4.5)&(POR<10.5)),('UTA loses by 1-4',(POR>0)&(POR<4.5)),('UTA wins',POR<0)]:
        print(f"     {lab:18} ({v.mean():.0%}): avg back ${R[v].mean():6.2f}")
plan("current 18 tickets",[(1,s) for s in allsets])
B=[(5,['UTA +10.5']),(4,['UTA +4.5']),(3,['UTA ML']),(2,['UTA +10.5','WAS +10.5']),(2,['UTA ML','WAS +10.5']),(1,['UTA ML','WAS +10.5','CLE ML']),(1,['UTA ML','WAS ML','CLE ML'])]
plan("balanced",B)
print("P(UTA covers 10.5)",np.mean(POR<10.5),"P(UTA wins)",np.mean(POR<0),"book implied win",1/dec(325))
for l in ['WAS ML','WAS +10.5','MIA -10.5','CLE ML','CLE -3.5','CHI ML','CHI +3.5']:
    w,d=L[l]; print(l, f"{w.mean()*d-1:+.2f}")
print("\n=== hedges")
L['POR -10.5']=(POR>10.5,dec(-112)); L['POR -4.5']=(POR>4.5,dec(-250))
w,d=L['POR -10.5']; print("POR -10.5 value",w.mean()*d-1, w.mean())
plan("balanced $18",B)
plan("+ $6 POR -10.5 hedge",B+[(6,['POR -10.5'])])
plan("+ $3 CLE -3.5 + $3 WAS +10.5",B+[(3,['CLE -3.5']),(3,['WAS +10.5'])])
plan("+ $6 UTA +10.5 more",B+[(6,['UTA +10.5'])])
