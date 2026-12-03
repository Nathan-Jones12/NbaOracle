import numpy as np, itertools
rng=np.random.default_rng(0); n=1_000_000
def game(center,fav_home,q=.25):
    m=rng.normal(center,13,n); fs=1 if fav_home else -1; h=(m*fs>=16)&(rng.random(n)<q); m[h]=fs*rng.uniform(9,15.99,h.sum()); return m
MIA=game(10.5,True); CHI=game(-3.5-1.5,False,0); POR=game(10.5-4.0,True)   # home margins
dec=lambda a:1+(100/abs(a) if a<0 else a/100)
L={'UTA +10.5':(POR<10.5,dec(-110)),'UTA ML':(POR<0,dec(325)),'WAS +10.5':(MIA<10.5,dec(-112)),'MIA -10.5':(MIA>10.5,dec(-112)),
   'CHI +3.5':(CHI>-3.5,dec(-107)),'CLE -3.5':(CHI<-3.5,dec(-115)),'POR -10.5':(POR>10.5,dec(-112))}
for k,(w,d) in L.items(): print(f"  leg {k:10} wins {w.mean():.0%}  pays {d:.2f}x  value per $1 {w.mean()*d-1:+.2f}")
def plan(nm,parlays):
    cost=len(parlays); ret=np.zeros(n)
    for legs in parlays:
        w=np.ones(n,bool); d=1.0
        for l in legs: w&=L[l][0]; d*=L[l][1]
        ret+=w*d
    print(f"{nm:44} cost ${cost} | any win {np.mean(ret>0):.0%} | profit when it hits ${np.mean(ret[ret>0])-cost:+.2f} | ends up ahead {np.mean(ret>cost):.0%} | avg per $1 {ret.mean()/cost-1:+.2f}")
print()
plan("A) UTA +10.5 single",[['UTA +10.5']])
plan("B) UTA ML single",[['UTA ML']])
plan("C) UTA +10.5 & WAS +10.5",[['UTA +10.5','WAS +10.5']])
plan("D) UTA ML & WAS +10.5",[['UTA ML','WAS +10.5']])
plan("E) all dogs: UTA, WAS, CHI spreads",[['UTA +10.5','WAS +10.5','CHI +3.5']])
plan("F) wheel: UTA +10.5 x both sides of MIA game",[['UTA +10.5','WAS +10.5'],['UTA +10.5','MIA -10.5']])
plan("G) wheel: UTA +10.5 x both sides of 2 games",[['UTA +10.5',a,b] for a in ('WAS +10.5','MIA -10.5') for b in ('CHI +3.5','CLE -3.5')])
plan("H) mix: A + C + UTA ML",[['UTA +10.5'],['UTA +10.5','WAS +10.5'],['UTA ML']])
