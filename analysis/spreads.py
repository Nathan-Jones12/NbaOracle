exec(open('../data/common.py').read())
from scipy.stats import norm
# 1) Track record vs REAL lines this season (129 games), from the underdog's side
meet={};rev={}
for k in sorted(GM):
    p=meet.get(frozenset(k[1:])); rev[k]=0 if p is None else (1 if p==k[2] else -1); meet[frozenset(k[1:])]=k[1] if GM[k][0]>GM[k][1] else k[2]
rows=[]
for k in sorted(LN):
    l=LN[k][0]; m=GM[k][0]-GM[k][1]
    if l==0: continue
    dog_home = l<0; dog_cover = (m-l)*( -1 if l>0 else 1)>0   # dog beats the line
    push=(m-l)==0
    dog_rev = (rev[k]==1 and l<0) or (rev[k]==-1 and l>0)
    rows.append(dict(big=abs(l)>=8,rev=dog_rev,cover=dog_cover,push=push))
def rec(sel,nm):
    s=[r for r in sel if not r['push']]; w=sum(r['cover'] for r in s); n=len(s)
    roi=(w*0.909-(n-w))/n if n else 0
    print(f"  {nm:34} {w}-{n-w}  ({w/n:.0%})  profit per $1 bet at -110: {roi:+.2f}")
print("UNDERDOG vs the spread, real lines 2026-27:")
rec(rows,"all underdogs"); rec([r for r in rows if r['big']],"big underdogs (+8 or more)")
rec([r for r in rows if r['rev']],"revenge underdogs"); rec([r for r in rows if r['rev'] and r['big']],"big AND revenge underdogs")
# 2) Tonight, model view (revenge 4 for dog / 1.5 for fav, blowout fix .25, sd 13) vs Island Luck prices
def p_cover(center,line_fav,fav_is_home,q=.25,n=400_000,seed=1):
    rng=np.random.default_rng(seed); m=rng.normal(center,13,n)
    if abs(line_fav)>=8:
        fs=1 if fav_is_home else -1; h=(m*fs>=16)&(rng.random(n)<q); m[h]=fs*rng.uniform(9,15.99,h.sum())
    return m
dec=lambda a:1+(100/abs(a) if a<0 else a/100)
bets=[("UTA +10.5 (-110)",10.5-4.0,10.5,True,lambda m:m<10.5,-110),
      ("WAS +10.5 (-112)",10.5,10.5,True,lambda m:m<10.5,-112),
      ("CHI +3.5 (-107)",-3.5-1.5,3.5,False,lambda m:m>-3.5,-107),
      ("CHI moneyline (+140)",-3.5-1.5,3.5,False,lambda m:m>0,140),
      ("UTA moneyline (+325)",10.5-4.0,10.5,True,lambda m:m<0,325),
      ("WAS moneyline (+360)",10.5,10.5,True,lambda m:m<0,360)]
print("\nTONIGHT, model chance vs what the price needs:")
P={}
for nm,c,l,fh,win,odds in bets:
    m=p_cover(c,l,fh); p=np.mean(win(m)); be=1/dec(odds); P[nm]=(p,dec(odds))
    print(f"  {nm:22} model {p:.0%} | price needs {be:.0%} | expected return per $1: {p*dec(odds)-1:+.2f}")
u,w=P["UTA +10.5 (-110)"],P["WAS +10.5 (-112)"]
print(f"\n2-leg parlay UTA +10.5 & WAS +10.5: wins {u[0]*w[0]:.0%}, pays {u[1]*w[1]:.2f}x, expected return {u[0]*w[0]*u[1]*w[1]-1:+.2f} per $1")
