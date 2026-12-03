import numpy as np, collections, datetime as dt
exec(open('profile.py').read().split("import json")[0].replace("print(","(lambda *a,**k:None)("))
# Build per-game records in date order with pre-game info (strength from games BEFORE this one)
order_games=sorted(G)
played=collections.defaultdict(list)   # team -> list of (date, margin, residual)
rows=[]
for idx,((d,h,a),(hp,ap)) in enumerate(order_games):
    m=hp-ap
    if d>='2026-11-08':
        prior=[g for g in order_games[:idx]]
        mu_,hca_,O_,D_=fit(prior); R_=O_+D_
        exp=hca_+R_[ix[h]]-R_[ix[a]]
        fav,dog=(h,a) if exp>0 else (a,h)
        upset=(m<0) if exp>0 else (m>0)
        def last(t,k=5): return [x[1] for x in played[t][-k:]]
        def rest(t):
            prev=(dt.date.fromisoformat(d)-dt.timedelta(days=1)).isoformat()
            return any(x[0]==prev for x in played[t])
        def streak(t):
            s=0
            for x in reversed(played[t]):
                if (x[1]>0)==(played[t][-1][1]>0) if played[t] else False: s+=1 if x[1]>0 else -1
                else: break
            return s
        rows.append(dict(d=d,fav=fav,dog=dog,gap=abs(exp),upset=upset,margin=abs(m),
            dog_home=(dog==h), fav_tired=rest(fav), dog_tired=rest(dog),
            fav_l5=np.mean(last(fav)) if played[fav] else 0, dog_l5=np.mean(last(dog)) if played[dog] else 0,
            fav_streak=streak(fav), dog_streak=streak(dog)))
    played[h].append((d,m)); played[a].append((d,-m))
n=len(rows); up=[r for r in rows if r['upset']]
print(f"{n} games after Nov 8 judged with only earlier games; upsets: {len(up)} ({len(up)/n:.0%})")
def rate(name,cond):
    s=[r for r in rows if cond(r)]
    if len(s)<8: return
    print(f"  {name:48} upset rate {np.mean([r['upset'] for r in s]):.0%}  (n={len(s)})")
print("\nWHAT PREDICTS UPSETS")
rate("all games",lambda r:True)
rate("close matchup (expected margin < 4)",lambda r:r['gap']<4)
rate("medium (4-8)",lambda r:4<=r['gap']<8)
rate("big favorite (8+)",lambda r:r['gap']>=8)
rate("underdog at HOME",lambda r:r['dog_home'])
rate("underdog on ROAD",lambda r:not r['dog_home'])
rate("favorite tired (2nd of back-to-back), dog rested",lambda r:r['fav_tired'] and not r['dog_tired'])
rate("dog tired, favorite rested",lambda r:r['dog_tired'] and not r['fav_tired'])
rate("favorite COLD (lost its last game by 8+... last5 avg < 0)",lambda r:r['fav_l5']<0)
rate("favorite HOT (last5 avg > +8)",lambda r:r['fav_l5']>8)
rate("underdog HOT (last5 avg > 0)",lambda r:r['dog_l5']>0)
rate("underdog COLD (last5 avg < -8)",lambda r:r['dog_l5']<-8)
print("\nWHEN THE UNDERDOG WINS, BY HOW MUCH?")
c=collections.Counter(('1-5' if r['margin']<=5 else '6-10' if r['margin']<=10 else '11-15' if r['margin']<=15 else '16+') for r in up)
print("  ",{k:f"{c[k]/len(up):.0%}" for k in ['1-5','6-10','11-15','16+']}, f"(n={len(up)})")
fw=[r for r in rows if not r['upset']]
c2=collections.Counter(('1-5' if r['margin']<=5 else '6-10' if r['margin']<=10 else '11-15' if r['margin']<=15 else '16+') for r in fw)
print("  favorites' wins for comparison:",{k:f"{c2[k]/len(fw):.0%}" for k in ['1-5','6-10','11-15','16+']})
