import numpy as np, collections
games={}; logs=collections.defaultdict(list)
team=None
for line in open('logs.txt'):
    line=line.strip()
    if not line: continue
    if line.startswith('#'): team=line[1:]; continue
    d,opp,ha,tp,op=line.split(','); tp,op=int(tp),int(op)
    logs[team].append((d,opp,tp-op))
    key=(d,)+tuple(sorted([team,opp]))
    games[key]=(team,opp,tp-op)
def band(m):
    m=abs(m)
    return '1-5' if m<=5.5 else '6-10' if m<=10.5 else '11-15' if m<=15.5 else '16-20' if m<=20.5 else '21-25' if m<=25.5 else '26+'
def stats(t,before=None):
    g=[x for x in logs[t] if before is None or x[0]<before]
    w=[m for _,_,m in g if m>0]; l=[-m for _,_,m in g if m<0]
    return (np.mean(w) if w else np.nan, np.mean(l) if l else np.nan, len(w), len(l))
# ---- Today's matchups (fav first, by market)
today=[('DEN','PHI',6.5),('DET','MEM',7.5),('BOS','CHA',12.5),('DAL','ORL',1.5),('OKC','BKN',11.5),
       ('SAS','TOR',13.5),('LAL','NOP',9.5),('NYK','MIL',8.5),('ATL','IND',6.0),('PHX','SAC',10.5),('MIN','LAC',5.5)]
print("TEAM: avg win margin / avg loss margin (W-L)")
for t in sorted(logs): 
    w,l,nw,nl=stats(t); print(f"{t}: wins by {w:.1f}, loses by {l:.1f} ({nw}-{nl})")
print("\nYOUR METHOD for today")
for f,d,s in today:
    fw,fl,_,_=stats(f); dw,dl,_,_=stats(d)
    fav=(fw+dl)/2; dog=(dw+fl)/2
    print(f"{f} over {d}: if {f} wins -> ({fw:.1f}+{dl:.1f})/2 = {fav:.1f} -> {f} {band(fav)}   | if {d} wins -> ({dw:.1f}+{fl:.1f})/2={dog:.1f} -> {d} {band(dog)}   [line {s}]")
# ---- Backtest: only games between tracked teams, after Nov 8, using only earlier games
hits=collections.Counter(); n=0; err=[]; base_err=[]
allwin=[abs(m) for v in games.values() for m in [v[2]]]
for (d,a,b),(t,o,m) in sorted(games.items()):
    if d<'2026-11-08' or o not in logs: continue
    winner,loser=(t,o) if m>0 else (o,t)
    ww,_,nw,_=stats(winner,d); _,ll,_,nl=stats(loser,d)
    if nw<3 or nl<3: continue
    pred=(ww+ll)/2; act=abs(m); n+=1
    hits['method']+= band(pred)==band(act)
    hits['always 1-5']+= band(act)=='1-5'
    hits['always 6-10']+= band(act)=='6-10'
    hits['always 11-15']+= band(act)=='11-15'
    err.append(abs(pred-act))
prior=[abs(v[2]) for k,v in games.items()]
print(f"\nBACKTEST on {n} games (winner known in advance, only earlier games used):")
for k,v in hits.items(): print(f"  {k}: {v}/{n} = {v/n:.0%}")
print(f"  method avg miss: {np.mean(err):.1f} pts")
# what does the band distribution look like overall
c=collections.Counter(band(abs(v[2])) for v in games.values()); tot=sum(c.values())
print("\nAll games this season, final margin bands:", {k:f"{c[k]/tot:.0%}" for k in ['1-5','6-10','11-15','16-20','21-25','26+']}, "n=",tot)
