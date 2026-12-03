import numpy as np, pickle, collections
exec(open('ga_setup.py').read())
d=pickle.load(open('ga_pool_nosas.pkl','rb')); pool=d['pool']; cands=d['cands']
v=pickle.load(open('verify.pkl','rb')); SP=v['sets']['Search #5 (train 13.9%)']
def cov(O,sl):
    m=np.zeros(O.shape[1],bool)
    for (i,a,j,b,k,c) in sl: m|=(O[i]==a)&(O[j]==b)&(O[k]==c)
    return m.mean()
Of=sim(400_000,7070)
cand_sets=[[cands[x] for x in S] for _,S in pool[:5]]
fr=[cov(Of,s) for s in cand_sets]; NS=cand_sets[int(np.argmax(fr))]
print("No-Spurs top sets on FRESH sims:",[f"{x:.2%}" for x in fr], "(train:",[f"{b:.2%}" for b,_ in pool[:5]],")")
print(f"Spurs anchor set on same fresh sims: {cov(Of,SP):.2%} | Revenge greedy: {cov(Of,REV):.2%}")
scen=[(s,p) for s in (0,2.5,5) for p in (0.0,0.3,0.5)]
print(f"\n{'':22}"+"".join(f"{s}/{p}".rjust(9) for s,p in scen))
Os={sp:sim(200_000,1900+i,*sp) for i,sp in enumerate(scen)}
for k,sl in [('Spurs anchor',SP),('NO Spurs',NS),('Revenge greedy',REV)]:
    print(f"{k:22}"+"".join(f"{cov(Os[sp],sl):9.1%}" for sp in scen))
W=(Of>=6)
win=[];full=[];hits=np.zeros(Of.shape[1],int)
for (i,a,j,b,k,c) in NS:
    ww=(W[i]==(a>=6))&(W[j]==(b>=6))&(W[k]==(c>=6)); hh=ww&(Of[i]==a)&(Of[j]==b)&(Of[k]==c); win.append(ww.mean()); full.append(hh.mean()); hits+=hh
legs=collections.Counter(lab[g][o] for s in NS for g,o in ((s[0],s[1]),(s[2],s[3]),(s[4],s[5])))
games=collections.Counter(G[g][1]+'@'+G[g][0] for s in NS for g in (s[0],s[2],s[4]))
print(f"\nNO-SPURS SET: all-winners-right per slip {np.mean(win):.1%} | margins right given winners {np.mean(np.array(full)/np.array(win)):.2%} | P(2+ hits) {np.mean(hits>=2):.2%}")
print("games:",dict(sorted(games.items(),key=lambda z:-z[1])))
by=collections.defaultdict(list)
for l,c in legs.items(): by[l.split()[0]].append(f"{l.split()[1]} x{c}")
for t in sorted(by,key=lambda t:-sum(int(x.split('x')[1]) for x in by[t])): print(f"  {t}: {', '.join(by[t])}")
print("\nFINAL NO-SPURS SET")
for n,(i,a,j,b,k,c) in enumerate(NS,1):
    p=((Of[i]==a)&(Of[j]==b)&(Of[k]==c)).mean(); print(f"| {n} | {lab[i][a]} | {lab[j][b]} | {lab[k][c]} | 1 in {1/p:.0f} |")
# per-game band probabilities (for anchor reasoning)
print("\nwin prob / most likely band per game:")
for g in range(len(G)):
    pr=np.bincount(Of[g],minlength=12)/Of.shape[1]; fav=0 if pr[:6].sum()>.5 else 1
    print(f"  {G[g][1]}@{G[g][0]}: {lab[g][fav*6].split()[0]} wins {max(pr[:6].sum(),pr[6:].sum()):.0%}; bands "+" ".join(f"{bl[x]}:{pr[fav*6+x]:.0%}" for x in range(6)))
