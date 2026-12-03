import numpy as np, pickle, collections
exec(open('ga_setup.py').read())
v=pickle.load(open('verify.pkl','rb')); sets=v['sets']
FIN=sets['Search #5 (train 13.9%)']; R=sets['Revenge (greedy)']
O=sim(400_000,4242); W=(O>=6)
def stats(sl,name):
    win=[];full=[];anyw=np.zeros(O.shape[1],bool);anyh=np.zeros(O.shape[1],bool); hits=np.zeros(O.shape[1],int)
    for (i,a,j,b,k,c) in sl:
        ww=(W[i]==(a>=6))&(W[j]==(b>=6))&(W[k]==(c>=6)); hh=ww&(O[i]==a)&(O[j]==b)&(O[k]==c)
        win.append(ww.mean()); full.append(hh.mean()); anyw|=ww; anyh|=hh; hits+=hh
    legs=collections.Counter(lab[g][o] for s in sl for g,o in ((s[0],s[1]),(s[2],s[3]),(s[4],s[5])))
    bands=collections.Counter(lab[g][o].split()[1] for s in sl for g,o in ((s[0],s[1]),(s[2],s[3]),(s[4],s[5])))
    games=collections.Counter(G[g][1]+'@'+G[g][0] for s in sl for g in (s[0],s[2],s[4]))
    pairs=[len({(s[0],s[1]),(s[2],s[3]),(s[4],s[5])}&{(t[0],t[1]),(t[2],t[3]),(t[4],t[5])}) for x,s in enumerate(sl) for t in sl[x+1:]]
    combos=len(set((s[0],s[1]>=6,s[2],s[3]>=6,s[4],s[5]>=6) for s in sl))
    gamesets=len(set((s[0],s[2],s[4]) for s in sl))
    print(f"\n== {name} ==")
    print(f"  chance >=1 hit {anyh.mean():.2%} | avg slip 1 in {1/np.mean(full):.0f} | all-winners-right per slip {np.mean(win):.1%} | margins right given winners {np.mean(np.array(full)/np.array(win)):.2%}")
    print(f"  wasted overlap: P(2+ hits same night) {np.mean(hits>=2):.2%}  | avg shared legs between two slips {np.mean(pairs):.2f}")
    print(f"  distinct winner combos {combos}/30 | distinct 3-game groups {gamesets}/30")
    print(f"  bands used: {dict(bands)}")
    print(f"  games used: {dict(sorted(games.items()))}")
    print(f"  legs: {dict(legs.most_common())}")
    return anyh,hits
a1,h1=stats(R,'REVENGE (greedy)'); a2,h2=stats(FIN,'SEARCH WINNER')
print(f"\nOverlap check: nights where SEARCH hits but REVENGE doesn't: {np.mean(a2&~a1):.2%}; reverse: {np.mean(a1&~a2):.2%}")
print("\nFINAL SET")
for n,(i,a,j,b,k,c) in enumerate(FIN,1):
    p=((O[i]==a)&(O[j]==b)&(O[k]==c)).mean(); print(f"| {n} | {lab[i][a]} | {lab[j][b]} | {lab[k][c]} | 1 in {1/p:.0f} |")
