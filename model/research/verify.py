import numpy as np, pickle, collections
exec(open('ga_setup.py').read())
d=pickle.load(open('ga_pool.pkl','rb')); pool=d['pool']; cands=d['cands']
MIXED=parse("""SAS 26+,LAL 6-10,ATL 6-10;DET 6-10,SAS 26+,PHX 6-10;DEN 6-10,LAL 6-10,MIN 6-10;DET 6-10,LAL 6-10,NYK 6-10;SAS 26+,LAL 11-15,ATL 6-10;DET 6-10,ATL 6-10,MIN 6-10;DEN 6-10,SAS 26+,NYK 6-10;OKC 6-10,LAL 6-10,PHX 6-10;SAS 11-15,LAL 6-10,ATL 6-10;DEN 6-10,ATL 6-10,PHX 6-10;OKC 6-10,SAS 26+,MIN 6-10;LAL 11-15,NYK 6-10,MIN 6-10;DEN 6-10,DET 6-10,OKC 6-10;SAS 11-15,NYK 6-10,PHX 6-10;DET 6-10,SAS 26+,PHX 11-15;OKC 6-10,LAL 11-15,PHX 6-10;BOS 26+,OKC 11-15,MIN 6-10;BOS 6-10,DAL 6-10,MIN 6-10;SAS 11-15,LAL 11-15,ATL 6-10;DEN 6-10,DET 6-10,OKC 11-15;ORL 6-10,OKC 6-10,NYK 6-10;DET 6-10,BOS 11-15,DAL 6-10;DEN 6-10,BOS 26+,DAL 6-10;BOS 6-10,ORL 6-10,ATL 6-10;DET 6-10,BOS 26+,ORL 6-10;BOS 11-15,ATL 6-10,PHX 11-15;DET 6-10,BOS 6-10,NYK 11-15;BOS 6-10,DAL 6-10,MIN 11-15;BOS 26+,ATL 6-10,PHX 11-15;BOS 11-15,ORL 6-10,NYK 11-15""")
def cov(O,sl):
    m=np.zeros(O.shape[1],bool)
    for (i,a,j,b,k,c) in sl: m|=(O[i]==a)&(O[j]==b)&(O[k]==c)
    return m.mean()
sets={'Mixed (earlier)':MIXED,'Revenge (greedy)':REV}
for n,(b,S) in enumerate(pool[:5]): sets[f'Search #{n+1} (train {b:.1%})']=[cands[x] for x in S]
# consensus set: slips appearing most across top sets, then fill greedily on a fresh 'selection' sample
freq=collections.Counter(cands[x] for _,S in pool[:8] for x in S)
Osel=sim(150_000,555)
cons=[]; m=np.zeros(Osel.shape[1],bool)
pool_sl=list(freq.keys())
H={s:(Osel[s[0]]==s[1])&(Osel[s[2]]==s[3])&(Osel[s[4]]==s[5]) for s in pool_sl}
for _ in range(30):
    best=max((s for s in pool_sl if s not in cons),key=lambda s:((H[s]&~m).sum(), freq[s]))
    cons.append(best); m|=H[best]
sets['Consensus of best sets']=cons
Of=sim(400_000,777)   # FRESH sims never used for search
print(f"{'Set':30}{'FRESH sims':>12}")
res={}
for k,sl in sets.items(): res[k]=cov(Of,sl); print(f"{k:30}{res[k]:12.2%}")
scen=[(s,p) for s in (0,2.5,5) for p in (0.0,0.3,0.5)]
Os={sp:sim(200_000,900+i,*sp) for i,sp in enumerate(scen)}
best_key=max((k for k in sets if k.startswith('Search') or k.startswith('Consensus')),key=lambda k:res[k])
print(f"\nAll 9 scenarios (fresh): rev/push")
print(f"{'':30}"+"".join(f"{s}/{p}".rjust(9) for s,p in scen))
for k in ('Mixed (earlier)','Revenge (greedy)',best_key):
    print(f"{k:30}"+"".join(f"{cov(Os[sp],sets[k]):9.1%}" for sp in scen))
pickle.dump(dict(sets=sets,best_key=best_key,res=res),open('verify.pkl','wb'))
