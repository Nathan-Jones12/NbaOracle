import numpy as np, pickle
exec(open('empgrade.py').read().split("E=pickle.load")[0].replace("print(","(lambda *a,**k:None)("))
exec(open('compress.py').read().split("E=pickle.load")[0].replace("exec(open('ga_setup.py').read())",""))
B=pickle.load(open('ga_pool_nosas.pkl','rb'))
shown_txt="""DEN 6-10,OKC 6-10,PHX 6-10;BOS 6-10,OKC 6-10,NYK 6-10;ATL 6-10,PHX 6-10,MIN 6-10;BOS 11-15,OKC 6-10,NYK 6-10;DEN 6-10,DET 6-10,BOS 6-10;DET 6-10,NYK 6-10,MIN 6-10;DET 11-15,NYK 6-10,ATL 6-10;BOS 6-10,LAL 11-15,MIN 6-10;DET 6-10,DAL 6-10,LAL 6-10;DEN 6-10,BOS 11-15,MIN 6-10;DEN 6-10,OKC 6-10,PHX 11-15;DEN 6-10,OKC 11-15,ATL 6-10;DEN 1-5,OKC 6-10,PHX 6-10;DEN 6-10,LAL 6-10,PHX 6-10;DET 6-10,LAL 11-15,PHX 6-10;DET 11-15,BOS 6-10,PHX 6-10;BOS 11-15,OKC 11-15,NYK 6-10;DAL 6-10,OKC 6-10,MIN 6-10;BOS 6-10,DAL 6-10,ATL 6-10;BOS 6-10,OKC 11-15,NYK 6-10;DET 6-10,ORL 6-10,LAL 6-10;DET 6-10,DAL 1-5,LAL 6-10;DEN 6-10,OKC 6-10,PHX 1-5;OKC 6-10,LAL 6-10,ATL 6-10;DEN 11-15,LAL 6-10,PHX 6-10;DET 6-10,LAL 11-15,PHX 11-15;DEN 6-10,OKC 11-15,ATL 1-5;BOS 6-10,LAL 6-10,PHX 11-15;BOS 11-15,DAL 6-10,ATL 6-10;DET 6-10,OKC 6-10,LAL 16-20"""
shown=parse(shown_txt)
for n in range(5):
    pset=[B['cands'][x] for x in B['pool'][n][1]]
    print(f"pool[{n}] identical to shown list (same order): {pset==shown} | same slips any order: {set(pset)==set(shown)}")
print("shown list: 30 slips?",len(shown),"| duplicates:",len(set(shown))!=len(shown),"| any Spurs leg:",any(5 in (s[0],s[2],s[4]) for s in shown))
print("any slip with two legs from same game:",any(len({s[0],s[2],s[4]})<3 for s in shown))
Oa=empsim(300_000,11,True); Ob=empsim(300_000,12,False)
print(f"SHOWN set: real-error grader {cov(Oa,shown):.1%} / raw {cov(Ob,shown):.1%}")
for q in (0.0,0.2,0.4): print(f"  garbage-time {q}: {cov(simc(250_000,500+int(q*10),q),shown):.1%}")
Of=sim(300_000,8080,2.5,0.3)
for n,(i,a,j,b,k,c) in enumerate(shown,1):
    p=((Of[i]==a)&(Of[j]==b)&(Of[k]==c)).mean(); print(f"| {n} | {lab[i][a]} | {lab[j][b]} | {lab[k][c]} | 1 in {1/p:.0f} |")
