import numpy as np
from scipy.stats import norm
rng=np.random.default_rng(1)
# home team win prob from data feed
games={'CLE':('IND',.59),'PHI':('MEM',.613),'MIA':('ATL',.605),'CHI':('NYK',.249),
       'HOU':('TOR',.667),'PHX':('LAC',.69),'GSW':('UTA',.618),'POR':('MIN',.556)}
team_game={}
for h,(a,p) in games.items(): team_game[h]=(h,1); team_game[a]=(h,-1)
B={'1-5':(1,5),'6-10':(6,10),'11-15':(11,15),'16-20':(16,20),'21-25':(21,25),'26+':(26,999)}
slips=[l.split(',') for l in """HOU 11-15,NYK 6-10,PHX 6-10
PHI 1-5,MIA 1-5,GSW 1-5
HOU 6-10,GSW 6-10,POR 1-5
NYK 11-15,PHX 6-10,MIN 1-5
CLE 1-5,PHI 1-5,POR 1-5
HOU 11-15,GSW 1-5,MIA 1-5
NYK 6-10,PHI 6-10,HOU 16-20
PHX 11-15,CLE 6-10,MIN 6-10
MEM 1-5,UTA 1-5,ATL 1-5
UTA 1-5,HOU 11-15,NYK 6-10
MEM 1-5,PHX 6-10,MIN 1-5
ATL 1-5,GSW 6-10,HOU 6-10
IND 1-5,NYK 11-15,POR 1-5
CHI 1-5,MEM 1-5,MIN 6-10
MEM 6-10,MIA 6-10,GSW 1-5
ATL 6-10,MIN 6-10,PHX 11-15
LAC 1-5,PHI 1-5,UTA 1-5
TOR 1-5,ATL 1-5,CLE 1-5
HOU 16-20,PHX 11-15,NYK 11-15
NYK 16-20,HOU 11-15,MIN 6-10
HOU 21-25,GSW 6-10,MIA 6-10
GSW 11-15,HOU 16-20,PHI 6-10
HOU 26+,NYK 16-20,PHX 16-20
PHX 16-20,CLE 11-15,POR 6-10
CLE 6-10,NYK 6-10,GSW 6-10
MIA 1-5,MIN 1-5,CLE 6-10
PHI 1-5,NYK 6-10,UTA 1-5
GSW 1-5,PHX 1-5,PHI 1-5
ATL 1-5,HOU 11-15,POR 1-5
POR 6-10,HOU 6-10,MIA 6-10
LAC 1-5,HOU 11-15,NYK 6-10
LAC 1-5,MIA 1-5,GSW 1-5
LAC 11-15,HOU 16-20,MIA 1-5
CHI 1-5,HOU 11-15,GSW 1-5""".split('\n')]
N=1_000_000
for sd in (11,12.5,14):
    M={}
    for h,(a,p) in games.items():
        s=norm.ppf(p)*sd
        m=np.round(rng.normal(s,sd,N))
        while (m==0).any():  # no ties in NBA
            z=m==0; m[z]=np.round(rng.normal(s,sd,z.sum()))
        M[h]=m
    hits=np.zeros(N,int); per=[]
    for sl in slips:
        ok=np.ones(N,bool)
        for leg in sl:
            t,b=leg.split(); h,sg=team_game[t]; lo,hi=B[b]
            v=M[h]*sg; ok&=(v>=lo)&(v<=hi)
        hits+=ok; per.append(ok.mean())
    print(f"sd={sd}: P3={(hits>2).mean():.4%} P(>=1 hit)={ (hits>0).mean():.2%}  P(>=2)={(hits>1).mean():.3%}  avg per slip={np.mean(per):.3%}  best slip={max(per):.3%} (#{np.argmax(per)+1})")
