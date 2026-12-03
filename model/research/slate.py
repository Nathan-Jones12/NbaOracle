import numpy as np
from scipy.stats import norm
rng=np.random.default_rng(2); N=1_000_000; sd=12.5
p={'CLE':.59,'PHI':.613,'MIA':.605,'CHI':.249,'HOU':.667,'PHX':.69,'GSW':.618,'POR':.556}
M=np.array([np.round(rng.normal(norm.ppf(v)*sd,sd,N)) for v in p.values()])
M[M==0]=1
a=np.abs(M)
fav=np.array([1,1,1,-1,1,1,1,1])[:,None]
print("all 8 favs win", ((M*fav)>0).all(0).mean())
print(">=1 game within 5", (a<=5).any(0).mean())
print(">=1 game 20+", (a>=20).any(0).mean())
print(">=3 games within 10", ((a<=10).sum(0)>=3).mean())
print(">=1 upset ", 1-((M*fav)>0).all(0).mean())
print(">=2 upsets", (((M*fav)<0).sum(0)>=2).mean())
# team/game totals, sd ~ 18 for game total, 11 for team total
for name,proj,line,sdv in [("Rockets 100+",115,99.5,11),("IND-CLE over 215.5 alt",230,215.5,18),("MIN-POR over 200.5 alt",224,200.5,18),("NYK hold CHI under 120.5",110.4,120.5,11)]:
    z=(proj-line)/sdv
    print(name, round(norm.cdf(z if 'under' not in name else z*-1*-1),3))
