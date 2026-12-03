import numpy as np, collections
exec(open('profile.py').read().split("import json")[0].replace("print(","(lambda *a,**k:None)("))
# ESPN rows mapped to teams by PPG/3PA/GP matching: GP,PTS,FGM,FGA,FG%,3PM,3PA,3P%,FTM,FTA,FT%,OR,DR,REB,AST,STL,BLK,TO,PF
raw="""MIA,19,119.3,41.9,88.3,47.5,13.8,39.8,34.8,21.6,28.7,75.1,10.7,31.8,42.5,29.0,8.0,5.4,14.0,21.2
MEM,21,118.6,42.3,88.9,47.6,14.7,39.1,37.5,19.3,22.9,84.6,12.4,32.6,45.0,27.0,7.7,5.0,14.6,22.9
HOU,21,118.2,42.9,86.9,49.4,13.0,33.8,38.4,19.5,24.9,78.4,13.2,31.7,44.9,28.8,7.1,5.5,13.3,19.3
CLE,20,117.5,42.0,89.0,47.2,14.5,40.1,36.2,19.0,24.5,77.5,11.2,33.4,44.6,26.8,7.7,5.2,13.5,21.8
SAS,22,117.2,42.2,90.8,46.5,13.1,38.0,34.5,19.6,24.5,80.3,12.8,35.0,47.8,28.5,8.2,6.5,12.3,18.2
LAL,21,116.8,40.4,84.6,47.7,13.8,38.0,36.2,22.3,28.2,79.1,12.1,29.6,41.7,23.9,10.3,5.7,15.5,22.0
POR,20,116.5,39.5,86.8,45.5,15.5,43.8,35.3,22.2,28.3,78.3,12.3,33.8,46.0,25.1,7.3,5.7,15.1,21.8
ATL,19,115.9,42.6,95.1,44.8,14.8,43.3,34.3,15.9,20.6,77.3,14.1,31.7,45.8,30.1,10.4,3.7,14.7,20.9
CHI,19,115.9,41.2,89.8,45.8,13.9,41.2,33.7,19.7,25.4,77.6,12.1,30.9,43.1,28.2,8.0,5.5,15.6,22.9
MIN,21,115.9,42.5,87.9,48.3,13.9,36.7,37.9,17.0,24.7,68.9,12.0,34.9,46.9,25.8,8.8,5.4,15.5,21.0
DEN,19,114.7,41.4,86.4,47.9,10.7,31.2,34.3,21.3,25.8,82.5,10.3,31.6,41.9,27.1,8.7,4.2,13.1,19.5
PHI,21,113.8,40.8,87.3,46.7,12.0,34.2,35.0,20.3,25.3,80.1,9.7,32.3,42.0,26.7,7.8,4.2,11.5,20.0
NOP,22,113.8,39.4,87.6,45.0,10.1,30.5,33.3,24.8,30.9,80.3,12.2,31.2,43.5,23.4,9.9,4.5,15.0,23.5
PHX,19,113.1,41.7,88.6,47.0,13.3,37.0,35.8,16.5,21.7,75.8,11.4,29.5,40.9,27.1,7.8,3.9,13.1,21.5
OKC,21,112.7,42.5,91.7,46.4,11.7,33.0,35.5,16.0,20.4,78.3,11.7,33.6,45.2,23.0,8.0,5.0,11.5,19.2
TOR,19,112.5,41.3,89.2,46.3,11.8,34.9,33.9,18.1,24.7,73.1,13.1,27.8,40.9,28.3,9.3,4.6,12.6,24.5
DAL,20,112.3,40.9,88.2,46.3,12.7,37.4,34.0,17.9,22.8,78.3,12.3,30.7,43.0,26.9,9.8,5.5,14.9,21.4
DET,20,112.2,40.5,87.0,46.5,13.4,36.3,37.0,17.9,22.9,78.3,11.5,31.0,42.5,28.0,9.8,5.7,13.5,22.2
BOS,21,111.3,39.6,88.8,44.6,16.1,44.3,36.3,16.0,21.4,74.7,13.4,31.5,44.9,26.7,8.5,4.2,14.2,21.7
GSW,20,111.0,38.7,86.8,44.6,15.1,41.6,36.3,18.5,23.2,79.7,13.2,31.2,44.3,27.6,8.3,5.4,16.0,21.2
IND,20,110.9,40.6,88.0,46.2,11.3,35.0,32.3,18.4,23.9,76.9,10.4,32.7,43.1,27.2,7.4,4.5,13.4,19.5
BKN,20,110.1,37.9,83.1,45.5,14.5,39.7,36.5,19.9,26.4,75.5,11.1,29.4,40.4,24.8,8.2,4.5,16.6,24.9
MIL,22,110.0,39.5,89.1,44.3,15.0,42.6,35.1,16.2,21.6,74.8,13.1,32.5,45.7,25.4,7.0,4.9,15.4,22.5
WAS,21,109.3,39.0,85.6,45.6,11.1,32.8,33.8,20.2,25.6,79.0,10.4,31.9,42.3,24.1,7.2,5.3,13.2,20.2
NYK,20,109.3,39.2,87.9,44.5,14.4,39.6,36.4,16.6,20.9,79.6,12.7,33.3,46.0,27.0,7.4,4.6,13.3,21.2
LAC,19,109.2,38.6,85.0,45.4,13.7,37.4,36.7,18.2,22.9,79.5,10.6,29.7,40.4,26.3,8.7,4.5,16.1,20.9
UTA,21,108.0,38.7,85.7,45.1,13.1,37.4,35.0,17.6,23.8,73.9,11.7,33.1,44.8,25.4,7.0,5.2,16.3,22.8
ORL,19,107.9,38.7,84.8,45.7,14.3,39.6,36.2,16.1,21.1,76.5,11.2,32.1,43.3,26.8,7.5,4.2,15.3,22.2
SAC,20,106.5,39.0,86.7,45.0,11.8,35.2,33.5,16.8,21.9,76.7,11.1,30.1,41.2,24.8,7.5,3.4,15.8,22.5
CHA,19,102.4,35.9,87.3,41.2,14.2,44.1,32.1,16.4,19.9,82.1,15.1,30.8,45.8,22.6,7.0,4.4,16.5,20.4"""
cols="GP,PTS,FGM,FGA,FGp,TPM,TPA,TPp,FTM,FTA,FTp,OR,DR,REB,AST,STL,BLK,TO,PF".split(',')
S={}
for l in raw.split('\n'):
    p=l.split(','); d=dict(zip(cols,map(float,p[1:]))); t=p[0]
    poss=d['FGA']+0.44*d['FTA']-d['OR']+d['TO']
    d.update(POSS=poss, TP_RATE=d['TPA']/d['FGA']*100, FT_RATE=d['FTA']/d['FGA']*100,
             TWOp=(d['FGM']-d['TPM'])/(d['FGA']-d['TPA'])*100, TOVp=d['TO']/poss*100,
             AST_TO=d['AST']/d['TO'], OREBshare=d['OR']/d['REB']*100)
    S[t]=d
feat={'Points':'PTS','Pace (possessions)':'POSS','FG%':'FGp','2-pt %':'TWOp','3-pt %':'TPp','3-pt attempts':'TPA',
      '3-pt rate (share of shots)':'TP_RATE','Free throw rate':'FT_RATE','FT%':'FTp','Offensive rebounds':'OR',
      'Defensive rebounds':'DR','Total rebounds':'REB','Assists':'AST','Assist/turnover ratio':'AST_TO',
      'Turnovers':'TO','Turnover % (per possession)':'TOVp','Steals':'STL','Blocks':'BLK','Fouls':'PF'}
res=[];rows=[]
for (d,h,a),(hp,ap) in G:
    e=hca+R[ix[h]]-R[ix[a]]; r=(hp-ap)-e; rows.append((h,a,r,e))
r=np.array([x[2] for x in rows]); ar=np.abs(r)
print(f"{len(rows)} games. Noise level for a correlation: about ±{2/np.sqrt(len(rows)):.2f}\n")
print(f"{'Stat':30}{'beats expectations?':>22}{'swingier games?':>18}")
out=[]
for name,k in feat.items():
    diff=np.array([S[h][k]-S[a][k] for h,a,_,_ in rows]); both=np.array([S[h][k]+S[a][k] for h,a,_,_ in rows])
    c1=np.corrcoef(diff,r)[0,1]; c2=np.corrcoef(both,ar)[0,1]; out.append((name,c1,c2))
    flag=lambda c: ' <--' if abs(c)>2/np.sqrt(len(rows)) else ''
    print(f"{name:30}{c1:>+18.2f}{flag(c1):4}{c2:>+14.2f}{flag(c2):4}")
# pace mismatch
pm=np.array([abs(S[h]['POSS']-S[a]['POSS']) for h,a,_,_ in rows]); print(f"{'Pace mismatch':30}{'':>22}{np.corrcoef(pm,ar)[0,1]:>+14.2f}")
# Cross-validated: strength-only vs strength+all stat diffs
from numpy.linalg import solve
keys=list(feat.values())
rng=np.random.default_rng(0); idx=rng.permutation(len(G)); folds=np.array_split(idx,10)
e1=[];e2=[];b1=[];b2=[]
def band(m): m=abs(m); return 0 if m<=5.5 else 1 if m<=10.5 else 2 if m<=15.5 else 3 if m<=20.5 else 4 if m<=25.5 else 5
for f in folds:
    tr=[G[i] for i in range(len(G)) if i not in set(f)]; te=[G[i] for i in f]
    mu_,hca_,O_,D_=fit(tr); R_=O_+D_
    def X(g):
        (d,h,a),_=g; return np.array([S[h][k]-S[a][k] for k in keys])
    Xtr=np.array([X(g) for g in tr]); ytr=np.array([ (g[1][0]-g[1][1])-(hca_+R_[ix[g[0][1]]]-R_[ix[g[0][2]]]) for g in tr])
    mu_x=Xtr.mean(0); sd_x=Xtr.std(0)+1e-9; Z=(Xtr-mu_x)/sd_x
    w=solve(Z.T@Z+50*np.eye(len(keys)),Z.T@ytr)
    for g in te:
        (d,h,a),(hp,ap)=g; act=hp-ap; base=hca_+R_[ix[h]]-R_[ix[a]]; plus=base+((X(g)-mu_x)/sd_x)@w
        e1.append(abs(act-base)); e2.append(abs(act-plus))
        b1.append((np.sign(base)==np.sign(act)) and band(base)==band(act)); b2.append((np.sign(plus)==np.sign(act)) and band(plus)==band(act))
print(f"\nOUT-OF-SAMPLE TEST (10-fold, predicting games the model never saw):")
print(f"  team strength only:            avg miss {np.mean(e1):.2f} pts, exact winner+band {np.mean(b1):.1%}")
print(f"  strength + ALL {len(keys)} stats:       avg miss {np.mean(e2):.2f} pts, exact winner+band {np.mean(b2):.1%}")
