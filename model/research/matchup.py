import numpy as np, json
exec(open('allstats.py').read().split("feat={")[0].replace("print(","(lambda *a,**k:None)("))
OPP=json.load(open('opp.json'))
for t,o in OPP.items():
    poss=o['FGA']+0.44*o['FTA']-o['OR']+o['TO']
    o.update(TP_RATE=o['TPA']/o['FGA']*100, FT_RATE=o['FTA']/o['FGA']*100, TWOp=(o['FGM']-o['TPM'])/(o['FGA']-o['TPA'])*100,
             TOVp=o['TO']/poss*100, ORp=o['OR']/(o['OR']+S[t]['DR'])*100)
for t,s in S.items(): s['ORp']=s['OR']/(s['OR']+OPP[t]['DR'])*100
pairs={ # (offense stat of X, defense-allowed stat of Y, label)
 '3-pt % vs 3-pt % allowed':('TPp','TPp'),
 '3-pt volume vs 3s allowed':('TP_RATE','TP_RATE'),
 '2-pt % vs 2-pt % allowed':('TWOp','TWOp'),
 'Turnovers vs turnovers forced':('TOVp','TOVp'),
 'Off. rebounding vs boards allowed':('ORp','ORp'),
 'Getting to the line vs fouls allowed':('FT_RATE','FT_RATE'),
 'Assists vs assists allowed':('AST','AST'),
 'Shots blocked: FG% vs blocks allowed':('FGp','BLK')}
avgS={k:np.mean([S[t][k] for t in S]) for k in S['LAL']}
avgO={k:np.mean([OPP[t][k] for t in OPP]) for k in OPP['LAL']}
# points-level residuals: each game gives 2 rows (home offense vs away D, away offense vs home D)
rows=[]
for (d,h,a),(hp,ap) in G:
    eh=mu+O[ix[h]]-D[ix[a]]+hca/2; ea=mu+O[ix[a]]-D[ix[h]]-hca/2
    rows.append((h,a,hp-eh)); rows.append((a,h,ap-ea))
r=np.array([x[2] for x in rows]); n=len(r)
print(f"{n} team-games. Noise level about ±{2/np.sqrt(n):.2f}\n")
print(f"{'Matchup (offense vs defense)':40}{'effect on points':>18}")
X=[]
for name,(ko,kd) in pairs.items():
    f=np.array([(S[x][ko]-avgS[ko])*(OPP[y][kd]-avgO[kd]) for x,y,_ in rows]); X.append(f)
    c=np.corrcoef(f,r)[0,1]; print(f"{name:40}{c:>+14.2f}{'  <--' if abs(c)>2/np.sqrt(n) else ''}")
# pace x pace on total points
tot=[];pp=[]
for (d,h,a),(hp,ap) in G:
    et=2*mu+O[ix[h]]+O[ix[a]]-D[ix[h]]-D[ix[a]]; tot.append(hp+ap-et)
    pp.append((S[h]['POSS']-avgS['POSS'])+(S[a]['POSS']-avgS['POSS']))
print(f"{'Both teams fast -> more total points':40}{np.corrcoef(pp,tot)[0,1]:>+14.2f}")
# out-of-sample margin test with matchup features
keys=list(pairs.values())
def feats(h,a):
    fh=[(S[h][ko]-avgS[ko])*(OPP[a][kd]-avgO[kd]) for ko,kd in keys]
    fa=[(S[a][ko]-avgS[ko])*(OPP[h][kd]-avgO[kd]) for ko,kd in keys]
    return np.array(fh)-np.array(fa)
rng=np.random.default_rng(0); idx=rng.permutation(len(G)); folds=np.array_split(idx,10)
def band(m): m=abs(m); return 0 if m<=5.5 else 1 if m<=10.5 else 2 if m<=15.5 else 3 if m<=20.5 else 4 if m<=25.5 else 5
e1=[];e2=[];b1=[];b2=[]
for f in folds:
    fs=set(f); tr=[G[i] for i in range(len(G)) if i not in fs]; te=[G[i] for i in f]
    mu_,hca_,O_,D_=fit(tr); R_=O_+D_
    Xtr=np.array([feats(h,a) for (d,h,a),_ in tr]); ytr=np.array([(hp-ap)-(hca_+R_[ix[h]]-R_[ix[a]]) for (d,h,a),(hp,ap) in tr])
    m_=Xtr.mean(0); s_=Xtr.std(0)+1e-9; Z=(Xtr-m_)/s_; w=np.linalg.solve(Z.T@Z+50*np.eye(len(keys)),Z.T@ytr)
    for (d,h,a),(hp,ap) in te:
        act=hp-ap; base=hca_+R_[ix[h]]-R_[ix[a]]; plus=base+((feats(h,a)-m_)/s_)@w
        e1.append(abs(act-base)); e2.append(abs(act-plus))
        b1.append(np.sign(base)==np.sign(act) and band(base)==band(act)); b2.append(np.sign(plus)==np.sign(act) and band(plus)==band(act))
print(f"\nOUT-OF-SAMPLE (games the model never saw):")
print(f"  strength only:              avg miss {np.mean(e1):.2f}, exact winner+band {np.mean(b1):.1%}")
print(f"  strength + 8 matchups:      avg miss {np.mean(e2):.2f}, exact winner+band {np.mean(b2):.1%}")
# tonight's biggest matchup edges
tonight=[('PHI','DEN'),('DET','MEM'),('BOS','CHA'),('DAL','ORL'),('OKC','BKN'),('SAS','TOR'),('NOP','LAL'),('MIL','NYK'),('ATL','IND'),('PHX','SAC'),('LAC','MIN')]
print("\nTonight: biggest offense-vs-defense mismatches (z-scores)")
for h,a in tonight:
    out=[]
    for name,(ko,kd) in pairs.items():
        sdo=np.std([S[t][ko] for t in S]); sdd=np.std([OPP[t][kd] for t in OPP])
        for x,y in ((h,a),(a,h)):
            z=((S[x][ko]-avgS[ko])/sdo)*((OPP[y][kd]-avgO[kd])/sdd)
            out.append((z,f"{x} {name.split(' vs ')[0]} vs {y} D ({z:+.1f})"))
    out.sort(reverse=True); print(f"  {a}@{h}: "+"; ".join(s for z,s in out[:2]))
