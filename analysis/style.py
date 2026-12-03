exec(open('../data/common.py').read())
import pickle, json
from scipy.stats import norm
src=open('../model/research/allstats.py').read()
raw=src.split('raw="""')[1].split('"""')[0]
cols="GP,PTS,FGM,FGA,FGp,TPM,TPA,TPp,FTM,FTA,FTp,OR,DR,REB,AST,STL,BLK,TO,PF".split(',')
S={}
for l in raw.split('\n'):
    p=l.split(','); d=dict(zip(cols,map(float,p[1:]))); poss=d['FGA']+0.44*d['FTA']-d['OR']+d['TO']
    d.update(POSS=poss,TPR=d['TPA']/d['FGA']*100,FTR=d['FTA']/d['FGA']*100,TOV=d['TO']/poss*100,ORS=d['OR']/(d['OR']+d['DR'])*100); S[p[0]]=d
O=json.load(open('../model/research/opp.json'))
for t,d in O.items():
    poss=d['FGA']+0.44*d['FTA']-d['OR']+d['TO']; d.update(TPR=d['TPA']/d['FGA']*100,FTR=d['FTA']/d['FGA']*100,TOV=d['TO']/poss*100)
rows=pickle.load(open('rows.pkl','rb'))
def centre(r):
    c=r['line'] if r['line'] is not None else 0.8*r['pred']+0.6
    if r['rev']!=0: c+=r['rev']*(4.0 if ((r['rev']==1 and c<0) or (r['rev']==-1 and c>0)) else 1.5)
    return c
G=[]
for r in rows:
    c=centre(r); h,a=r['k'][1],r['k'][2]; fav,dog=(h,a) if c>=0 else (a,h); sg=1 if c>=0 else -1
    res=sg*(r['m']-c); p15=norm.cdf(5.5,abs(c),13)-norm.cdf(0,abs(c),13)+norm.cdf(0,-abs(c),13)-norm.cdf(-5.5,-abs(c),13)
    G.append(dict(d=r['k'][0],fav=fav,dog=dog,res=res,ab=abs(r['m']-c),close=float(abs(r['m'])<=5)-p15))
F={
 'pace (both teams)':lambda f,d:(S[f]['POSS']+S[d]['POSS'])/2,
 '3pt rate (both)':lambda f,d:(S[f]['TPR']+S[d]['TPR'])/2,
 '3pt rate fav':lambda f,d:S[f]['TPR'],'3pt rate dog':lambda f,d:S[d]['TPR'],
 '3pt % fav':lambda f,d:S[f]['TPp'],'3pt % dog':lambda f,d:S[d]['TPp'],
 'turnover % fav':lambda f,d:S[f]['TOV'],'turnover % dog':lambda f,d:S[d]['TOV'],
 'off. rebound share fav':lambda f,d:S[f]['ORS'],'off. rebound share dog':lambda f,d:S[d]['ORS'],
 'free-throw rate fav':lambda f,d:S[f]['FTR'],'free-throw rate dog':lambda f,d:S[d]['FTR'],
 'FT % fav (closing games)':lambda f,d:S[f]['FTp'],'FT % dog':lambda f,d:S[d]['FTp'],
 'blocks fav':lambda f,d:S[f]['BLK'],'steals fav':lambda f,d:S[f]['STL'],'blocks dog':lambda f,d:S[d]['BLK'],'steals dog':lambda f,d:S[d]['STL'],
 'fouls dog (hack-a / late fouls)':lambda f,d:S[d]['PF'],
 'MATCH fav 3pt rate x dog 3pt% allowed':lambda f,d:S[f]['TPR']*O[d]['TPp'],
 'MATCH dog 3pt rate x fav 3pt% allowed':lambda f,d:S[d]['TPR']*O[f]['TPp'],
 'MATCH fav off reb vs dog reb allowed':lambda f,d:S[f]['OR']+O[d]['OR'],
 'MATCH fav turnovers vs dog steals':lambda f,d:S[f]['TOV']*S[d]['STL'],
 'MATCH dog turnovers vs fav steals':lambda f,d:S[d]['TOV']*S[f]['STL'],
 'MATCH fav pts vs dog pts allowed':lambda f,d:S[f]['PTS']+O[d]['PTS'],
 'MATCH dog pts vs fav pts allowed':lambda f,d:S[d]['PTS']+O[f]['PTS'],
 'MATCH fav FT rate vs dog fouls':lambda f,d:S[f]['FTR']*S[d]['PF'],
}
outs={'fav beats line (pts)':'res','wilder game (size of miss)':'ab','more close games (1-5)':'close'}
half=lambda g:g['d']<'2026-11-20'
def t_of(sel,f,o):
    x=np.array([F[f](g['fav'],g['dog']) for g in sel]); y=np.array([g[o] for g in sel]); x=(x-x.mean())/x.std()
    b=np.polyfit(x,y,1)[0]; res=y-np.polyval(np.polyfit(x,y,1),x); se=np.sqrt(res@res/(len(y)-2)/(x@x)); return b,b/se
hits=[]
print(f"{len(G)} games | {len(F)} style factors x {len(outs)} outcomes = {len(F)*len(outs)} tests -> ~{len(F)*len(outs)*0.05:.0f} would look 'real' by luck")
for on,o in outs.items():
    for f in F:
        b,t=t_of(G,f,o); b1,t1=t_of([g for g in G if half(g)],f,o); b2,t2=t_of([g for g in G if not half(g)],f,o)
        if abs(t)>=2: hits.append((on,f,b,t,t1,t2))
print("\nfactors with |t|>=2 overall (per 1 standard-deviation change in the stat), and whether BOTH halves agree:")
for on,f,b,t,t1,t2 in sorted(hits,key=lambda x:-abs(x[3])):
    rep="REPLICATES" if (np.sign(t1)==np.sign(t2)==np.sign(t) and min(abs(t1),abs(t2))>=1.3) else "only one half"
    print(f"  {on:28} {f:42} effect {b:+.2f} t={t:+.1f} | halves t={t1:+.1f}, {t2:+.1f} -> {rep}")
if not hits: print("  none")
pickle.dump((S,O),open('style_stats.pkl','wb'))
