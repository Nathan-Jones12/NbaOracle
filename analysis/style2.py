exec(open('../data/style.py').read().split("half=lambda")[0].replace("rows=pickle.load(open('rows.pkl','rb'))","rows=[]"))
# market-line games (all 129) with revenge, from favourite's view
meet={};rev={}
for k in sorted(GM):
    p=meet.get(frozenset(k[1:])); rev[k]=0 if p is None else (1 if p==k[2] else -1); meet[frozenset(k[1:])]=k[1] if GM[k][0]>GM[k][1] else k[2]
M=[]
for k in sorted(LN):
    l=LN[k][0]; c=l+(rev[k]*(4.0 if ((rev[k]==1 and l<0) or (rev[k]==-1 and l>0)) else 1.5) if rev[k] else 0)
    h,a=k[1],k[2]; fav,dog=(h,a) if c>=0 else (a,h); sg=1 if c>=0 else -1; m=GM[k][0]-GM[k][1]
    p15=norm.cdf(5.5,abs(c),13)-norm.cdf(0,abs(c),13)+norm.cdf(0,-abs(c),13)-norm.cdf(-5.5,-abs(c),13)
    M.append(dict(d=k[0],fav=fav,dog=dog,res=sg*(m-c),ab=abs(m-c),close=float(abs(m)<=5)-p15,tot=LN[k][1]))
def t_of(sel,f,o):
    x=np.array([F[f](g['fav'],g['dog']) for g in sel]); y=np.array([g[o] for g in sel]); x=(x-x.mean())/x.std()
    b=np.polyfit(x,y,1)[0]; res=y-np.polyval(np.polyfit(x,y,1),x); se=np.sqrt(res@res/(len(y)-2)/(x@x)); return b,b/se
for o,f in (('res','pace (both teams)'),('res','MATCH dog pts vs fav pts allowed'),('close','steals dog'),('close','MATCH fav turnovers vs dog steals')):
    b,t=t_of(M,f,o); print(f"vs MARKET (n={len(M)}): {f:40} on {o:6}: effect {b:+.2f} t={t:+.1f}")
# pace measured by the market's own total (pre-game, no leakage)
T=[g for g in M if g['tot']]; x=np.array([g['tot'] for g in T]); y=np.array([g['res'] for g in T]); xs=(x-x.mean())/x.std()
b=np.polyfit(xs,y,1)[0]; r_=y-np.polyval(np.polyfit(xs,y,1),xs); print(f"vs MARKET, pace = game total line (n={len(T)}): fav beats line effect {b:+.2f} t={b/np.sqrt(r_@r_/(len(y)-2)/(xs@xs)):+.1f}")
