exec(open('../data/common.py').read())
import collections, datetime as dt, pickle
from scipy.stats import norm
DIV={'ATL':'SE','CHA':'SE','MIA':'SE','ORL':'SE','WAS':'SE','BOS':'AT','BKN':'AT','NYK':'AT','PHI':'AT','TOR':'AT','CHI':'CE','CLE':'CE','DET':'CE','IND':'CE','MIL':'CE',
     'DEN':'NW','MIN':'NW','OKC':'NW','POR':'NW','UTA':'NW','GSW':'PA','LAC':'PA','LAL':'PA','PHX':'PA','SAC':'PA','DAL':'SW','HOU':'SW','MEM':'SW','NOP':'SW','SAS':'SW'}
EAST={'SE','AT','CE'}
TZ={**{t:0 for t in 'ATL BOS BKN CHA CLE DET IND MIA NYK ORL PHI TOR WAS'.split()},**{t:-1 for t in 'CHI DAL HOU MEM MIL MIN NOP OKC SAS'.split()},
    **{t:-2 for t in 'DEN UTA PHX'.split()},**{t:-3 for t in 'GSW LAC LAL POR SAC'.split()}}
D0=dt.date.fromisoformat; order=sorted(GM)
games_of=collections.defaultdict(list)
for k in order:
    for t in k[1:]: games_of[t].append(k)
rows=pickle.load(open('../data/rows.pkl','rb')); pred={r['k']:r['pred'] for r in rows}
def ctx(t,k):
    L=games_of[t]; i=L.index(k); prev=L[i-1] if i else None; nxt=L[i+1] if i+1<len(L) else None
    res=[(GM[g][0]-GM[g][1])*(1 if g[1]==t else -1) for g in L[:i]]
    loc=lambda g:g[1]                                   # game played in home team's city
    f={}
    f['b2b']=prev is not None and (D0(k[0])-D0(prev[0])).days==1
    f['3in4']=sum(1 for g in L[:i] if (D0(k[0])-D0(g[0])).days<=3)>=2
    f['rested3+']=prev is None or (D0(k[0])-D0(prev[0])).days>=3
    f['tz_jump']=prev is not None and abs(TZ[loc(prev)]-TZ[loc(k)])>=2
    road=0
    for g in reversed(L[:i]):
        if g[2]==t: road+=1
        else: break
    f['road_trip3+']=(k[2]==t) and road>=2
    f['won_by15_last']=bool(res) and res[-1]>=15
    f['lost_by15_last']=bool(res) and res[-1]<=-15
    s=0
    for x in reversed(res):
        if (x>0)==(res[-1]>0): s+=1 if x>0 else -1
        else: break
    f['win_streak3+']=s>=3; f['lose_streak3+']=s<=-3
    f['hot_last5']=len(res)>=5 and sum(x>0 for x in res[-5:])>=4
    f['cold_last5']=len(res)>=5 and sum(x>0 for x in res[-5:])<=1
    f['early_season']=k[0]<'2026-11-01'
    f['next_vs_good']=False
    return f
def strength(t,d): return np.mean([(GM[g][0]-GM[g][1])*(1 if g[1]==t else -1) for g in games_of[t] if g[0]<d] or [0])
out=[]
meet={}
for k in order:
    d,h,a=k; m=GM[k][0]-GM[k][1]
    for src,c in (('market',LN[k][0] if k in LN else None),('ratings',0.8*pred[k] if k in pred else None)):
        if c is None or abs(c)<1: continue
        fav,dog=(h,a) if c>0 else (a,h); sg=1 if dog==h else -1
        F={}; fd,ff=ctx(dog,k),ctx(fav,k)
        for n,v in fd.items(): F['dog '+n]=v
        for n,v in ff.items(): F['fav '+n]=v
        F['dog at home']=dog==h; F['division game']=DIV[h]==DIV[a]; F['East vs West']=(DIV[h] in EAST)!=(DIV[a] in EAST)
        F['altitude dog home (DEN/UTA)']=dog==h and h in ('DEN','UTA'); F['big line 10+']=abs(c)>=10; F['small line <4']=abs(c)<4
        p=meet.get(frozenset((h,a))); F['revenge dog']=p==fav; F['revenge fav']=p==dog
        F['fav overrated (strength << line)']=strength(fav,d)-strength(dog,d) < abs(c)-6
        out.append(dict(src=src,F=F,upset=sg*m>0,exp=norm.cdf(-abs(c)/12.5 if src=='market' else -abs(c)/14.3),res=sg*(m-c)))
    meet[frozenset((h,a))]=h if m>0 else a
names=list(out[0]['F'])
print(f"{'factor':34}{'MARKET n':>9}{'upsets':>9}{'line said':>10}{'dog vs line':>13}{'t':>6} || RATINGS n, upsets vs said, t")
res=[]
for nm in names:
    line=[]
    for src in ('market','ratings'):
        S=[o for o in out if o['src']==src and o['F'][nm]]
        if len(S)<5: line.append(None); continue
        r=np.array([o['res'] for o in S]); t=r.mean()/(r.std(ddof=1)/np.sqrt(len(r)))
        line.append((len(S),np.mean([o['upset'] for o in S]),np.mean([o['exp'] for o in S]),r.mean(),t))
    res.append((nm,line))
for nm,(mk,rt) in sorted(res,key=lambda x:-(abs(x[1][0][4]) if x[1][0] else 0)):
    a=f"{mk[0]:9}{mk[1]:9.0%}{mk[2]:10.0%}{mk[3]:+13.1f}{mk[4]:+6.1f}" if mk else f"{'too few':>47}"
    b=f"{rt[0]:4} {rt[1]:.0%} vs {rt[2]:.0%} t={rt[4]:+.1f}" if rt else "too few"
    print(f"{nm:34}{a} || {b}")
print(f"\n{len(names)} factors tested -> by luck alone expect ~{len(names)*0.05:.1f} with |t|>=2 per column")
