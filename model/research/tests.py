import numpy as np, collections, json, datetime as dt
exec(open('profile.py').read().split("import json")[0].replace("print(","(lambda *a,**k:None)("))
basic={}
for l in """LAL,16.4,10.6,5.8,48.6,36.6,41.3
SAS,12.8,8.2,6.6,46.5,33.7,48.0
PHI,11.9,7.9,4.3,46.7,34.9,42.2
HOU,14.6,7.3,5.5,48.7,38.0,45.3
MIN,16.3,9.0,5.3,48.0,37.5,47.0
MEM,16.1,7.3,4.8,48.0,39.0,45.5
ATL,15.1,10.5,3.8,44.9,34.2,45.7
BOS,14.4,8.5,4.5,44.2,35.7,45.2
NYK,14.8,7.1,4.5,44.1,36.9,46.9
POR,16.3,7.2,5.4,46.3,36.4,45.1
DAL,15.6,9.2,5.2,46.1,34.6,43.2
DEN,13.7,8.8,4.5,49.0,35.3,41.9
MIA,14.4,8.0,5.8,47.7,35.4,42.6
OKC,12.8,7.9,5.2,46.4,35.2,45.6
DET,14.2,9.3,5.8,46.6,36.9,43.1
CLE,13.9,7.4,5.3,47.4,36.6,45.5
GSW,16.8,8.5,5.4,44.4,36.1,44.1
PHX,14.1,8.1,4.0,47.5,36.7,40.9
ORL,15.8,7.6,4.2,45.5,35.4,42.4
WAS,14.7,7.5,5.6,46.0,33.6,42.7
IND,13.9,7.3,4.7,46.9,33.3,42.7
TOR,13.5,9.5,4.5,45.7,33.8,40.8
NOP,15.8,9.6,4.7,45.5,33.7,42.8
CHI,16.7,8.3,5.4,45.6,33.4,43.6
LAC,17.2,9.1,4.6,46.0,38.1,39.5
CHA,18.8,7.1,4.6,40.4,31.8,46.5
BKN,17.7,8.3,4.6,45.3,36.8,40.6
UTA,17.1,7.0,5.4,44.7,34.3,45.1
MIL,16.4,7.1,4.8,43.7,35.1,44.7
SAC,17.1,7.3,3.5,45.5,33.8,41.0""".split('\n'):
    t,tov,stl,blk,fg,tp,reb=l.split(','); basic[t]=dict(TOV=float(tov),STL=float(stl),BLK=float(blk),FG=float(fg),TP=float(tp),REB=float(reb))
avg={k:np.mean([b[k] for b in basic.values()]) for k in basic['LAL']}
# per-game residual + features
rows=[]
lastplay=collections.defaultdict(set)
for (d,h,a),_ in G: lastplay[h].add(d); lastplay[a].add(d)
def b2b(t,d):
    prev=(dt.date.fromisoformat(d)-dt.timedelta(days=1)).isoformat()
    return prev in lastplay[t]
for (d,h,a),(hp,ap) in G:
    exp=hca+R[ix[h]]-R[ix[a]]; r=(hp-ap)-exp
    bh,ba=basic[h],basic[a]
    tovx=((ba['TOV']-avg['TOV'])*(bh['STL']-avg['STL'])-(bh['TOV']-avg['TOV'])*(ba['STL']-avg['STL']))
    blkx=((bh['BLK']-avg['BLK'])*(avg['FG']-ba['FG'])-(ba['BLK']-avg['BLK'])*(avg['FG']-bh['FG']))
    tot=2*mu+O[ix[h]]+O[ix[a]]-D[ix[h]]-D[ix[a]]
    rows.append((r,tovx,blkx,tot,int(b2b(h,d))-int(b2b(a,d)),d,h,a,exp,hp-ap))
r=np.array([x[0] for x in rows])
def corr(f,name):
    f=np.array(f,float); c=np.corrcoef(f,r)[0,1]; n=len(r)
    print(f"  {name}: correlation {c:+.2f}  (noise level about ±{2/np.sqrt(n):.2f})")
print(f"TESTS on {len(rows)} games")
corr([x[1] for x in rows],"turnover-vs-steals mismatch -> margin")
corr([x[2] for x in rows],"blocks-vs-poor-shooting mismatch -> margin")
bb=[x[4] for x in rows]; corr(bb,"back-to-back (home tired minus away tired)")
idx=[i for i,x in enumerate(rows) if x[4]!=0]
eff=np.mean([rows[i][0]*(-rows[i][4]) for i in idx])
print(f"    -> rested team beat expectation by {eff:+.1f} pts on avg in {len(idx)} b2b-mismatch games")
tot=np.array([x[3] for x in rows]); 
print(f"  high-scoring matchups -> bigger swings? corr(expected total, |surprise|) = {np.corrcoef(tot,np.abs(r))[0,1]:+.2f}")
# lopsided matchups -> bigger swings?
gap=np.abs([x[8] for x in rows]); print(f"  lopsided matchups -> bigger swings? corr(|expected margin|, |surprise|) = {np.corrcoef(gap,np.abs(r))[0,1]:+.2f}")
# persistence tests (odd vs even games per team)
res2=collections.defaultdict(list); bully=collections.defaultdict(lambda:[[],[]])
for (d,h,a),(hp,ap) in G:
    m=hp-ap; e=hca+R[ix[h]]-R[ix[a]]
    for t,o,mm,ee in ((h,a,m,e),(a,h,-m,-e)): res2[t].append((mm-ee,tier[o]))
v1=[];v2=[];b1=[];b2=[]
for t,l in res2.items():
    if len(l)<14: continue
    odd=l[0::2]; even=l[1::2]
    v1.append(np.std([x for x,_ in odd])); v2.append(np.std([x for x,_ in even]))
    def bs(z):
        top=[x for x,k in z if k==0]; bot=[x for x,k in z if k==2]
        return (np.mean(bot)-np.mean(top)) if top and bot else np.nan
    b1.append(bs(odd)); b2.append(bs(even))
b1=np.array(b1);b2=np.array(b2); ok=~np.isnan(b1)&~np.isnan(b2)
print(f"\nPERSISTENCE (does it repeat from one half of games to the other?)")
print(f"  volatility (some teams always swingy?): corr {np.corrcoef(v1,v2)[0,1]:+.2f} over {len(v1)} teams")
print(f"  'bully factor' (beats bad teams by extra, loses to good by extra): corr {np.corrcoef(b1[ok],b2[ok])[0,1]:+.2f} over {ok.sum()} teams")
