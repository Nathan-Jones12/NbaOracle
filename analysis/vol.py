exec(open('../data/common.py').read())
import pickle, collections
from scipy.stats import pearsonr, norm
rows=pickle.load(open('rows.pkl','rb'))
G=[]
for r in rows:
    exp_=r['line'] if r['line'] is not None else 0.8*r['pred']+0.6   # market where we have it, shrunk ratings otherwise
    G.append(dict(k=r['k'],res=r['m']-exp_,exp=exp_,src='line' if r['line'] is not None else 'rat',fh=r['fh'],fa=r['fa']))
sd_all=np.std([g['res'] for g in G]); print(f"{len(G)} games, overall miss sd {sd_all:.1f}")
team=collections.defaultdict(list)
for g in G:
    team[g['k'][1]].append(g['res']); team[g['k'][2]].append(-g['res'])
# 1) persistence: odd vs even games
a=[];b=[]
for t,v in team.items(): v=np.array(v); a.append(np.std(v[0::2])); b.append(np.std(v[1::2]))
r,p=pearsonr(a,b); print(f"1) team chaos persistent? odd-vs-even game sd correlation across 30 teams r={r:+.2f} (p={p:.2f})")
a=[];b=[]
for t,v in team.items(): v=np.array(v); h=len(v)//2; a.append(np.std(v[:h])); b.append(np.std(v[h:]))
r2,p2=pearsonr(a,b); print(f"   first-half vs second-half: r={r2:+.2f} (p={p2:.2f})")
# 2) out-of-sample: predict later games' |miss| with team chaos from earlier games
order=sorted(G,key=lambda g:g['k']); seen=collections.defaultdict(list); X=[];Y=[]
for g in order:
    h,a_=g['k'][1],g['k'][2]
    if len(seen[h])>=6 and len(seen[a_])>=6: X.append(np.sqrt((np.var(seen[h])+np.var(seen[a_]))/2)); Y.append(abs(g['res']))
    seen[h].append(g['res']); seen[a_].append(-g['res'])
X,Y=np.array(X),np.array(Y); r3,p3=pearsonr(X,Y); hi=X>np.median(X)
print(f"2) using earlier games to predict later chaos (n={len(X)}): r={r3:+.2f} (p={p3:.2f}); avg miss in 'chaotic-team' games {Y[hi].mean():.1f} vs 'calm-team' games {Y[~hi].mean():.1f}")
# 3) game-level things that might make games wilder or tighter
def test(nm,f):
    x=np.array([f(g) for g in G],float); y=np.array([abs(g['res']) for g in G]); s=~np.isnan(x)
    if x[s].std()==0: return
    rr,pp=pearsonr(x[s],y[s]); print(f"   {nm:34} r={rr:+.2f} p={pp:.2f}")
print("3) game factors vs size of the miss:")
test("size of expected margin",lambda g:abs(g['exp']))
test("either team on back-to-back",lambda g:float(g['fh']['b2b'] or g['fa']['b2b']))
test("pace (avg recent totals)",lambda g:(g['fh']['pace']+g['fa']['pace'])/2)
test("rest gap",lambda g:abs(g['fh']['rest']-g['fa']['rest']))
test("form gap (last 5)",lambda g:abs(g['fh']['form5']-g['fa']['form5']))
# 4) tonight's teams
print("4) tonight's teams (miss = actual margin minus expectation, from that team's view):")
for t in ['MIA','WAS','CHI','CLE','POR','UTA']:
    v=np.array(team[t]); print(f"   {t}: n={len(v)} sd {v.std():.1f} | within 5 of expectation {np.mean(np.abs(v)<=5):.0%} | off by 15+ {np.mean(np.abs(v)>=15):.0%} | avg {v.mean():+.1f}")
print(f"   (league: within 5 {np.mean([abs(g['res'])<=5 for g in G]):.0%}, off by 15+ {np.mean([abs(g['res'])>=15 for g in G]):.0%})")
# 5) honest check: are those team sds more spread out than pure luck would make them?
sds=np.array([np.std(v) for v in team.values()]); ns=np.array([len(v) for v in team.values()])
rng=np.random.default_rng(0); sim=[np.std([np.std(rng.normal(0,sd_all,n)) for n in ns]) for _ in range(2000)]
print(f"5) spread of team sds: real {sds.std():.2f} vs pure luck {np.mean(sim):.2f} (luck makes it this big {np.mean(np.array(sim)>=sds.std()):.0%} of the time)")
