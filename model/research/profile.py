import numpy as np, collections
games={}; logs=collections.defaultdict(list); team=None
for line in open('logs.txt'):
    line=line.strip()
    if not line: continue
    if line.startswith('#'): team=line[1:]; continue
    d,opp,ha,tp,op=line.split(','); tp,op=int(tp),int(op)
    home,away=(team,opp) if ha.lower()=='home' else (opp,team)
    hp,ap=(tp,op) if ha.lower()=='home' else (op,tp)
    games[(d,home,away)]=(hp,ap)
G=sorted(games.items())
teams=sorted({t for (_,h,a) in games for t in (h,a)})
ix={t:i for i,t in enumerate(teams)}; T=len(teams)
def fit(gl,lam=3.0):
    # points model: pts = mu + O_off - D_def +/- hca/2  ; margin model derived
    rows=[];y=[]
    for (d,h,a),(hp,ap) in gl:
        r=np.zeros(2*T+2); r[0]=1; r[1]=0.5; r[2+ix[h]]=1; r[2+T+ix[a]]=-1; rows.append(r); y.append(hp)
        r=np.zeros(2*T+2); r[0]=1; r[1]=-0.5; r[2+ix[a]]=1; r[2+T+ix[h]]=-1; rows.append(r); y.append(ap)
    X=np.array(rows); y=np.array(y,float)
    P=np.eye(2*T+2)*lam; P[0,0]=P[1,1]=0
    b=np.linalg.solve(X.T@X+P,X.T@y)
    return b[0],b[1],b[2:2+T],b[2+T:]
mu,hca,O,D=fit(G)
R=O+D  # net strength
print(f"league avg pts {mu:.1f}, home edge {hca:.1f}")
# residuals per team
res=collections.defaultdict(list); close=collections.Counter(); blow=collections.Counter(); cnt=collections.Counter()
vs_tier=collections.defaultdict(lambda: collections.defaultdict(list))
order=np.argsort(-R); tier={teams[i]:(0 if r<10 else 1 if r<20 else 2) for r,i in enumerate(order)}
for (d,h,a),(hp,ap) in G:
    m=hp-ap; exp=hca+R[ix[h]]-R[ix[a]]
    for t,o,mm,e in ((h,a,m,exp),(a,h,-m,-exp)):
        res[t].append(mm-e); cnt[t]+=1
        close[t]+= abs(mm)<=10; blow[t]+= abs(mm)>=16
        vs_tier[t][tier[o]].append(mm)
import json
prof={}
print(f"\n{'TM':4}{'Net':>6}{'Off':>6}{'Def':>6}{'Vol':>6}{'Close%':>8}{'Blow%':>7}  vsTop  vsMid  vsBot (n)")
for i in order:
    t=teams[i]
    if cnt[t]<12: continue
    v=np.std(res[t]); 
    vt=[f"{np.mean(vs_tier[t][k]):+5.1f}({len(vs_tier[t][k])})" if vs_tier[t][k] else "  -  " for k in (0,1,2)]
    print(f"{t:4}{R[i]:+6.1f}{O[i]:+6.1f}{D[i]:+6.1f}{v:6.1f}{close[t]/cnt[t]:8.0%}{blow[t]/cnt[t]:7.0%}  "+"  ".join(vt))
    prof[t]=dict(R=R[i],O=O[i],D=D[i],vol=v,close=close[t]/cnt[t],blow=blow[t]/cnt[t],
                 vt={k:(float(np.mean(vs_tier[t][k])) if vs_tier[t][k] else None) for k in (0,1,2)},n=cnt[t],tier=tier[t])
json.dump(dict(mu=mu,hca=hca,prof=prof),open('prof.json','w'))
allres=[x for t in res for x in res[t]]
print(f"\nleague residual SD (game-to-game randomness beyond team strength): {np.std(allres):.1f}")
