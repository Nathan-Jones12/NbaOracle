exec(open('../data/steals.py').read().split("for drop in")[0])
import collections
M=mixture(.2,1_800_000); c=M[0]*144+M[1]*12+M[2]; P=np.bincount(c,minlength=1728)/M.shape[1]
order=np.argsort(-P); top=order[:200]
S=[(0,int(x//144),1,int(x//12%12),2,int(x%12)) for x in top]
T=mixture(.2,600_000); T0=mixture(0,600_000)
print(f"200 slips: chance of a hit {kit.grade(T,S):.1%} (if steals effect fake {kit.grade(T0,S):.1%}) | each slip 1 in {1/P[top[0]]:.0f} to 1 in {1/P[top[-1]]:.0f}")
print(f"avg payout per hit at 10c (site ~37% of fair): ~${np.mean(0.37*0.10/P[top]):.2f} (range ${0.37*0.10/P[top[0]]:.2f}-${0.37*0.10/P[top[-1]]:.2f}); avg payback per night ${sum(P[top]*0.37*0.10/P[top]):.2f}")
lab=kit.labels(SL)
grp=collections.OrderedDict()
for s in S: grp.setdefault((lab[0][s[1]],lab[1][s[3]]),[]).append(lab[2][s[5]])
bo=lambda b:[ 'UTA 26+','UTA 21-25','UTA 16-20','UTA 11-15','UTA 6-10','UTA 1-5','POR 1-5','POR 6-10','POR 11-15','POR 16-20','POR 21-25','POR 26+'].index(b)
mo={'MIA':0,'WAS':1}
keys=sorted(grp,key=lambda k:(mo[k[0].split()[0]],int(k[0].split()[1].split('-')[0].rstrip('+')),k[1]))
n=0
for k in keys:
    v=sorted(grp[k],key=bo); n+=len(v); print(f"{k[0]} · {k[1]} → {', '.join(v)}  [{len(v)}]")
print("total",n)
import csv
w=csv.writer(open('tonight_200.csv','w')); w.writerow(['#','Leg 1','Leg 2','Leg 3','Model odds (1 in)'])
for i,s in enumerate(S,1): w.writerow([i,lab[0][s[1]],lab[1][s[3]],lab[2][s[5]],int(round(1/P[top[i-1]]))])
pickle.dump(S,open('p200.pkl','wb'))
