exec(open('rating.py').read().split("res={}")[0].replace("lines_2026_27.csv","lines_full.csv"))
from scipy.stats import binomtest
out=[]
for d in dates:
    past=[r for r in R if r['date']<d]
    if len(past)<100: continue
    b=fit(past,10,0.98,d)
    for r in [r for r in R if r['date']==d]:
        ph,pa=pred(b,r['home'],r['away']); k=(d,r['home'],r['away'])
        if k in LN: out.append((int(r['home_pts'])+int(r['away_pts']),ph+pa,LN[k][1],int(r['home_pts'])-int(r['away_pts']),ph-pa,LN[k][0]))
o=np.array(out); T,P,M,mm,pm,ml=o.T
print("games",len(o))
print(f"totals miss: ours {np.std(T-P):.2f}  market {np.std(T-M):.2f}")
for w in [.25,.5]: print(" blend",w,np.std(T-(M+w*(P-M))).round(2))
d=P-M
for t in [2,4,6,8]:
    s=np.abs(d)>=t; win=np.sum(np.sign(d[s])==np.sign(T[s]-M[s])); n=np.sum(s&(T!=M))
    print(f" disagree {t}+: {win}-{n-win}  p={binomtest(win,n,.5,alternative='greater').pvalue:.3f}")
print(f"margins miss: ours {np.std(mm-pm):.2f} market {np.std(mm-ml):.2f}")
