exec(open('rating.py').read().split("res={}")[0])
import pickle; res=pickle.load(open('rating_res.pkl','rb')); out=res[(10,0.98)]
ln=[o for o in out if o[4] and o[4][1]]
Tl=np.array([o[0]+o[1] for o in ln]); Pl=np.array([o[2]+o[3] for o in ln]); Ml=np.array([o[4][1] for o in ln])
for w in [0,.25,.5,.75]: print("blend",w,np.std(Tl-(Ml+w*(Pl-Ml))).round(2))
d=Pl-Ml
for t in [2,4,6]:
    s=np.abs(d)>=t; o=np.sign(d[s])==np.sign(Tl[s]-Ml[s]); print(f"disagree {t}+: {s.sum()} games, ours right {o.sum()}-{s.sum()-o.sum()}")
b=fit(R,10,0.98,'2026-12-03')
for h,a,mk in [('MIA','WAS',231.5),('CHI','CLE',238.5),('POR','UTA',224.5)]:
    ph,pa=pred(b,h,a); print(f"{a}@{h}: ours {pa:.0f}-{ph:.0f} total {ph+pa:.1f} vs book {mk} | margin {h} {ph-pa:+.1f}")
