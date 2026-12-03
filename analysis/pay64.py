exec(open('../data/steals.py').read().split("for drop in")[0])
M=mixture(.2,1_500_000); c=M[0]*144+M[1]*12+M[2]; P=np.bincount(c,minlength=1728)/M.shape[1]
S=pickle.load(open('final39.pkl','rb')); key=lambda s:s[1]*144+s[3]*12+s[5]
for nm,ps,cost in (('best 64',np.sort(P)[::-1][:64],32.0),('your 39',np.array([P[key(s)] for s in S]),19.5)):
    pay=0.5*0.37/ps   # site paid ~37% of fair on your two hits
    prof=pay>cost
    print(f"{nm}: hit chance {ps.sum():.1%} | a hit pays ${pay.min():.0f}-${pay.max():.0f} | chance hit AND profit {ps[prof].sum():.1%} | hit but still down {ps[~prof].sum():.1%} | avg back per night ${(ps*pay).sum():.2f} of ${cost:.2f}")
