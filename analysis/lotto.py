import numpy as np, itertools
rng=np.random.default_rng(2); n=1_000_000
def game(center,fav_home,q=.25,push=.3,g=None):
    m=g.normal(center,13,n); m=np.where(m==0,0.1,m)
    cl=(np.abs(m)<=3)&(g.random(n)<push); m[cl]=np.sign(m[cl])*g.uniform(3.5,5.5,cl.sum())
    fs=1 if fav_home else -1; h=(m*fs>=16)&(g.random(n)<q); m[h]=fs*g.uniform(9,15.99,h.sum()); return m
POR=game(6.5,True,g=rng); MIA=game(10.5,True,g=rng); CHI=game(-5,False,q=0,g=rng)
r2=np.random.default_rng(9)
PORk=game(10.5,True,g=r2); MIAk=game(10.5,True,g=r2); CHIk=game(-3.5,False,q=0,g=r2)
dec=lambda a:1+(100/abs(a) if a<0 else a/100)
L={}
def add(nm,w,d,g): L[nm]=(w,d,g)
add('UTA ML',POR<0,dec(325),'P'); add('UTA -1.5',POR<-1.5,dec(340),'P'); add('UTA +4.5',POR<4.5,dec(180),'P'); add('UTA +10.5',POR<10.5,dec(-110),'P')
add('WAS ML',MIA<0,dec(360),'M'); add('WAS +10.5',MIA<10.5,dec(-112),'M'); add('MIA -10.5',MIA>10.5,dec(-112),'M')
add('CLE ML',CHI<0,dec(-167),'C'); add('CLE -3.5',CHI<-3.5,dec(-115),'C'); add('CHI ML',CHI>0,dec(140),'C'); add('CHI +3.5',CHI>-3.5,dec(-107),'C')
B=[(0.5,5.5,'1-5'),(5.5,10.5,'6-10'),(10.5,15.5,'11-15'),(15.5,20.5,'16-20'),(20.5,99,'21+')]
for M,K,h,a,gk in [(POR,PORk,'POR','UTA','P'),(MIA,MIAk,'MIA','WAS','M'),(CHI,CHIk,'CHI','CLE','C')]:
    for t,s in [(h,1),(a,-1)]:
        for lo,hi,b in B:
            w=(s*M>lo)&(s*M<hi); pk=np.mean((s*K>lo)&(s*K<hi))
            if pk>.02: add(f'{t} by {b} (margin)',w,0.74/pk,gk)
out=[]
names=list(L)
for r in (2,3):
    for combo in itertools.combinations(names,r):
        if len({L[c][2] for c in combo})<r: continue
        w=np.ones(n,bool); d=1.0
        for c in combo: w&=L[c][0]; d*=L[c][1]
        p=w.mean(); mixed=any('margin' in c for c in combo) and any('margin' not in c for c in combo)
        allm=all('margin' in c for c in combo)
        if d>=20: out.append((p*d-1,p,d,combo,mixed,allm))
out.sort(key=lambda x:-x[0])
for kind in ['nomargin','mixed','allmargin']:
    print('==',kind)
    sel=[o for o in out if (kind=='mixed')==o[4] and (kind=='allmargin')==o[5]]
    for v,p,d,c,_,_ in sel[:12]: print(f"{v:+.2f} {p:5.2%} {d:7.1f}x  {' + '.join(c)}")
import pickle; pickle.dump({k:(v[0],v[1]) for k,v in L.items()},open('/tmp/L.pkl','wb'))
T=[['UTA ML','WAS ML','CLE -3.5'],['UTA -1.5','WAS ML','CLE -3.5'],['UTA -1.5','WAS ML','CLE ML'],['UTA +4.5','WAS ML','CLE -3.5'],['UTA ML','WAS ML','CHI +3.5'],
   ['CLE -3.5','UTA by 11-15 (margin)'],['WAS +10.5','CLE -3.5','UTA by 11-15 (margin)'],['CLE -3.5','UTA by 6-10 (margin)'],['UTA ML','WAS +10.5','CLE by 21+ (margin)']]
ret=np.zeros(n)
for c in T:
    w=np.ones(n,bool); d=1.0
    for x in c: w&=L[x][0]; d*=L[x][1]
    ret+=w*d; print(f"{w.mean():5.2%} {d:6.1f} {w.mean()*d-1:+.2f} {' + '.join(c)}")
print(f"any {np.mean(ret>0):.1%} ahead {np.mean(ret>9):.1%} avg {ret.mean():.2f}")
