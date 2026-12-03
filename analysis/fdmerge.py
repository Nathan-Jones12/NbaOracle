import csv, glob, collections
S={(r['date'],r['away'],r['home']):(int(r['away_pts']),int(r['home_pts'])) for r in csv.DictReader(open('../data/season_2026_27.csv'))}
OLD={(r['date'],r['away'],r['home']):r for r in csv.DictReader(open('../data/lines_2026_27.csv'))}
G=collections.defaultdict(set)
for f in sorted(glob.glob('fd/*.csv')):
    for l in open(f):
        p=l.strip().split(',')
        if len(p)!=7: continue
        d,a,h,ap,hp,sp,t=p; G[(d,a,h)].add((int(ap),int(hp),float(sp),float(t)))
good={};bad=[]
for k,v in G.items():
    v=[x for x in v if S.get(k)==(x[0],x[1])]
    if not v: bad.append((k,G[k],S.get(k))); continue
    sps={x[2] for x in v}; tots={x[3] for x in v}
    if len(sps)>1 or len(tots)>1:
        # resolve with old lines file if possible
        o=OLD.get(k)
        if o:
            want=-float(o['home_line']); v=[x for x in v if x[2]==want] or v
        print('conflict',k,sps,tots,'old',o and o['home_line'])
    good[k]=v[0]
print('verified games',len(good),'unverified',len(bad),'season games',len(S))
for b in bad: print('BAD',b)
# sign check vs old lines
agree=dis=0
for k,x in good.items():
    o=OLD.get(k)
    if o:
        if abs(-x[2]-float(o['home_line']))<=1.5: agree+=1
        else: dis+=1; print('line diff',k,'fd home_line',-x[2],'old',o['home_line'])
print('vs old lines: agree',agree,'disagree',dis)
miss=[k for k in S if k not in good and k[0]<='2026-12-02']
print('season games without fd line',len(miss))
with open('lines_fd.csv','w') as f:
    f.write('date,home,away,home_line,total\n')
    for (d,a,h),x in sorted(good.items()): f.write(f"{d},{h},{a},{-x[2]},{x[3]}\n")
