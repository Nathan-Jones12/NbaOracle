exec(open('upsim.py').read().split("res={}")[0].replace("print(","(lambda *a,**k:None)("))
import pickle; res=pickle.load(open('upres.pkl','rb'))
def code(l):
    for g in range(len(G)):
        if l in lab[g]: return g,lab[g].index(l)
base=[[ (s[0],s[1]),(s[2],s[3]),(s[4],s[5])] for s in res['B) upset legs allowed, sim decides']]
def P(O,sl):
    m=np.zeros(N,bool)
    for s in sl:
        h=np.ones(N,bool)
        for g,o in s: h&=O[g]==o
        m|=h
    return m.mean()
new=[["PHI 1-5","LAL 6-10","ATL 6-10"],["MEM 6-10","SAS 26+","MIN 6-10"],["LAC 6-10","DET 6-10","PHX 6-10"]]
for s in new:
    c=[code(l) for l in s]; h=np.ones(N,bool)
    for g,o in c: h&=OL[g]==o
    print(s, f"1 in {1/h.mean():.0f}")
sw=base[:27]+[[code(l) for l in s] for s in new]
print(f"mixed set: logic {P(OL,base):.1%} market {P(OM,base):.1%}")
print(f"swap last 3 for real upsets: logic {P(OL,sw):.1%} market {P(OM,sw):.1%}")
