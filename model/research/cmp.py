exec(open('opt2.py').read().split('print("===== CONSTRAINED')[0])
old="""DET 6-10,OKC 11-15,SAS 26+;DEN 6-10,DAL 1-5,NYK 6-10;DET 1-5,SAS 26+,LAL 6-10;SAS 26+,ATL 6-10,MIN 6-10;DEN 1-5,OKC 11-15,SAS 11-15;DEN 6-10,SAS 11-15,ATL 6-10;DET 6-10,OKC 6-10,MIN 1-5;BOS 11-15,SAS 11-15,MIN 6-10;SAS 16-20,LAL 6-10,ATL 6-10;BOS 11-15,SAS 16-20,ATL 1-5;OKC 11-15,PHX 6-10,MIN 1-5;DEN 6-10,BOS 26+,ATL 1-5;ORL 1-5,LAL 11-15,NYK 6-10;SAS 6-10,LAL 6-10,MIN 6-10;BOS 11-15,PHX 11-15,MIN 1-5;BOS 6-10,ATL 1-5,PHX 11-15;DEN 1-5,DAL 1-5,NYK 6-10;DET 6-10,DAL 1-5,NYK 11-15;DET 11-15,OKC 6-10,PHX 6-10;DET 1-5,LAL 11-15,PHX 6-10;DEN 1-5,NYK 11-15,PHX 11-15;BOS 6-10,ORL 1-5,NYK 11-15;ORL 1-5,NYK 1-5,IND 1-5;BOS 26+,LAL 11-15,LAC 1-5;BOS 6-10,DAL 6-10,LAC 1-5;PHI 1-5,DET 1-5,OKC 6-10;DEN 11-15,BOS 16-20,LAC 6-10;PHI 1-5,DET 11-15,LAL 1-5;DAL 6-10,OKC 16-20,IND 1-5;MEM 6-10,LAL 1-5,ATL 11-15"""
def code(l):
    for g in range(len(G)):
        if l in lab[g]: return g,lab[g].index(l)
cov=np.zeros(N,bool)
for s in old.split(';'):
    h=np.ones(N,bool)
    for l in s.split(','): g,o=code(l); h&=O[g]==o
    cov|=h
print("OLD slips under fixed model: P(>=1) =",cov.mean())
