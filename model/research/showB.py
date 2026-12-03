exec(open('upsim.py').read().split("res={}")[0].replace("print(","(lambda *a,**k:None)("))
import pickle; res=pickle.load(open('upres.pkl','rb'))
out=res['C) force 3 upset slips (top-5 upset games)']
for n,(i,a,j,b,k,c) in enumerate(out,1):
    p=((OL[i]==a)&(OL[j]==b)&(OL[k]==c)).mean()
    tag=' 🐶' if any(o in dogb[g] for g,o in [(i,a),(j,b),(k,c)]) else ''
    print(f"| {n}{tag} | {lab[i][a]} | {lab[j][b]} | {lab[k][c]} | 1 in {1/p:.0f} |")
