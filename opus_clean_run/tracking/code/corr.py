# resolve offset lines (clip O t dx dy, in review-tile pixels relative to tile centre) to absolute, then write json control files
import numpy as np,json,re
out=[];cache={}
def ctr(c):
    if c not in cache:
        r=np.load(f'ref/{c}.npz')['raw'];ok=np.isfinite(r[:,0]);T=np.arange(len(r));cache[c]=np.c_[[np.interp(T,T[ok],r[ok,k]) for k in(0,1)]].T
    return cache[c]
for l in open('corr.txt'):
    p=l.split()
    if len(p)>1 and p[1]=='O':
        t=int(p[2]);x,y=ctr(p[0])[t]+np.array([float(p[3]),float(p[4])])*64/90
        l=f'{p[0]} M {t} {x:.1f} {y:.1f}\n'
    out.append(l)
open('corr.txt','w').writelines(out)
J={k:{} for k in'DMNBR'}
for l in out:
    p=l.split()
    if l[0]=='#' or len(p)<3:continue
    if p[1]=='M':J['M'].setdefault(p[0],[]).append([int(p[2]),float(p[3]),float(p[4])])
    else:
        a,b=(p[2].split('-')+[p[2]])[:2];J[p[1]].setdefault(p[0],[]).append([int(a),int(b)]+[float(v) for v in p[3:]])
for c,v in J['B'].items():J['D'].setdefault(c,[]).extend(v);J['N'].setdefault(c,[]).extend(v)
for k,f in dict(D='drop',M='manual',N='nowalk',B='blank',R='reject').items():json.dump(J[k],open(f+'.json','w'))
