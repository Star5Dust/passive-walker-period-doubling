# float pre-check (general orientation): margins of P^K images of sampled boundary / middle curves
import json, sys, numpy as np
sys.path.insert(0,'../rig'); import fnum
from multiprocessing import Pool
from flint import arb
from geom import HSet
from hs7 import load_G
d=json.load(open(sys.argv[1])); K=d['K']; Hs=[HSet(load_G(d),s) for s in d['sets']]
fv=lambda f,t: float(f.v(arb(t)).mid())
def Pk(args):
    x,g=args
    for _ in range(K):
        x,_=fnum.stride(x,g)
        if not np.isfinite(x).all(): return x
    return x
def run(g,n=40,pool=None):
    pts=[];tags=[]
    for i,H in enumerate(Hs):
        for nm,(f,t0,t1) in H.curves().items():
            for u in np.linspace(t0,t1,n): pts.append((np.array([u,fv(f,u)]),g)); tags.append((i,nm))
    Y=pool.map(Pk,pts)
    tBL=min(H.tBL for H in Hs); tTR=max(H.tTR for H in Hs)
    mA=1e9; mU=1e9; mL=1e9; sides={}
    for (i,nm),y in zip(tags,Y):
        if not np.isfinite(y).all(): return None
        if nm in('Ea','Eb'):
            s='l' if y[0]<tBL else ('r' if y[0]>tTR else '?'); sides.setdefault((i,nm),set()).add(s)
            mA=min(mA, tBL-y[0] if s=='l' else y[0]-tTR)
        for M in Hs:
            if M.tBL<=y[0]<=M.tBR: mU=min(mU,fv(M.U,y[0])-M.sgn*y[1])
            if M.tTL<=y[0]<=M.tTR: mL=min(mL,M.sgn*y[1]-fv(M.L,y[0]))
    good=all(len(v)==1 and '?' not in v for v in sides.values()) and all(sides[(i,'Ea')]!=sides[(i,'Eb')] for i in range(len(Hs)))
    return good,mA,mU,mL
if __name__=='__main__':
    pool=Pool(4)
    for g in map(float,sys.argv[2:]):
        print(g, run(g,pool=pool), flush=True)
