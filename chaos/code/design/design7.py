# float design of curved-edge h-sets for P^K at slope g: iso-theta leaves through C(a), C(b)
import numpy as np, sys, json
from scipy.optimize import brentq
sys.path.insert(0,'../rig'); import fnum
from multiprocessing import Pool
g=float(sys.argv[1]); K=int(sys.argv[2]); SIG=float(sys.argv[3]); out=sys.argv[4]
ivs=[tuple(map(float,a.split(','))) for a in sys.argv[5:]]
import os; GF=os.environ.get('GFIT','../gfit_0.019.npy'); c5=np.load(GF)
def Pk(x):
    for _ in range(K):
        x,_=fnum.stride(x,g)
        if not np.isfinite(x).all(): return x
    return x
def stabslope(u):
    x=np.array([u,np.polyval(c5,u)]); e=1e-7
    J=np.column_stack([(Pk(x+e*d)-Pk(x-e*d))/(2*e) for d in np.eye(2)])
    U,S,Vt=np.linalg.svd(J); v=Vt[1]; return v[1]/v[0]
def wsec(args):
    a,m,z0,s=args; th=a+s; y0=np.polyval(c5,a)+s*m
    f=lambda y: Pk(np.array([th,y]))[0]-z0
    for w in (1e-6,1e-5,1e-4,3e-4,1e-3):
        try: return brentq(f,y0-w,y0+w,xtol=1e-16,rtol=1e-15)
        except ValueError: pass
    return np.nan
pool=Pool(4); res=[]
def leaf(u):
    m=stabslope(u); z0=Pk(np.array([u,np.polyval(c5,u)]))[0]
    s=SIG*np.cos(np.linspace(np.pi,0,25))
    ys=np.array(pool.map(wsec,[(u,m,z0,si) for si in s]))
    if not np.isfinite(ys).all(): return None
    p=np.polyfit(s,ys,6); r=ys-np.polyval(p,s)
    if abs(r).max()>1e-9: return None
    return m,z0,p,r,s
for (a,b) in ivs:
    d={}; ok=True
    for nm,u0,dirn in (('a',a,1),('b',b,-1)):
        for k in range(5):
            u=round(u0+dirn*k*2e-5,6); L=leaf(u)
            if L: break
        if not L: ok=False; print("leaf failed near",u0); break
        m,z0,p,r,s=L
        print("%s=%.5f Z=%.6f m=%.4f fit resid %.1e  offsets(-S,+S) %.2e %.2e"%(nm,u,z0,m,abs(r).max(),
              np.polyval(p,-SIG)-np.polyval(c5,u-SIG),np.polyval(p,SIG)-np.polyval(c5,u+SIG)))
        d[nm]=dict(u=u,Z=z0,m=m,p=list(p))
    if ok: res.append(dict(lo=d['a']['u'],hi=d['b']['u'],sig=SIG,ea=d['a'],eb=d['b']))
json.dump(dict(g=g,K=K,gfit=os.path.abspath(GF),sets=res),open(out,'w'),indent=1)
