# thin two-set design for P^K around the layer curve (tl.py): set 0 on the increasing branch (flip), set 1 on the decreasing one
# usage: design4.py tl.json m w out.json [u_fold]
import numpy as np, sys, json, math
from scipy.optimize import brentq
sys.path.insert(0,'../rig'); import fnum
from multiprocessing import Pool
T=json.load(open(sys.argv[1])); m=float(sys.argv[2]); w=float(sys.argv[3]); out=sys.argv[4]
g=T['g']; K=T['K']; p=np.array(T['p']); SH=T['shift']; dp=np.polyder(p)
C=lambda t: np.polyval(p,t-SH); dC=lambda t: np.polyval(dp,t-SH)
D=np.load(sys.argv[1].replace('.json','.npy')); U=D[:,0]; Zs=D[:,1]
def Pk(x):
    for _ in range(K):
        x,_=fnum.stride(x,g)
        if not np.isfinite(x).all(): return x
    return x
Z=lambda u: Pk(np.array([u,C(u)]))[0]
def stab(u):
    x=np.array([u,C(u)]); e=2e-7
    J=np.column_stack([(Pk(x+e*d)-Pk(x-e*d))/(2*e) for d in np.eye(2)])
    v=np.linalg.svd(J)[2][1]; return v[1]/v[0]
Q=2.0**-18; QS=2.0**-17
rnd=lambda x: round(x/Q)*Q
def sig(u): return max(2, math.ceil(w/abs(stab(u)-dC(u))/QS))*QS
def wsec(args):
    a,ms,z0,s=args; th=a+s; y0=C(a)+s*ms
    f=lambda y: Pk(np.array([th,y]))[0]-z0
    for ww in (3e-7,1e-6,3e-6,1e-5,1e-4):
        try: return brentq(f,y0-ww,y0+ww,xtol=1e-17,rtol=1e-15)
        except ValueError: pass
    return np.nan
if __name__=='__main__':
    pool=Pool(4)
    iu=np.argmax(Zs); uf=U[iu]                      # fold (max of Z) separates the branches
    il=np.argmin(Zs[:iu]); ir=iu+np.argmin(Zs[iu:])
    # a0: Z(a0) = a0 - sig(a0) - m on the increasing branch (iterate)
    a0=brentq(lambda u: Z(u)-u, U[il]+1e-4, uf-1e-4)
    for _ in range(4):
        s0=sig(a0); a0=brentq(lambda u: Z(u)-(u-s0-m), U[il]+2e-5, uf-1e-4)
    a0=rnd(a0); s_a0=sig(a0); clo=Z(a0)
    b1=rnd(brentq(lambda u: Z(u)-clo, uf+1e-4, U[ir]-2e-5)); s_b1=sig(b1)
    chi=b1+s_b1+m
    b0=rnd(brentq(lambda u: Z(u)-chi, a0, uf)); a1=rnd(brentq(lambda u: Z(u)-chi, uf, b1))
    print("fold u=%.5f Zmax=%.5f  Zmin left %.5f right %.5f"%(uf,Zs[iu],Zs[il],Zs[ir]))
    print("c_lo=%.6f c_hi=%.6f  sets [%.6f,%.6f] [%.6f,%.6f]"%(clo,chi,a0,b0,a1,b1))
    sets=[]
    for (a,b,flip) in ((a0,b0,True),(a1,b1,False)):
        d={}
        for nm,u in (('a',a),('b',b)):
            ms=stab(u); z0=Z(u); sg=sig(u)
            s=sg*np.cos(np.linspace(np.pi,0,17))
            ys=np.array(pool.map(wsec,[(u,ms,z0,si) for si in s]))
            assert np.isfinite(ys).all(), "leaf failed at %r"%u
            q=np.polyfit(s/sg,ys,4); r=ys-np.polyval(q,s/sg)
            q=[q[k]/sg**(4-k) for k in range(5)]
            print("%s=%.6f Z=%.6f dm=%+.4f sig=%.3e fit resid %.1e offsets %+.2e %+.2e"%(nm,u,z0,ms-dC(u),sg,abs(r).max(),
                  np.polyval(q,-sg)-C(u-sg),np.polyval(q,sg)-C(u+sg)))
            d[nm]=dict(u=u,Z=z0,m=ms,p=list(q),sig=sg)
        sets.append(dict(lo=a,hi=b,sa=d['a']['sig'],sb=d['b']['sig'],flip=flip,ea=d['a'],eb=d['b']))
    json.dump(dict(g=g,K=K,gpoly=dict(p=list(p),shift=SH),sets=sets,m=m,w=w),open(out,'w'),indent=1)
