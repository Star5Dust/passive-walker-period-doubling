# Z(u) = theta-component of P^K(u, g(u)) and stable-direction mismatch D(u) on a grid; attractor fit at slope g
import numpy as np, sys
sys.path.insert(0,'../rig'); import fnum
from multiprocessing import Pool
g=float(sys.argv[1]); K=int(sys.argv[2]); u0,u1,n=float(sys.argv[3]),float(sys.argv[4]),int(sys.argv[5])
def attractor(g):
    x=np.load('../attL_0.019.npy')[-1]
    pts=[]
    for i in range(2600):
        x,_=fnum.stride(x,g)
        if i>=600: pts.append(x.copy())
    return np.array(pts)
def Pk(x):
    for _ in range(K):
        x,_=fnum.stride(x,g)
        if not np.isfinite(x).all(): return np.array([np.nan,np.nan])
    return x
if __name__=='__main__':
    pool=Pool(4)
    A=attractor(g); m=A[:,0]<0.2625; c=np.polyfit(A[m,0],A[m,1],5)
    r=A[m,1]-np.polyval(c,A[m,0]); print("gfit resid",abs(r).max())
    np.save('gfit_%s.npy'%sys.argv[1],c); np.save('att_%s.npy'%sys.argv[1],A)
    U=np.linspace(u0,u1,n); X=[np.array([u,np.polyval(c,u)]) for u in U]
    Z=np.array(pool.map(Pk,X))
    np.save('z_%s_%d.npy'%(sys.argv[1],K),np.column_stack([U,Z]))
