# Z_K(u), K-step stable slope mismatch and singular values along the attractor fit
import numpy as np, sys
sys.path.insert(0,'../rig'); import fnum
from multiprocessing import Pool
gs=sys.argv[1]; g=float(gs); KM=int(sys.argv[2]); n=int(sys.argv[3])
c=np.load('gfit_%s.npy'%gs); dc=np.polyder(c)
def one(u):
    x0=np.array([u,np.polyval(c,u)]); e=2e-7
    pts=[x0]+[x0+s*e*d for d in np.eye(2) for s in (1,-1)]
    out=[]
    for K in range(1,KM+1):
        pts=[fnum.stride(p,g)[0] for p in pts]
        if not all(np.isfinite(p).all() for p in pts): out+= [np.nan]*4; continue
        J=np.column_stack([(pts[1]-pts[2])/(2*e),(pts[3]-pts[4])/(2*e)])
        U,S,Vt=np.linalg.svd(J); v=Vt[1]
        out+=[pts[0][0], v[1]/v[0]-np.polyval(dc,u), S[0], S[1]]
    return out
if __name__=='__main__':
    U=np.linspace(0.2385,0.2625,n)
    R=np.array(Pool(4).map(one,U))
    np.save('scanD_%s.npy'%gs,np.column_stack([U,R]))
