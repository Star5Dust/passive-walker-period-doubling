# finite-difference check of the hand-derived Jacobian of part1_4.build (sanity check, not part of the proof)
import numpy as np, part1_4 as P
from flint import arb, ctx
tms=[P.TM4(0,'p4/pc6_0.json','p4/pb6_0.json'),P.TM4(1,'p4/pc6_1.json','p4/pb6_1.json')]
for bmf in (0.0, 5e-9):
    Z,Zp,res=P.newton(tms,bmf)
    a1=float(np.sqrt(bmf))*(1+1e-9)
    z=np.zeros(24); bm=arb(bmf)
    G,J,_,_=P.evalG(tms,Z,z,None,bm,arb(0),a1)
    J0=np.array([[float(P.coef(J[i][j],0).mid()) for j in range(24)] for i in range(24)])
    FD=np.zeros((24,24))
    for j in range(24):
        h=1e-7*max(1,abs(Z[j]))
        Zp_=Z.copy(); Zp_[j]+=h; Zm=Z.copy(); Zm[j]-=h
        Gp,_,_,_=P.evalG(tms,Zp_,z,None,bm,arb(0),a1,withJ=False)
        Gm,_,_,_=P.evalG(tms,Zm,z,None,bm,arb(0),a1,withJ=False)
        FD[:,j]=[(float(P.coef(Gp[i],0).mid())-float(P.coef(Gm[i],0).mid()))/(2*h) for i in range(24)]
    err=np.abs(FD-J0)/(np.abs(J0)+1e-3*np.abs(J0).max(axis=1,keepdims=True)+1e-12)
    i,j=np.unravel_index(err.argmax(),err.shape)
    print('b',bmf,'max rel err',err.max(),'at',i,j,J0[i,j],FD[i,j])
