import numpy as np, cgn, sys, warnings
warnings.filterwarnings('ignore')
g1=0.07663563157561344
x1=np.array([-0.2319375692936433,0.3681229850002026,0.04824035304277217])
for dg in [3e-4,1e-4,3e-5,1e-5,3e-6,1e-6]:
    g=g1+dg
    xf,_=cgn.fix(x1,g,1)
    J=cgn.jac(xf,g,1); w,V=np.linalg.eig(J); v=np.real(V[:,np.argmin(np.real(w))]); v/=np.linalg.norm(v)
    amp=np.sqrt(dg/22.0)*3
    x2,ier=cgn.fix(xf+amp*v,g,2)
    d=np.linalg.norm(x2-cgn.P(x2,g)[0])
    print(dg,ier,d, np.round(np.linalg.eigvals(cgn.jac(x2,g,2)),6))
    np.save('p2_%g.npy'%dg,x2)
