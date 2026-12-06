import numpy as np, branch4 as B, sys
from fractions import Fraction
w=list(np.load('s4_0.0021.npy')); a=(w[0]-w[6])/2
w,v,res=B.newton(w,a,3)
targets=[1.95e-3,1.8e-3,float(Fraction(open('/tmp/c05end').read()))]
for t in targets:
    while a>t*1.0000001:
        an=max(t,a-5e-5); w=list(np.array(w)+v*(an-a)); a=an
        w,v,res=B.newton(w,a,3)
    np.save('s4_%g.npy'%t,np.array(w)); print(t,res)
