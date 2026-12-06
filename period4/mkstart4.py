import numpy as np, branch4 as B
w=list(np.load('w4_2.48e-03.npy')); a=(w[0]-w[6])/2
w,v,res=B.newton(w,a,3)
for t in [2.42e-3,2.3e-3,2.1e-3,1.6e-3]:
    while a>t*1.0000001:
        an=max(t,a-5e-5); w=list(np.array(w)+v*(an-a)); a=an
        w,v,res=B.newton(w,a,3)
    np.save('s4_%g.npy'%t,np.array(w)); print(t,res,w[12])
