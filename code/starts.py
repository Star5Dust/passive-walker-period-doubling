import numpy as np
import branch2 as B
w=list(np.load('w_0165.npy')); a=(w[0]-w[3])/2
w,v,res=B.newton(w,a,4)
targets=[6.5e-3,4e-3,2e-3,1e-3,3e-4,1e-4,3e-5,1e-5,3e-6,1e-6]
for t in targets:
    while a>t*1.0000001:
        an=max(t,a*0.8); w=list(np.array(w)+v*(an-a)); a=an
        w,v,res=B.newton(w,a,3)
    np.save('ws_%g.npy'%t,np.array(w)); print(t,'res %.1e'%res,'gamma',repr(w[6]),'v_gamma',v[6], 'T',w[2],w[5])
