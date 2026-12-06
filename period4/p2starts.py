import numpy as np, orbit
z=list(np.load('p2_0165.npy'))
for g in np.linspace(0.0165,0.01509,30):
    z,dz,res,A=orbit.newton(z,g,3)
    if abs(g-0.0158)<3e-5: np.save('p2_s0158.npy',np.array(z)); print('saved 0.0158 at',g)
print('at',g,'res',res,'z',z, 'q-',float(A['q']['q_minus'].v.mid()))
np.save('p2_s01509.npy',np.array(z))
z=list(np.load('p2_0165.npy'))
for g in np.linspace(0.0165,0.01712,10): z,dz,res,A=orbit.newton(z,g,3)
np.save('p2_s01712.npy',np.array(z)); print('0.01712 ok',res)
