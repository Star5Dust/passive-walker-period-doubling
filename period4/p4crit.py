import numpy as np, orbit
from scipy.optimize import brentq
z=list(np.load('p4_0178.npy'))
def qm(gg,it=3):
    global z
    z,dz,res,A=orbit.newton(z,gg,it); return float(A['q']['q_minus'].v.mid())
for gg in np.arange(0.0179,0.01826,0.00005):
    print('%.5f %.6f'%(gg,qm(gg)),flush=True)
    if gg>0.01795 and abs(gg-round(gg,4))<1e-9: np.save('p4_%.4f.npy'%gg,np.array(z))
