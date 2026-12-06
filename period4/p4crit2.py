import numpy as np, orbit
from scipy.optimize import brentq
z=list(np.load('p4_0178.npy'))
for gg in np.arange(0.0179,0.01816,0.0001): z,_,_,_=orbit.newton(z,gg,3)
def qm(gg):
    global z
    z,dz,res,A=orbit.newton(z,gg,3); return float(A['q']['q_minus'].v.mid())
gs=brentq(qm,0.01815,0.01817,xtol=1e-15); qm(gs); print(repr(gs)); np.save('p4_crit.npy',np.array(z)); print(z)
