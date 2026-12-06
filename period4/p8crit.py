import numpy as np, orbit
from scipy.optimize import brentq
z=list(np.load('p8_01818.npy'))
for gg in np.arange(0.01819,0.018265,0.00001): z,_,_,_=orbit.newton(z,gg,3)
def qm(gg):
    global z
    z,dz,res,A=orbit.newton(z,gg,3); return float(A['q']['q_minus'].v.mid())
gs=brentq(qm,0.01826,0.01827,xtol=1e-15); qm(gs); print(repr(gs)); np.save('p8_crit.npy',np.array(z))
print(np.round(np.array(z).reshape(8,3),8))
