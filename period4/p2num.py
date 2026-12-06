import numpy as np
from flint import arb
import orbit
from scipy.optimize import brentq
z=list(np.load('p2_0165.npy')); g0=0.0165
for g in np.arange(0.0166,0.01762,0.0002): z,dz,res,A=orbit.newton(z,g,3)
def qm(g):
    global z
    z,dz,res,A=orbit.newton(z,g,3); return float(A['q']['q_minus'].v.mid())
gs=brentq(qm,0.0176,0.01768,xtol=1e-14); qm(gs); print(repr(gs)); np.save('p2_crit.npy',np.array(z))
