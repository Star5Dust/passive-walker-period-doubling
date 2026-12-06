import time, numpy as np
from flint import arb

from walker_numeric import rhs, fixed
from scipy.integrate import solve_ivp
from scipy.optimize import brentq
def numfp(g,x0):
    xx=fixed(g,np.array(x0))
    y0=[xx[0],xx[1],2*xx[0],(1-np.cos(2*xx[0]))*xx[1]]
    s=solve_ivp(rhs,[0,5],y0,args=(g,),dense_output=True,rtol=1e-13,atol=1e-14)
    T=brentq(lambda u:s.sol(u)[2]-2*s.sol(u)[0],3.0,4.5,xtol=1e-15)
    return [xx[0],xx[1],T]
