import numpy as np
from scipy.integrate import solve_ivp
from scipy.optimize import brentq
def rhs(t,y,g):
    th,thd,ph,phd=y
    thdd=np.sin(th-g)
    return [thd,thdd,phd,thdd+thd*thd*np.sin(ph)-np.cos(th-g)*np.sin(ph)]
def stride(x,g):
    """returns (P(x), T) under convention (a)/(b) float; nan if none in (0,8)"""
    th,thd=x; a=np.cos(2*th)
    y0=[th,thd,2*th,(1-a)*thd]
    sol=solve_ivp(rhs,[0,8],y0,args=(g,),rtol=1e-12,atol=1e-13,first_step=1e-4,max_step=0.02,dense_output=True)
    t=sol.t; Y=sol.y; h=Y[2]-2*Y[0]
    for i in range(5,len(t)-1):
        if h[i]<0<=h[i+1] and Y[0][i]<0:
            tt=brentq(lambda u:(sol.sol(u)[2]-2*sol.sol(u)[0]),t[i],t[i+1],xtol=1e-15)
            th1,thd1,_,_=sol.sol(tt)
            return np.array([-th1,np.cos(2*th1)*thd1]),tt
    return np.array([np.nan,np.nan]),np.nan
