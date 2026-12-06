import numpy as np, sys, time
from walker_numeric import rhs
from scipy.integrate import solve_ivp
from scipy.optimize import brentq
import orbit
def stride_T(x,g):
    th,thd=x; y0=[th,thd,2*th,(1-np.cos(2*th))*thd]
    sol=solve_ivp(rhs,[0,8],y0,args=(g,),rtol=1e-12,atol=1e-13,dense_output=True,max_step=0.02)
    t=sol.t;Y=sol.y;h=Y[2]-2*Y[0]
    for i in range(5,len(t)-1):
        if h[i]*h[i+1]<=0 and Y[0][i]<-0.02:
            return brentq(lambda u:sol.sol(u)[2]-2*sol.sol(u)[0],t[i],t[i+1],xtol=1e-14)
pts=[[0.2413967,-0.23653847],[0.25813591,-0.24876335],[0.23881259,-0.2347796],[0.25871406,-0.24954886]]
g=0.0178
z=[]
for p in pts: z+= [p[0],p[1],stride_T(np.array(p),g)]
print(z)
t=time.time(); z,dz,res,A=orbit.newton(z,g,4); print('res',res,time.time()-t)
print('q-',float(A['q']['q_minus'].v.mid()),'q+',float(A['q']['q_plus'].v.mid()),'qdet',float(A['q']['q_det'].v.mid()))
np.save('p4_0178.npy',np.array(z))
def qm(gg):
    global z
    z,dz,res,A=orbit.newton(z,gg,3); return float(A['q']['q_minus'].v.mid())
for gg in [0.0179,0.01795,0.018]:
    print(gg,qm(gg))
