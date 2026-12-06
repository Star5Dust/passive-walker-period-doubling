import numpy as np, time
from walker_numeric import stride
from scipy.integrate import solve_ivp
from scipy.optimize import brentq
from walker_numeric import rhs
import orbit
def stride_T(x,g):
    th,thd=x; y0=[th,thd,2*th,(1-np.cos(2*th))*thd]
    sol=solve_ivp(rhs,[0,8],y0,args=(g,),rtol=1e-12,atol=1e-13,dense_output=True,max_step=0.02)
    t=sol.t;Y=sol.y;h=Y[2]-2*Y[0]
    for i in range(5,len(t)-1):
        if h[i]*h[i+1]<=0 and Y[0][i]<-0.02:
            return brentq(lambda u:sol.sol(u)[2]-2*sol.sol(u)[0],t[i],t[i+1],xtol=1e-14)
g=0.01818
x=np.array([0.2441,-0.2387])
for i in range(3000): x=stride(x,g)
z=[]
for k in range(8):
    z+=[x[0],x[1],stride_T(x,g)]; x=stride(x,g)
t=time.time(); z,dz,res,A=orbit.newton(z,g,5); print('res',res,time.time()-t,flush=True)
print('q-',float(A['q']['q_minus'].v.mid()),'q+',float(A['q']['q_plus'].v.mid()),'qdet',float(A['q']['q_det'].v.mid()),flush=True)
np.save('p8_01818.npy',np.array(z))
def qm(gg):
    global z
    z,dz,res,A=orbit.newton(z,gg,3); return float(A['q']['q_minus'].v.mid())
for gg in np.arange(0.01819,0.01830,0.00001):
    v=qm(gg); print('%.5f %.6f'%(gg,v),flush=True)
    if v<0: break
