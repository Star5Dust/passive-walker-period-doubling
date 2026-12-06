# Simplest walking model (Garcia, Chatterjee, Ruina, Coleman 1998): stride map, fixed points, period-doubling slope
import numpy as np
from scipy.integrate import solve_ivp
from scipy.optimize import fsolve, brentq
def rhs(t,y,g):
    th,thd,ph,phd=y
    thdd=np.sin(th-g)
    phdd=thdd+thd*thd*np.sin(ph)-np.cos(th-g)*np.sin(ph)
    return [thd,thdd,phd,phdd]
def stride(x,g):
    th,thd=x
    a=np.cos(2*th)
    y0=[th,thd,2*th,(1-a)*thd]   # state just after heelstrike in Garcia's reduced coords
    ev=lambda t,y,g: y[2]-2*y[0]
    ev.terminal=True; ev.direction=0
    # skip the trivial root at t=0 and the mid-stance grazing root: integrate, take the event with theta<0
    sol=solve_ivp(rhs,[0,8],y0,args=(g,),rtol=1e-12,atol=1e-13,first_step=1e-4,max_step=0.02)
    # find events manually from dense steps
    t=sol.t; Y=sol.y; h=Y[2]-2*Y[0]
    for i in range(5,len(t)-1):
        if h[i]*h[i+1]<=0 and Y[0][i]<-0.02:
            s=solve_ivp(rhs,[t[i],t[i+1]],Y[:,i],args=(g,),dense_output=True,rtol=1e-13,atol=1e-14)
            tt=brentq(lambda u:(s.sol(u)[2]-2*s.sol(u)[0]),t[i],t[i+1],xtol=1e-15)
            th1,thd1,ph1,phd1=s.sol(tt)
            return np.array([-th1,np.cos(2*th1)*thd1])
    return np.array([np.nan,np.nan])
def fixed(g,x0):
    return fsolve(lambda x:stride(x,g)-x,x0,xtol=1e-13)
def jac(x,g,e=1e-6):
    J=np.zeros((2,2))
    for k in range(2):
        d=np.zeros(2);d[k]=e
        J[:,k]=(stride(x+d,g)-stride(x-d,g))/(2*e)
    return J
if __name__=="__main__":
    x=np.array([0.2003,-0.19983])  # long-period gait near gamma=0.009 (Garcia et al.)
    g=0.009; x=fixed(g,x); print("gamma=0.009 fixed point",x, "eig",np.linalg.eigvals(jac(x,g)))
    res=[]
    for g in np.arange(0.009,0.0166,0.0005):
        x=fixed(g,x); ev=np.linalg.eigvals(jac(x,g)); res.append((g,x.copy(),ev)); print("%.4f"%g,x,np.round(ev,5),"theta/g^(1/3)=%.5f"%(x[0]/g**(1/3)))
    # period-doubling slope: eigenvalue -1
    def f(g,x0=[None]):
        global x
        x=fixed(g,x); return min(np.linalg.eigvals(jac(x,g)).real)+1
    x=res[10][1]; gpd=brentq(f,0.014,0.016,xtol=1e-10); print("period-doubling slope ~",gpd)
