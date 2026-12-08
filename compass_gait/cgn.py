import numpy as np
from scipy.integrate import solve_ivp
from scipy.optimize import fsolve
BETA=2.0; A=0.5
def setp(beta,a):
    global BETA,A; BETA=beta; A=a
def rhs(t,y,gam):
    ts,tn,ws,wn=y; a=A; be=BETA; d=tn-ts
    M=np.array([[a*a+be+1,(a-1)*np.cos(d)],[(a-1)*np.cos(d),(a-1)**2]])
    C=np.array([-a*wn**2*np.sin(d)-a*np.sin(ts)-be*np.sin(ts)+wn**2*np.sin(d)-np.sin(ts),
                a*ws**2*np.sin(d)-a*np.sin(tn)-ws**2*np.sin(d)+np.sin(tn)])
    acc=np.linalg.solve(M,-C)
    return [ws,wn,acc[0],acc[1]]
def impact(y):
    ts,tn,ws,wn=y; a=A; be=BETA; c=np.cos(tn-ts)
    Qp=np.array([[-a*a-a*c-be+c-1,-a*a-a*c+2*a+c-1],[(1-a)*c,-(a-1)**2]])
    Qm=np.array([[-a*a-2*a*c+a-be*c,a*(1-a)],[a*(1-a),0]])
    wp=np.linalg.solve(Qp,Qm@np.array([ws,wn]))
    return np.array([tn,ts,wp[0],wp[1]])
def flow(x,gam,full=False):
    ts,ws,wn=x; y0=[ts,2*gam-ts,ws,wn]
    def ev(t,y,g_=None): return y[0]+y[1]-2*gam
    ev.terminal=False; ev.direction=1
    def ev2(t,y,g_=None): return abs(y[0])-1.4
    ev2.terminal=True
    s=solve_ivp(rhs,[0,8],y0,args=(gam,),events=[ev,ev2],rtol=1e-12,atol=1e-14,dense_output=full)
    for te,ye in zip(s.t_events[0],s.y_events[0]):
        if te>1e-6 and ye[1]<ye[0]: return ye,te,s
    return None
def P(x,gam):
    r=flow(x,gam)
    y=impact(r[0]); return np.array([y[0],y[2],y[3]]), r[1]
def fix(x0,gam,n=1):
    def F(x):
        z=x
        for _ in range(n): z=P(z,gam)[0]
        return z-x
    x,info,ier,msg=fsolve(F,x0,full_output=True,xtol=1e-13)
    return x,ier
def jac(x,gam,n=1,h=1e-7):
    def Pn(z):
        for _ in range(n): z=P(z,gam)[0]
        return z
    J=np.zeros((3,3))
    for i in range(3):
        e=np.zeros(3); e[i]=h
        J[:,i]=(Pn(x+e)-Pn(x-e))/(2*h)
    return J
if __name__=='__main__':
    gam=np.deg2rad(3.0)
    # guess: alpha ~ 0.2
    x0=np.array([gam-0.22,-1.1,-0.4])
    # simulate to converge
    x=x0
    for k in range(60):
        r=flow(x,gam)
        if r is None: print('fall'); break
        x=P(x,gam)[0]
    print(x)
    x,ier=fix(x,gam); print(x,ier, np.linalg.eigvals(jac(x,gam)))
