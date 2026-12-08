import sympy as sp
ts,tn,ws,wn,bet,a,g=sp.symbols('ts tn ws wn beta a gamma')
b=1-a
# stance foot origin; theta clockwise from vertical; m=1 each leg, mH=beta, l=1, g=1
H=sp.Matrix([sp.sin(ts),sp.cos(ts)])
Ps=sp.Matrix([a*sp.sin(ts),a*sp.cos(ts)])
Pn=H-b*sp.Matrix([sp.sin(tn),sp.cos(tn)])
Fn=H-sp.Matrix([sp.sin(tn),sp.cos(tn)])
q=sp.Matrix([ts,tn]); w=sp.Matrix([ws,wn])
def vel(P): return P.jacobian(q)*w
T=sp.Rational(1,2)*(bet*vel(H).dot(vel(H))+vel(Ps).dot(vel(Ps))+vel(Pn).dot(vel(Pn)))
V=bet*H[1]+Ps[1]+Pn[1]
Mm=sp.simplify(sp.hessian(T,w))
print('M=',Mm)
Lg=T-V
# EOM: d/dt dL/dw - dL/dq = 0 => M wdot + C = 0
dLdw=sp.Matrix([sp.diff(Lg,x) for x in w])
C=dLdw.jacobian(q)*w - sp.Matrix([sp.diff(Lg,x) for x in q])
C=sp.simplify(C)
print('C=',C)
print('E=',sp.simplify(T+V))
# heel strike condition check: foot height relative to slope
cond=sp.simplify((Fn[1]+Fn[0]*sp.tan(g)).subs(tn,2*g-ts))
print('strike check', sp.simplify(cond))
def cross(r,v): return r[0]*v[1]-r[1]*v[0]
# pre-impact angular momenta (velocities from ws,wn); about new contact Fn, and of old stance leg about hip
Lsys=bet*cross(H-Fn,vel(H))+cross(Ps-Fn,vel(Ps))+cross(Pn-Fn,vel(Pn))
Lleg=cross(Ps-H,vel(Ps))  # old stance leg (point mass) about hip
# post-impact: new stance angle = tn, new swing = ts; velocities wsp (new stance), wnp
wsp,wnp=sp.symbols('wsp wnp')
H2=sp.Matrix([sp.sin(tn),sp.cos(tn)])+Fn  # same H position
# param in new coords: new stance foot at Fn, angle tn; new swing leg angle ts
qs,qn=sp.symbols('qs qn')
Hn=Fn.subs({})  # placeholder
def newpos():
    Hq=sp.Matrix([sp.sin(qs),sp.cos(qs)])
    Psq=sp.Matrix([a*sp.sin(qs),a*sp.cos(qs)])
    Pnq=Hq-b*sp.Matrix([sp.sin(qn),sp.cos(qn)])
    return Hq,Psq,Pnq
Hq,Psq,Pnq=newpos(); qq=sp.Matrix([qs,qn]); ww=sp.Matrix([wsp,wnp])
v2=lambda P:(P.jacobian(qq)*ww)
Lsys2=bet*cross(Hq,v2(Hq))+cross(Psq,v2(Psq))+cross(Pnq,v2(Pnq))
Lleg2=cross(Pnq-Hq,v2(Pnq))
sub={qs:tn,qn:ts}
eqs=[sp.expand(Lsys2.subs(sub)-Lsys), sp.expand(Lleg2.subs(sub)-Lleg)]
Qp=sp.Matrix([[sp.diff(e,x) for x in (wsp,wnp)] for e in eqs]).applyfunc(sp.simplify)
Qm=sp.Matrix([[-sp.diff(e,x) for x in (ws,wn)] for e in eqs]).applyfunc(sp.simplify)
print('Qp=',Qp); print('Qm=',Qm)
