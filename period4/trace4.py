import numpy as np, branch4 as B, time
z=list(np.load('p4_crit.npy')); g=0.018160119563569214
w=z+[g]; a=(w[0]-w[6])/2; print('a3* approx',a)
w,v,res=B.newton(w,a,4)
out=[]
targets=list(np.geomspace(a*0.999,1e-5,25))
for t in targets:
    while a>t*1.0000001:
        an=max(t,a*0.85); w=list(np.array(w)+v*(an-a)); a=an
        w,v,res=B.newton(w,a,3)
    E=B.orbit.evaluate_orbit([B.arb(x) for x in w[:12]],B.arb(w[12]))
    q={k:float(E['q'][k].v.mid()) for k in E['q']}
    print('a %.4e gamma %.12f dgda %.4e res %.1e q+ %.3e q- %.3e qdet %.3e'%(a,w[12],v[12],res,q['q_plus'],q['q_minus'],q['q_det']),flush=True)
    np.save('w4_%.2e.npy'%t,np.array(w))
