"""Sanity test (not part of the proof): compare the rigorous one-step enclosure of walkcap (v2, hex I/O) with
floating-point strides of sample points; each residual component must lie inside [e_lo, e_hi] of the error box.
Fixed 2026-12-08: two-sided check per component (the old ratio could miss negative excursions)."""
import numpy as np, subprocess, sys
sys.path.insert(0,'/home/user/chaos/rig'); import fnum
exe=sys.argv[1]
c5=np.load('/home/user/chaos/gfit_0.019.npy'); g=0.019
rng=np.random.default_rng(1); H=float.hex; allok=True
for u,L,W in [(0.25,3e-4,1e-4),(0.2405,4e-4,2e-4),(0.258,3e-4,3e-4)]:
    c=[u,float(np.polyval(c5,u))]; gens=[[0.0,0.0],[L,-0.66*L],[-W*0.3,W]]
    line="t %s %s 3 "%(H(c[0]),H(c[1]))+" ".join("%s %s"%(H(float(v[0])),H(float(v[1]))) for v in gens)+" %s %s"%(H(g),H(g))
    out=subprocess.run([exe],input=line+"\n",capture_output=True,text=True).stdout.split()
    assert out[1]=='OK', out
    f=float.fromhex
    cc=np.array([f(out[2]),f(out[3])]); G=np.array([f(x) for x in out[5:11]]).reshape(3,2); e=[f(x) for x in out[11:15]]
    worst=0.0; ok=True
    for k in range(60):
        r=rng.uniform(-1,1,3); r[0]=0
        if k<8: r[1:]=np.sign(rng.uniform(-1,1,2))
        x=np.array(c)+r[1]*np.array(gens[1])+r[2]*np.array(gens[2])
        y,_=fnum.stride(x,g); res=y-cc-r@G
        for a in range(2):
            lo,hi=e[2*a],e[2*a+1]
            ok &= (lo<=res[a]<=hi)
            worst=max(worst, res[a]/hi if res[a]>0 else (res[a]/lo if res[a]<0 else 0.0))
    allok&=ok
    print(u,"err",e,"inside:",ok,"worst residual/err-bound ratio %.3f"%worst)
print("ALL INSIDE" if allok else "SOME OUTSIDE")
