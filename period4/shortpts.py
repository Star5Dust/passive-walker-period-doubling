# floating continuation of the short-period shooting solution + point checks of the conventions at sample slopes
import numpy as np, pw2, sys
from fractions import Fraction
import short_b as SB
x=[0.1939373698101818,-0.2038669274420069,3.0961058680781637]
gs=sorted(set([0.009]+list(np.round(np.arange(0.0095,0.0196,0.0005),6))))
pts={}
for direction in (-1,1):
    xx=list(x); g=0.009
    seq=[gg for gg in (np.round(np.arange(0.009,0.0019,-0.0005),6) if direction<0 else np.round(np.arange(0.009,0.0196,0.0005),6))]
    for gg in seq:
        xx,dx,res=pw2.newton_point(xx,float(gg),4)
        pts[float(gg)]=list(xx)
for gg in sorted(pts):
    np.save('sh_%.4f.npy'%gg,np.array(pts[gg]))
    fr=Fraction(str(gg))
    R,good=SB.check_interval(pts[gg],fr,fr,[1e-13]*3)
    print('%.4f ok %s unstable %s conv_b %s a_violation %s'%(gg,R['ok'],R.get('unstable'),R.get('conv_b'),R.get('conv_a_violation')),flush=True)
