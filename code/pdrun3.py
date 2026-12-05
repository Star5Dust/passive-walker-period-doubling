from flint import arb
import pd
x=[0.23716586359160488,-0.23192707642403593,3.9124092124805214]
for g in ["0.0150884379","0.0150884381"]:
    R,dq,det,_=pd.check(g,g,x); q=R['q']['q_minus']; print(g,'q- in [%.6e, %.6e]'%(float(q.lower()),float(q.upper())))
R,dq,det,_=pd.check("0.0150884379","0.0150884381",x)
print('dq/dg in [%.3f, %.3f]'%(float(dq.lower()),float(dq.upper())),'det in [%.5f,%.5f]'%(float(det.lower()),float(det.upper())))
for k,v in R['q'].items(): print(k,'[%.6e, %.6e]'%(float(v.lower()),float(v.upper())))
