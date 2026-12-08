import numpy as np, sys, pickle
sys.path.insert(0,'/home/user/chaos/rig'); import fnum
from multiprocessing import Pool
out=pickle.load(open('multiic.pkl','rb'))
S=[(g,x0) for g,x0,i in out if i==1000 and g in (0.0188,0.019)]
def run(a):
    g,x0=a; x=np.array(x0); X=[]
    for i in range(3000):
        y,_=fnum.stride(x,g)
        if not np.isfinite(y).all(): return g,x0,i,np.array(X)
        x=y; X.append(x)
    return g,x0,3000,np.array(X)
R=Pool(4).map(run,S)
for g,x0,n,X in R:
    T=X[-200:]
    # detect period
    per=None
    for p in range(1,65):
        if np.max(np.abs(T[p:]-T[:-p]))<1e-8: per=p; break
    print(g,x0,'strides',n,'period',per,'theta range last200 %.5f %.5f'%(T[:,0].min(),T[:,0].max()))
pickle.dump(R,open('survivors_ctrl.pkl','wb'))
