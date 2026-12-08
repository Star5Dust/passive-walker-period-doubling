# float, non-rigorous: for each slope, many initial conditions; count strides survived (max NMAX)
import numpy as np, sys, pickle
sys.path.insert(0,'/home/user/chaos/rig'); import fnum
from multiprocessing import Pool
NMAX=1000
def run(arg):
    g,x0=arg; x=np.array(x0)
    for i in range(NMAX):
        y,_=fnum.stride(x,g)
        if not np.isfinite(y).all(): return g,x0,i
        x=y
    return g,x0,NMAX
if __name__=='__main__':
    rng=np.random.default_rng(20261208)
    A=np.load('/home/user/chaos/attL_0.019.npy')
    ctrl=[0.0186,0.0188,0.0190,0.01906]
    high=[0.01908,0.0191,0.01915,0.0192,0.0193,0.0194,0.0195,0.0196,0.0197,0.0198,0.01985]
    jobs=[]
    for g in ctrl+high:
        n=40 if g in ctrl else 200
        for j in range(n):
            if j%2==0: x0=A[rng.integers(len(A))]+rng.normal(0,1e-3,2)      # near the simulated attractor
            else: x0=np.array([rng.uniform(0.20,0.30),rng.uniform(-0.32,-0.18)])  # wide box
            jobs.append((g,tuple(x0)))
    out=Pool(4).map(run,jobs,chunksize=1)
    pickle.dump(out,open('multiic.pkl','wb'))
    for g in ctrl+high:
        s=np.array([i for gg,_,i in out if gg==g])
        print('%.5f n=%3d  walked %d strides: %3d   max strides among fallen %s   median %d'%(g,len(s),NMAX,(s==NMAX).sum(),(s[s<NMAX].max() if (s<NMAX).any() else '-'),np.median(s)),flush=True)
