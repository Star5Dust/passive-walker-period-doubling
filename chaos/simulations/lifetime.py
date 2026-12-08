# float, non-rigorous: lifetimes of chaotic transients above the slope where persistent walking stops.
# Initial conditions: points of a long orbit on the attractor at gamma=0.019, perturbed by 1e-7.
import numpy as np, sys, pickle
sys.path.insert(0,'/home/user/chaos/rig'); import fnum
from multiprocessing import Pool
NMAX=5000
def run(arg):
    g,x0=arg; x=np.array(x0)
    for i in range(NMAX):
        y,_=fnum.stride(x,g)
        if not np.isfinite(y).all(): return g,i
        x=y
    return g,NMAX
if __name__=='__main__':
    rng=np.random.default_rng(7)
    A=np.load('/home/user/chaos/attL_0.019.npy')
    G=[0.01908,0.0191,0.01912,0.01915,0.0192,0.01925,0.0193,0.0194,0.0195,0.0196,0.0197,0.0198]
    jobs=[(g,tuple(A[rng.integers(len(A))]+rng.normal(0,1e-7,2))) for g in G for _ in range(200)]
    out=Pool(4).map(run,jobs,chunksize=1)
    pickle.dump(out,open('lifetime.pkl','wb'))
    for g in G:
        s=np.array([i for gg,i in out if gg==g])
        print('%.5f mean %.1f median %d max %d  n>=%d: %d'%(g,s.mean(),np.median(s),s.max(),NMAX,(s>=NMAX).sum()),flush=True)
