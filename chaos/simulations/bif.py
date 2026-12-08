# numerical bifurcation diagram (float, non-rigorous): post-strike theta of the attractor vs slope
import numpy as np, sys
sys.path.insert(0,'/home/user/chaos/rig'); import fnum
from multiprocessing import Pool
def run(g):
    x=np.array([0.2,-0.2])
    # start near the long-period gait continued: use a stored attractor point
    x=np.load('/home/user/chaos/attL_0.019.npy')[-1].copy()
    pts=[]
    for i in range(700):
        y,_=fnum.stride(x,g)
        if not np.isfinite(y).all(): return g, np.array(pts), i
        x=y
        if i>=300: pts.append(x[0])
    return g, np.array(pts), 700
if __name__=='__main__':
    G=np.round(np.arange(0.0180,0.02001,0.00002),6)
    out=Pool(4).map(run,G)
    np.save('bif.npy',np.array([(g,i) for g,_,i in out]))
    import pickle; pickle.dump(out,open('bif.pkl','wb'))
