# top-layer centre curve for a P^K design: iterate "fit of P^K image of the curve" on a t-window; then scan Z and stable mismatch
import numpy as np, sys, json
sys.path.insert(0,'../rig'); import fnum
from multiprocessing import Pool
gs=sys.argv[1]; g=float(gs); K=int(sys.argv[2]); T0,T1=float(sys.argv[3]),float(sys.argv[4]); SH=float(sys.argv[5]); out=sys.argv[6]
DEG=6
def Pk(x):
    for _ in range(K):
        x,_=fnum.stride(x,g)
        if not np.isfinite(x).all(): return np.array([np.nan,np.nan])
    return x
def jac(x):
    e=2e-7
    J=np.column_stack([(Pk(x+e*d)-Pk(x-e*d))/(2*e) for d in np.eye(2)])
    U,S,Vt=np.linalg.svd(J); v=Vt[1]; return [v[1]/v[0],S[0],S[1]]
if __name__=='__main__':
    pool=Pool(4)
    c0=np.load('gfit_%s.npy'%gs); cur=lambda t: np.polyval(c0,t)
    U=np.linspace(T0,T1,801)
    for it in range(4):
        X=[np.array([u,cur(u)]) for u in U]
        Y=np.array(pool.map(Pk,X)); m=np.isfinite(Y[:,0])&(Y[:,0]>=T0-3e-4)&(Y[:,0]<=T1+3e-4)
        p=np.polyfit(Y[m,0]-SH,Y[m,1],DEG); r=Y[m,1]-np.polyval(p,Y[m,0]-SH)
        print("iter",it,"points",m.sum(),"fit resid max %.2e rms %.2e"%(abs(r).max(),r.std()), "shift vs prev max %.2e"%abs(np.polyval(p,U-SH)-cur(U)).max(),flush=True)
        cur=(lambda p: (lambda t: np.polyval(p,t-SH)))(p)
    # residual by source region
    src=U[m]; 
    for a,b in ((T0,0.2437),(0.2437,0.2462),(0.2462,0.2488),(0.2488,T1)):
        k=(src>=a)&(src<b)
        if k.sum(): print("  source [%.4f,%.4f): n=%d resid range %+.2e %+.2e"%(a,b,k.sum(),r[k].min(),r[k].max()))
    X=[np.array([u,cur(u)]) for u in U]
    Y=np.array(pool.map(Pk,X)); Jc=np.array(pool.map(jac,X)); dp=np.polyder(p)
    np.save(out+'.npy',np.column_stack([U,Y[:,0],Y[:,1]-cur(Y[:,0]),Jc[:,0]-np.polyval(dp,U-SH),Jc[:,1],Jc[:,2]]))
    json.dump(dict(g=g,K=K,p=list(p),shift=SH,T0=T0,T1=T1),open(out+'.json','w'))
