# layer centre curve by continuation: start from a previous tl json, iterate "fit of P^K image", rescan Z, update window
# usage: tl2.py g prev.json out
import numpy as np, sys, json
sys.path.insert(0,'../rig'); import fnum
from multiprocessing import Pool
gs=sys.argv[1]; g=float(gs); P=json.load(open(sys.argv[2])); out=sys.argv[3]
K=P['K']; SH=P['shift']; T0,T1=P['T0'],P['T1']; DEG=6; E=3e-4
def Pk(x):
    for _ in range(K):
        x,_=fnum.stride(x,g)
        if not np.isfinite(x).all(): return np.array([np.nan,np.nan])
    return x
if __name__=='__main__':
    pool=Pool(4); p=np.array(P['p'])
    U=np.linspace(T0-E,T1+E,481)
    for it in range(4):
        X=[np.array([u,np.polyval(p,u-SH)]) for u in U]
        Y=np.array(pool.map(Pk,X)); m=np.isfinite(Y[:,0])&(Y[:,0]>=T0-E)&(Y[:,0]<=T1+E)
        pn=np.polyfit(Y[m,0]-SH,Y[m,1],DEG); r=Y[m,1]-np.polyval(pn,Y[m,0]-SH)
        sh=abs(np.polyval(pn,U-SH)-np.polyval(p,U-SH)).max(); p=pn
        if sh<2e-9 and it>0: break
    X=[np.array([u,np.polyval(p,u-SH)]) for u in U]; Y=np.array(pool.map(Pk,X)); Z=Y[:,0]
    ok=np.isfinite(Z); 
    iu=np.nanargmax(np.where((U>T0+1e-3)&(U<T1-1e-3),Z,np.nan)); il=np.nanargmin(Z[:iu]); ir=iu+np.nanargmin(Z[iu:])
    print("%s iters %d resid %.2e shift %.1e fold u=%.5f Zmax=%.5f minL u=%.5f Z=%.5f minR u=%.5f Z=%.5f"%(gs,it+1,abs(r).max(),sh,U[iu],Z[iu],U[il],Z[il],U[ir],Z[ir]),flush=True)
    nT0=min(max(U[il],T0-E/2),T0+E/2); nT1=min(max(U[ir],T1-E/2),T1+E/2)
    np.save(out+'.npy',np.column_stack([U,Z])[(U>=nT0)&(U<=nT1)])
    json.dump(dict(g=g,K=K,p=list(p),shift=SH,T0=float(nT0),T1=float(nT1)),open(out+'.json','w'))
