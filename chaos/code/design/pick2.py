# general picker: best pair of monotone branches of Z_K (from z_<g>_<K>.npy) for a two-set design
import numpy as np, sys
g=sys.argv[1]; Ks=[int(k) for k in sys.argv[2].split(",")]; S=0.001220703125; HR=float(sys.argv[3]) if len(sys.argv)>3 else 1.5e-3
best=None; cands=[]
for K in Ks:
    try: D=np.load('z_%s_%d.npy'%(g,K))
    except FileNotFoundError: continue
    U=D[:,0]; Z=D[:,1]
    if not np.isfinite(Z).all(): ok=np.isfinite(Z); U=U[ok]; Z=Z[ok]
    segs=[]; i=0
    while i<len(U)-1:
        sg=np.sign(Z[i+1]-Z[i]); j=i
        while j<len(U)-1 and np.sign(Z[j+1]-Z[j])==sg: j+=1
        if j-i>=8: segs.append((sg,U[i:j+1],Z[i:j+1]))
        i=j
    def inv(seg,z):
        sg,u,zz=seg
        return np.interp(z,zz,u) if sg>0 else np.interp(z,zz[::-1],u[::-1])
    for p in range(len(segs)):
        for q in range(p+1,len(segs)):
            A,B=segs[p],segs[q]
            for m in [3e-3,2.5e-3,2e-3,1.5e-3,1e-3,7e-4]:
                H=[(A[1][0]+A[1][-1])/2-S,(B[1][0]+B[1][-1])/2+S]
                for it in range(60):
                    lo,hi=H[0]-m,H[1]+m
                    ea=sorted([inv(A,lo),inv(A,hi)]); eb=sorted([inv(B,lo),inv(B,hi)])
                    H=[ea[0]-S,eb[1]+S]
                ok=(min(A[2].max(),B[2].max())>H[1]+m+HR and max(A[2].min(),B[2].min())<H[0]-m-HR
                    and ea[1]+S<eb[0]-S and eb[1]-ea[0]>0 and ea[1]-ea[0]>5e-5 and eb[1]-eb[0]>5e-5)
                if ok:
                    cands.append(((m,-K),K,ea,eb,H))
                    break
cands.sort(key=lambda c: c[0], reverse=True)
for (m,_),K,ea,eb,H in cands[:6]:
    print("CAND %d %.5f,%.5f %.5f,%.5f m=%g H=[%.5f,%.5f]"%(K,ea[0],ea[1],eb[0],eb[1],m,H[0],H[1]))
