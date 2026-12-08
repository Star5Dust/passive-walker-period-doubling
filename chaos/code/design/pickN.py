# multi-set picker: largest run of consecutive monotone branches of Z_K that all cross the common hull H
import numpy as np, sys
g=sys.argv[1]; K=int(sys.argv[2]); HR=float(sys.argv[3]); S=float(sys.argv[4]) if len(sys.argv)>4 else 0.001220703125
D=np.load('z_%s_%d.npy'%(g,K)); U=D[:,0]; Z=D[:,1]; ok=np.isfinite(Z); U=U[ok]; Z=Z[ok]
segs=[]; i=0
while i<len(U)-1:
    sg=np.sign(Z[i+1]-Z[i]); j=i
    while j<len(U)-1 and np.sign(Z[j+1]-Z[j])==sg: j+=1
    if j-i>=6: segs.append((sg,U[i:j+1],Z[i:j+1]))
    i=j
def inv(seg,z):
    sg,u,zz=seg
    return np.interp(z,zz,u) if sg>0 else np.interp(z,zz[::-1],u[::-1])
best=[]
for p in range(len(segs)):
    for q in range(p+1,len(segs)):
        for m in [2e-3,1.5e-3,1e-3,7e-4,5e-4]:
            run=segs[p:q+1]
            H=[(run[0][1][0]+run[0][1][-1])/2-S,(run[-1][1][0]+run[-1][1][-1])/2+S]
            for it in range(80):
                lo,hi=H[0]-m,H[1]+m
                run=[s for s in segs[p:q+1] if s[2].max()>hi+HR and s[2].min()<lo-HR] or run[:1]
                ivs=[sorted([inv(s,lo),inv(s,hi)]) for s in run]
                H=[ivs[0][0]-S,ivs[-1][1]+S]
            good=all(s[2].max()>H[1]+m+HR and s[2].min()<H[0]-m-HR for s in run)
            # consecutive intervals separated (leaf columns may overlap, but the intervals themselves must be apart)
            good=good and all(ivs[k][1]<ivs[k+1][0]-2e-5 for k in range(len(ivs)-1)) and all(b-a>3e-5 for a,b in ivs)
            if good:
                best.append((len(run),m,ivs,H)); break
best.sort(key=lambda t:(t[0],t[1]),reverse=True)
for n,m,ivs,H in best[:8]:
    print("N=%d m=%g H=[%.5f,%.5f] "%(n,m,H[0],H[1])+" ".join("%.5f,%.5f"%(a,b) for a,b in ivs))
