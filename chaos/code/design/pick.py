# choose I0 on the decreasing full branch near 0.2552 and I1 on the increasing full branch near 0.2580
import numpy as np, sys
g=sys.argv[1]; K=int(sys.argv[2]); m=float(sys.argv[3]); S=0.001220703125
D=np.load('z_%s_%d.npy'%(g,K)); U=D[:,0]; Z=D[:,1]
def branch(u_in, sgn):
    i=np.argmin(abs(U-u_in)); j=i
    while i>0 and sgn*(Z[i]-Z[i-1])>0: i-=1
    while j<len(U)-1 and sgn*(Z[j+1]-Z[j])>0: j+=1
    return U[i:j+1],Z[i:j+1]
# all maximal monotone segments; pick the full-range decreasing one near 0.255 and increasing one near 0.258
segs=[]; i=0
while i<len(U)-1:
    sg=np.sign(Z[i+1]-Z[i]); j=i
    while j<len(U)-1 and np.sign(Z[j+1]-Z[j])==sg: j+=1
    segs.append((sg,i,j)); i=j
full=[(sg,i,j) for sg,i,j in segs if Z[i:j+1].min()<0.2445 and Z[i:j+1].max()>0.2610]
dec=[t for t in full if t[0]<0 and 0.2530<(U[t[1]]+U[t[2]])/2<0.2566]
inc=[t for t in full if t[0]>0 and 0.2568<(U[t[1]]+U[t[2]])/2<0.2600]
print("segments", [(int(sg),round(U[i],5),round(U[j],5),round(Z[i],4),round(Z[j],4)) for sg,i,j in segs])
assert dec and inc, "branches not found"
t=dec[0]; u1,z1=U[t[1]:t[2]+1],Z[t[1]:t[2]+1]
t=inc[0]; u4,z4=U[t[1]:t[2]+1],Z[t[1]:t[2]+1]
print("B1 u[%.5f,%.5f] Z[%.5f,%.5f]"%(u1[0],u1[-1],z1.min(),z1.max())); print("B4 u[%.5f,%.5f] Z[%.5f,%.5f]"%(u4[0],u4[-1],z4.min(),z4.max()))
inv1=lambda z: np.interp(z,z1[::-1],u1[::-1]); inv4=lambda z: np.interp(z,z4,u4)
HR=1.5e-3   # head-room of endpoint images below/above the branch extremes (keeps leaves away from folds)
for m in [m, 2.5e-3, 2e-3, 1.5e-3, 1e-3, 7e-4]:
    H=[0.2538,0.2597]
    for it in range(50):
        a0=inv1(H[1]+m); b0=inv1(H[0]-m); a1=inv4(H[0]-m); b1=inv4(H[1]+m)
        H=[a0-S,b1+S]
    ok = min(z1.max(),z4.max())>H[1]+m+HR and max(z1.min(),z4.min())<H[0]-m-HR
    print("m",m,"ok",ok)
    if ok: break
r=lambda x: float('%.5f'%x)
print("I0=[%.5f,%.5f] I1=[%.5f,%.5f] H=[%.5f,%.5f] ok=%s"%(a0,b0,a1,b1,H[0],H[1],ok))
print("%r,%r %r,%r"%(r(a0),r(b0),r(a1),r(b1)))
