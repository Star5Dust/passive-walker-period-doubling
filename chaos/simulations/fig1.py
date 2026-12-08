import json, pickle, numpy as np, sys
import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
sys.path.insert(0,'/home/user/chaos/hs7')
d=json.load(open('/home/user/chaos/hs7/desT4_0.0189.json'))
p=np.array(d['gpoly']['p']); SH=d['gpoly']['shift']; C=lambda t: np.polyval(p,t-SH)
A=np.load('/home/user/chaos/att_0.0189.npy')
R=pickle.load(open('/home/user/chaos/hs7/T4_1238.pkl','rb'))
def curves(s):
    a,b=s['lo'],s['hi']; sa=s.get('sa',s.get('sig')); sb=s.get('sb',s.get('sig'))
    Ea=lambda t: np.polyval(s['ea']['p'],t-a); Eb=lambda t: np.polyval(s['eb']['p'],t-b)
    sg=-1 if s.get('flip') else 1
    G=lambda t: sg*C(t)
    ea=lambda t: sg*Ea(t); eb=lambda t: sg*Eb(t)
    oBL=ea(a-sa)-G(a-sa); oBR=eb(b-sb)-G(b-sb); oTL=ea(a+sa)-G(a+sa); oTR=eb(b+sb)-G(b+sb)
    U=lambda t: sg*(G(t)+oBL+(t-(a-sa))*(oBR-oBL)/((b-sb)-(a-sa)))
    L=lambda t: sg*(G(t)+oTL+(t-(a+sa))*(oTR-oTL)/((b+sb)-(a+sa)))
    out=[]
    for f,t0,t1 in ((Ea,a-sa,a+sa),(Eb,b-sb,b+sb),(U,a-sa,b-sb),(L,a+sa,b+sb)):
        t=np.linspace(t0,t1,200); out.append((t,f(t)))
    return out
fig,ax=plt.subplots(1,2,figsize=(10,4))
ax[0].plot(A[:,0],A[:,1],'.',ms=1,color='0.4')
cols=['tab:blue','tab:red']
for i,s in enumerate(d['sets']):
    for t,y in curves(s): ax[0].plot(t,y,'-',color=cols[i],lw=1.5)
ax[0].set_xlabel(r'$\theta$'); ax[0].set_ylabel(r'$\dot\theta$'); ax[0].set_title(r'(a) simulated orbit and $N_0,N_1$ at $\gamma=0.0189$',fontsize=10)
ax[0].set_xlim(0.236,0.266)
# (b) offset coordinates
sc=1e4
m=(A[:,0]>0.238)&(A[:,0]<0.2535)
ax[1].plot(A[m,0],(A[m,1]-C(A[m,0]))*sc,'.',ms=1.5,color='0.6',label='simulated orbit (float)')
for i,s in enumerate(d['sets']):
    for k,(t,y) in enumerate(curves(s)): ax[1].plot(t,(y-C(t))*sc,'-',color=cols[i],lw=1.6,label=(r'$\partial N_%d$'%i if k==0 else None))
for i in range(2):
    P=[q for q in R['steps'][4] if q['tag'][0]==i and q['tag'][1]!='Mid']
    X=np.array([q['c'] for q in P])
    ax[1].plot(X[:,0],(X[:,1]-C(X[:,0]))*sc,'.',ms=0.8,color=cols[i],alpha=0.35)
ax[1].set_xlim(0.2405,0.2525); ax[1].set_ylim(-0.75,0.75)
ax[1].set_xlabel(r'$\theta$'); ax[1].set_ylabel(r'$(\dot\theta-C(\theta))\times10^{4}$')
ax[1].set_title(r'(b) $N_0,N_1$ and $P^4(\partial N_i)$ (dots)',fontsize=10)
ax[1].legend(fontsize=7,loc='lower right',markerscale=4)
plt.tight_layout(); plt.savefig('fig_hsets.pdf'); plt.savefig('fig_hsets.png',dpi=130)
