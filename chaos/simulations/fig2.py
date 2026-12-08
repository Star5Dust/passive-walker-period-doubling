import pickle, numpy as np
import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
out=pickle.load(open('bif.pkl','rb'))
fig,ax=plt.subplots(2,1,figsize=(7,5.2),sharex=True,gridspec_kw=dict(height_ratios=[1.3,1]))
for g,pts,n in out:
    if len(pts): ax[0].plot(np.full(len(pts),g),pts,',',color='k',alpha=0.5)
G1=(1217/65536,1301/65536); G2=(5445041065490907/2**58,5476926902696411/2**58); G3=(5471429344557531/2**58,5476926902696411/2**58)
for a in ax:
    a.axvspan(*G1,color='tab:blue',alpha=0.08,lw=0)
ax[0].set_ylabel(r'$\theta$ after heelstrike')
ax[0].set_title('(a) numerical bifurcation diagram (floating point, 400 strides per slope)',fontsize=9)
ax[0].text(0.01935,0.252,'no persistent walking\n(transient chaos)',fontsize=8,ha='center')
# entropy bound
def seg(a,b,v,**k): ax[1].plot([a,b],[v,v],lw=2.2,**k)
l24=np.log(2)/4; l47=np.log(4)/7; l57=np.log(5)/7
seg(G1[0],G2[0],l24,color='tab:blue'); seg(G2[1],G1[1],l24,color='tab:blue',label=r'$\log 2/4$ (Thm 1, $P^4$)')
seg(G2[0],G3[0],l47,color='tab:orange',label=r'$\log 4/7$ (Thm 2, $P^7$)')
seg(G3[0],G3[1],l57,color='tab:red',label=r'$\log 5/7$ (Thm 2, $P^7$)')
ax[1].plot([0.0189],[l24],'o',mfc='none',mec='k',ms=6,label=r'Li–Yang, single slope (not rigorous)')
ax[1].set_ylim(0,0.26); ax[1].set_ylabel(r'proved lower bound on $h_{\rm top}(P)$')
ax[1].set_xlabel(r'slope $\gamma$'); ax[1].legend(fontsize=7.5,loc='lower left')
ax[1].set_xlim(0.0180,0.0200)
ax[1].set_title('(b) proved entropy bounds (every slope in each segment)',fontsize=9)
plt.tight_layout(); plt.savefig('fig_entropy.pdf'); plt.savefig('fig_entropy.png',dpi=130)
