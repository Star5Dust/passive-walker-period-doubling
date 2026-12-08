import numpy as np, pickle
import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
out=pickle.load(open('lifetime.pkl','rb'))
G=sorted(set(g for g,_ in out))
mean=[np.mean([i for gg,i in out if gg==g]) for g in G]
med=[np.median([i for gg,i in out if gg==g]) for g in G]
mx=[np.max([i for gg,i in out if gg==g]) for g in G]
fig,ax=plt.subplots(figsize=(5.2,3.2))
ax.axvspan(1217/65536,1301/65536,color='0.9',label=r'$\Gamma_1$ (Theorem 1)')
ax.semilogy(G,mean,'o-',color='tab:blue',ms=4,label='mean')
ax.semilogy(G,med,'s--',color='tab:orange',ms=3.5,label='median')
ax.semilogy(G,mx,'^:',color='tab:red',ms=3.5,label='maximum')
ax.set_xlim(0.01900,0.01990); ax.set_xlabel(r'slope $\gamma$'); ax.set_ylabel('strides before falling')
ax.legend(fontsize=7,loc='upper right'); plt.tight_layout()
plt.savefig('fig_lifetime.pdf'); plt.savefig('fig_lifetime.png',dpi=130)
