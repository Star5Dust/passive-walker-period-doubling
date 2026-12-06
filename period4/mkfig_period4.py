import json, glob, sys
# usage: python3 mkfig.py DIR  (DIR = directory with the unzipped part-2 records c*.jsonl, e.g. check4/)
DIR = sys.argv[1] if len(sys.argv) > 1 else 'check4'
import matplotlib; matplotlib.use('Agg')
import matplotlib.pyplot as plt
G=[];TH=[[],[],[],[]]
recs=[]
for f in sorted(glob.glob(DIR + '/c*.jsonl')):
    for l in open(f):
        r=json.loads(l)
        if 'W' not in r: continue
        recs.append(r)
recs.sort(key=lambda r: sum(r['gamma'])/2)
for r in recs[::4]:
    g=sum(r['gamma'])/2; G.append(g)
    for k,i in enumerate([0,3,6,9]): TH[k].append(sum(r['W'][i])/2)
fig,ax=plt.subplots(figsize=(6,4))
for k in range(4): ax.plot(G,TH[k],'-',color='C3',lw=1)
g2=0.0176693748624630;g3=0.0181601195635692
ax.plot([g2,g2],[0.2578215053485591,0.2395417930446719],'ko',ms=4)
ax.plot([g3]*4,[0.2441269479950563,0.2595064271528232,0.2391578107491813,0.2606389941130514],'ks',ms=4)
ax.axvline(g2,color='0.7',lw=0.6,ls=':');ax.axvline(g3,color='0.7',lw=0.6,ls=':')
ax.set_xlabel(r'slope $\gamma$ (rad)');ax.set_ylabel(r'initial stance angle $\theta_k$ (rad)')
ax.text(g2,0.2615,r'$\gamma_2^*$',ha='center');ax.text(g3,0.2615,r'$\gamma_3^*$',ha='center')
ax.set_ylim(0.236,0.263)
fig.tight_layout();fig.savefig('fig_period4.pdf');fig.savefig('fig_period4.png',dpi=120)
print(len(recs),min(G),max(G))
