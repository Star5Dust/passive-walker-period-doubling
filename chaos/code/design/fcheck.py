# float pre-check of a design at slope g: margins of P^K images of sampled boundary / middle curves
import json, sys, numpy as np
sys.path.insert(0,'../rig'); import fnum
from multiprocessing import Pool
d=json.load(open(sys.argv[1])); K=d['K']; c5=np.load(d.get('gfit','../gfit_0.019.npy'))
def curves(s):
    a,b,S=s['lo'],s['hi'],s['sig']; pa=np.array(s['ea']['p']); pb=np.array(s['eb']['p'])
    G=lambda t: np.polyval(c5,t)
    Ea=lambda t: np.polyval(pa,t-a); Eb=lambda t: np.polyval(pb,t-b)
    oBL=Ea(a-S)-G(a-S); oBR=Eb(b-S)-G(b-S); oTL=Ea(a+S)-G(a+S); oTR=Eb(b+S)-G(b+S)
    U=lambda t: G(t)+oBL+(t-(a-S))*(oBR-oBL)/(b-a); L=lambda t: G(t)+oTL+(t-(a+S))*(oTR-oTL)/(b-a)
    kA=Ea(a)-G(a); kB=Eb(b)-G(b); M=lambda t: G(t)+kA+(t-a)*(kB-kA)/(b-a)
    return dict(Ea=(Ea,a-S,a+S),Eb=(Eb,b-S,b+S),U=(U,a-S,b-S),L=(L,a+S,b+S),Mid=(M,a,b)), dict(U=U,L=L,tBL=a-S,tBR=b-S,tTL=a+S,tTR=b+S)
def Pk(args):
    x,g=args
    for _ in range(K):
        x,_=fnum.stride(x,g)
        if not np.isfinite(x).all(): return x
    return x
def run(g,n=60,pool=None):
    pts=[];tags=[]; tg=[]
    for i,s in enumerate(d['sets']):
        cv,t=curves(s); tg.append(t)
        for nm,(f,t0,t1) in cv.items():
            for u in np.linspace(t0,t1,n): pts.append((np.array([u,f(u)]),g)); tags.append((i,nm))
    Y=pool.map(Pk,pts)
    tBL=min(t['tBL'] for t in tg); tTR=max(t['tTR'] for t in tg)
    mA=1e9; mU=1e9; mL=1e9; sides={}
    for (i,nm),y in zip(tags,Y):
        if not np.isfinite(y).all(): return None
        if nm in('Ea','Eb'):
            s='l' if y[0]<tBL else ('r' if y[0]>tTR else '?'); sides.setdefault((i,nm),set()).add(s)
            mA=min(mA, tBL-y[0] if s=='l' else y[0]-tTR)
        for t in tg:
            if t['tBL']<=y[0]<=t['tBR']: mU=min(mU,t['U'](y[0])-y[1])
            if t['tTL']<=y[0]<=t['tTR']: mL=min(mL,y[1]-t['L'](y[0]))
    good=all(len(v)==1 and '?' not in v for v in sides.values()) and all(sides[(i,'Ea')]!=sides[(i,'Eb')] for i in range(len(d['sets'])))
    return good,mA,mU,mL
if __name__=='__main__':
    pool=Pool(4)
    for g in map(float,sys.argv[2:]):
        print(g, run(g,pool=pool), flush=True)
