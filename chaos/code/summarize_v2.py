"""Summarize the v2 rerun: per theorem, verification flags, margins, pieces, widths, times, q bounds (exact),
D cells, input scale, split certificates; and compare margins with the original runs."""
import re, sys, glob
from fractions import Fraction as Fr
L2=['M0.018899_0_0','M0.018922_0_1','M0.018922_0_0','M0.018945_0_0','M0.018968_0_1','M0.018968_0_0','N5b_1','N5b_0','N5a_0']
L1=['T4_%d'%k for k in range(1217,1301)]
def one(lab):
    s=open('runs/V2_%s.log'%lab).read(); d=open('runs/V2_%s_D.out'%lab).read()
    o=open('/home/user/chaos/hs7/%s.log'%lab).read()
    st=re.findall(r'step (\d+): (\d+) pieces, max normal width ([\d.e+-]+), (\d+)s',s)
    mg=eval(re.findall(r"margins (\{.*\})",s)[-1]); mo=eval(re.findall(r"margins (\{.*\})",o)[-1])
    sc,ns,wr=re.search(r"max input scale .* = ([\d.e+-]+); split children certified (\d+), worst residual/pad ([\d.e+-]+)",s).groups()
    q=float(re.search(r"exact ([\d.e+-]+) =",d).group(1)); cells=int(re.search(r"cells (\d+) boxes",d).group(1))
    return dict(ok=('ALL COVERINGS VERIFIED' in s) and ('D VERIFIED' in d and 'NOT' not in d.split('RESULT')[-1]),
        same=(mg==mo), pieces=int(st[-1][1]), wall=max(float(x[2]) for x in st), time=int(st[-1][3]), A=mg['A'],U=mg['U'],L=mg['L'],
        scale=float(sc), nsplit=int(ns), wres=float(wr), q=q, cells=cells)
for name,L in (('Theorem 1 (P^4)',L1),('Theorem 2 (P^7)',L2)):
    R={}
    for l in L:
        try: R[l]=one(l)
        except Exception as e: pass
    print(name, 'done %d/%d'%(len(R),len(L)))
    if not R: continue
    V=list(R.values())
    print('  all verified:', all(v['ok'] for v in V), ' margins identical to original:', all(v['same'] for v in V))
    print('  pieces max', max(v['pieces'] for v in V), ' max normal half-width (all steps) %.3g'%max(v['wall'] for v in V),
          ' time %d-%d s'%(min(v['time'] for v in V),max(v['time'] for v in V)))
    print('  min A %.10g U %.10g L %.10g'%(min(v['A'] for v in V),min(v['U'] for v in V),min(v['L'] for v in V)))
    qm=min(V,key=lambda v:v['q']); print('  min q lower bound %r'%qm['q'], [k for k,v in R.items() if v is qm])
    print('  D cells max', max(v['cells'] for v in V), ' input scale max %.6f'%max(v['scale'] for v in V),
          ' split certificates %d, worst residual/pad %.3e'%(sum(v['nsplit'] for v in V),max(v['wres'] for v in V)))
