"""Audit fix 2026-12-08: re-run the corrected validity/disjointness checks on the exact design stored in each
slab's .pkl (the design actually used by the verified run)."""
import pickle, sys
from geom import HSet, validity, disjoint
from hs7 import load_G
bad = 0
for lab in sys.argv[1:]:
    d = pickle.load(open(lab + '.pkl', 'rb'))['des']
    G = load_G(d); Hs = [HSet(G, s) for s in d['sets']]
    rs = [r for H in Hs for r in validity(H)]
    ds = [disjoint(Hs[i], Hs[j]) for i in range(len(Hs)) for j in range(i + 1, len(Hs))]
    ok = all(r[1] for r in rs) and all(x[0] for x in ds)
    mv = min(r[2] for r in rs)
    print(lab, 'VALID' if ok else 'INVALID', 'min validity margin %.3e' % mv, flush=True)
    bad += not ok
print('TOTAL', len(sys.argv) - 1, 'INVALID', bad)
