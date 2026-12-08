import json, sys, numpy as np
from geom import Poly, HSet, validity, disjoint
from hs7 import load_G
d = json.load(open(sys.argv[1])); G = load_G(d)
Hs = [HSet(G, s) for s in d['sets']]
ok = all(r[1] for H in Hs for r in validity(H)) and all(disjoint(Hs[i], Hs[j])[0] for i in range(len(Hs)) for j in range(i + 1, len(Hs)))
print("VALID" if ok else "INVALID")
