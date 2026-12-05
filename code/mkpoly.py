# -*- coding: utf-8 -*-
"""Compute and store Taylor polynomials of the stride map Psi (degree D) at the first period-doubling point:
   mode 'point': base point = floating centre;  mode 'box': base point = box (centre +- a1*|d|*1.25 etc.)."""
import sys, json, time
import numpy as np
from flint import arb
import psipoly as PP

def exact(x):
    m, e = x.mid().man_exp()
    return [str(m), str(e), float(x.rad()) * (1 + 1e-9)]

def unexact(t):
    return arb(int(t[0])) * (arb(2) ** int(t[1])) + arb(0, t[2])

M0 = [0.2371658635915791, -0.2319270764240143, 3.9124092124804983]
G0 = 0.015088437941119463
DH = [1.0, 0.7620099747428929, 18.37124759307721]

def save(P, fn, meta):
    out = dict(meta=meta, polys=[{",".join(map(str, e)): exact(v) for e, v in p.c.items()} for p in P])
    json.dump(out, open(fn, "w"))

def load(fn):
    from tpoly import TP
    J = json.load(open(fn))
    P = []
    for p in J['polys']:
        c = {tuple(int(x) for x in k.split(",")): unexact(v) for k, v in p.items()}
        D = max(sum(e) for e in c)
        P.append(TP(c, 4, D))
    return P, J['meta']

if __name__ == "__main__":
    mode, D, fn = sys.argv[1], int(sys.argv[2]), sys.argv[3]
    t0 = time.time()
    if mode == 'point':
        P = PP.psi_poly(arb(M0[0]), arb(M0[1]), arb(M0[2]), arb(G0), D=D)
        meta = dict(mode=mode, D=D)
    else:
        a1 = float(sys.argv[4]); rg = float(sys.argv[5])
        rad = [1.25 * a1 * DH[i] for i in range(3)]
        P = PP.psi_poly(arb(M0[0], rad[0]), arb(M0[1], rad[1]), arb(M0[2], rad[2]), arb(G0, rg), D=D)
        meta = dict(mode=mode, D=D, a1=a1, rad=rad, rg=rg)
    save(P, fn, meta)
    print(mode, D, "sec", time.time() - t0)
