# -*- coding: utf-8 -*-
"""Closing piece next to a certified period-doubling point gamma* (pd_n{n}.json): for every gamma in
[ga, gamma*) the period-n gait exists, is unique in a box W, and is asymptotically stable.
  * parametric Krawczyk (single shooting, degree-2 box evaluation) on W, gamma in [ga, gamma*_hi];
  * W contains the augmented-Krawczyk enclosure of the PD point, so the branch in W passes through it;
  * q_minus = det(I+M) vanishes at gamma* and d q_minus / d gamma along the branch < 0 on W (interval
    implicit-function solve), hence q_minus > 0 on [ga, gamma*);
  * the other Jury conditions hold on W; the strike conditions hold on W.
Usage: python3 endpiece.py n ga"""
import sys, json
import numpy as np
from flint import arb
import cgr, cgn, pdcert, pdcheck, sweep1
from pdcert import Faug
from tputil import coeff, unit, const

ONE, ZERO = arb(1), arb(0)


def fm(x):
    return '%.6g +/- %.2g' % (float(x.mid()), float(x.rad()))
cgr.setprec(128); cgr.CFG['N'] = 30; cgr.CFG['H'] = arb(1) / 32

n = int(sys.argv[1]); ga = arb(sys.argv[2])
d = json.load(open('pd_n%d.json' % n))
Kpd = [arb(s) for s in d['w']]
m = 4 * n
gs = Kpd[-1]
Gam = ga.union(arb(gs.upper()))
gm = arb(Gam.mid())
# numeric branch at ga and gm
x3 = np.array([float(Kpd[i].mid()) for i in range(3)])
def num_w(g):
    x, _ = cgn.fix(x3, g, n)
    out = []
    for st in range(n):
        r = cgn.flow(x, g)
        out += list(x) + [r[1]]
        x = cgn.P(x, g)[0]
    return np.array(out)
wa = num_w(float(ga.mid())); wm = num_w(float(gm.mid()))
wc = [float(Kpd[i].mid()) for i in range(m)]
spread = np.maximum(np.abs(wa - wm), np.abs(np.array(wc) - wm))
rad = 2.0 * spread + 1e-12
W = [arb(wm[i], rad[i]) for i in range(m)]
assert all(W[i].contains(Kpd[i]) for i in range(m)), 'W does not contain the PD enclosure'
# centre
wma = [arb(x) for x in wm]
F0, _ = Faug(wma + [gm], n, 1)
F0 = [const(f) for f in F0[:m]]
FW, MW = Faug(W + [Gam], n, 2)
J = [[coeff(FW[i], unit(j, m + 1)) for j in range(m + 1)] for i in range(m + 1)]
DG = [row[:m] for row in J[:m]]
Gg = [J[i][m] for i in range(m)]
Cf = np.linalg.inv(np.array([[float(x.mid()) for x in r] for r in DG]))
C = [[arb(float(Cf[i][j])) for j in range(m)] for i in range(m)]
K = []
for i in range(m):
    acc = wma[i] - sum((C[i][j] * F0[j] for j in range(m)), ZERO) - sum((C[i][j] * Gg[j] for j in range(m)), ZERO) * (Gam - gm)
    for j in range(m):
        acc += ((ONE if i == j else ZERO) - sum((C[i][l] * DG[l][j] for l in range(m)), ZERO)) * (W[j] - wma[j])
    K.append(acc)
ok = all(W[i].contains_interior(K[i]) for i in range(m))
print('Krawczyk on W:', ok, 'max ratio %.3f' % max(float(K[i].rad()) / rad[i] for i in range(m)))
dq, _ = pdcheck.direction(W + [Gam], n)
print('d q_minus / d gamma along the branch on W:', fm(dq), 'negative:', (dq < 0) is True)
A = [[const(MW[i][j]) for j in range(3)] for i in range(3)]
Jq = sweep1.jury(A)
print('Jury p(1), q_minus, 1-|a0|, c4 on W:', [fm(x) for x in Jq])
others = (Jq[0] > 0) is True and (Jq[2] > 0) is True and (Jq[3] > 0) is True
strike = all(pdcheck.strike_check([W[4 * k], W[4 * k + 1], W[4 * k + 2], Gam, W[4 * k + 3]])['ok'] for k in range(n))
print('other Jury conditions:', others, ' strike:', strike)
res = dict(n=n, ga=sys.argv[2], gamma_hi=gs.upper().str(30) if hasattr(gs.upper(), 'str') else str(gs.upper()),
           krawczyk=ok, dq=fm(dq), jury=[fm(x) for x in Jq], others=others, strike=strike, W=[x.str(20) for x in W],
           W_mid=[repr(float(x)) for x in wm], W_rad=[repr(float(x)) for x in rad])
json.dump(res, open('endpiece_n%d.json' % n, 'w'), indent=1)
print('ALL OK' if (ok and (dq < 0) is True and others and strike) else 'NOT OK')
