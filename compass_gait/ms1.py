# -*- coding: utf-8 -*-
"""Period-1 gait by multiple shooting with k segments.
Unknowns u = (ts0, ws0, wn0, T, Y_1 (4), ..., Y_{k-1} (4)), parameter gamma (last variable).
Residuals: Y_{j+1} - phi_j(Y_j) (4 each), guard g(phi_{k-1}), reduced impact - x (3)."""
import numpy as np
from flint import arb
from tpoly import TP
import cgr, cgm
from tputil import coeff, unit, const

ONE, ZERO = arb(1), arb(0)


def nunk(k):
    return 4 * k


def build(u, gam, k, keep=False, D=1):
    """u: list of 4k arb balls, gam: arb ball. Returns residual TPs (vars 0..4k-1 unknowns, 4k = gamma),
    and the per-segment outputs."""
    nv = 4 * k + 1
    V = [TP.var(u[i], i, nv, D, ONE) for i in range(4 * k)]
    G = TP.var(gam, 4 * k, nv, D, ONE)
    T = V[3]
    Tseg = T * (ONE / k)
    Y = [V[0], G * 2 - V[0], V[1], V[2]]
    res, segs = [], []
    for j in range(k):
        Yend, pcs = cgm.segment(Y, Tseg, keep)
        segs.append((Y, Yend, pcs))
        if j < k - 1:
            nxt = V[4 + 4 * j: 8 + 4 * j]
            res += [Yend[i] - nxt[i] for i in range(4)]
            Y = nxt
        else:
            g = Yend[0] + Yend[1] - G * 2
            xn = cgr.impact(Yend, ONE)
            res += [g] + [xn[i] - V[i] for i in range(3)]
    return res, segs


def jac(res, nv):
    return [[coeff(r, unit(j, nv)) for j in range(nv)] for r in res]


def monodromy(segs, u, gam, k):
    """3x3 reduced monodromy over the box via chained segment Jacobians (variables x(3), T)."""
    nv = 4 * k + 1
    # dY/d(x0,x1,x2,T) of the segment start
    Y0 = segs[0][0]
    M = [[coeff(Y0[i], unit(c, nv)) for c in (0, 1, 2, 3)] for i in range(4)]
    for j in range(k):
        Ys, Ye, _ = segs[j]
        if j == 0:
            loc = [0, 1, 2]           # Y0 depends on x via vars 0,1,2 (and gamma)
            Jy = None
            M = [[coeff(Ye[i], unit(c, nv)) for c in (0, 1, 2, 3)] for i in range(4)]
        else:
            idx = [4 + 4 * (j - 1) + i for i in range(4)]
            Jy = [[coeff(Ye[i], unit(c, nv)) for c in idx] for i in range(4)]
            JT = [coeff(Ye[i], unit(3, nv)) for i in range(4)]
            M = [[sum((Jy[i][l] * M[l][c] for l in range(4)), ZERO) + (JT[i] if c == 3 else ZERO) for c in range(4)] for i in range(4)]
    # final state as TP in 4 local vars (x0,x1,x2,T) with Jacobian M
    Ye = segs[-1][1]
    Yl = [TP(dict([((0, 0, 0, 0), const(Ye[i]))] + [(unit(c, 4), M[i][c]) for c in range(4)]), 4, 1) for i in range(4)]
    g = Yl[0] + Yl[1]
    xn = cgr.impact(Yl, ONE)
    gT = coeff(g, unit(3, 4))
    A = [[coeff(xn[i], unit(j, 4)) - coeff(xn[i], unit(3, 4)) * coeff(g, unit(j, 4)) / gT for j in range(3)] for i in range(3)]
    return A
