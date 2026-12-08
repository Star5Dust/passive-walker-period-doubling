# -*- coding: utf-8 -*-
"""Multiple-shooting version of the rigorous compass-gait integrator.
segment(Y0, Tseg, gam): integrate dy/ds = Tseg f(y), s in [0,1], where Y0 (4 TPs), Tseg, gam are TPs in
any common variable set (sparse).  Returns Y(1) TPs and the Taylor pieces (for the strike check)."""
from flint import arb, arb_series, ctx
from tpoly import TP
import cgr

CFG = dict(N=24, H=arb(1) / 8)


def to_series(X):
    return TP({e: arb_series([v]) for e, v in X.c.items()}, X.n, X.D)


def taylor(Y0, Tv, n):
    nv, D = Y0[0].n, Y0[0].D
    # The truncation length of an arb_series is fixed when the object is created (python-flint 0.9.0); set it
    # before creating any series, otherwise a fresh process (default cap 10) silently drops orders >= 10.
    ctx.cap = n + 2
    one = arb_series([1])
    Ys = [to_series(y) for y in Y0]
    Ts = to_series(Tv)
    Y = list(Ys)
    for it in range(n + 1):
        ctx.cap = min(it + 2, n + 2)
        F = cgr.rhs(Y, Ts, one)
        Y = [Ys[i] + TP({e: v.integral() for e, v in F[i].c.items()}, nv, D) for i in range(4)]
    ctx.cap = n + 2
    for y in Y:
        for v in y.c.values():
            if v.prec < n + 2:
                raise RuntimeError('series truncated at order %d < %d' % (v.prec, n + 2))
    return Y


def coef(Yser, k):
    for y in Yser:
        for v in y.c.values():
            if k >= v.prec:
                raise RuntimeError('coefficient %d requested from a series known only to order %d' % (k, v.prec))
    return [TP({e: (v[k] if k < len(v) else arb(0)) for e, v in y.c.items()}, y.n, y.D) for y in Yser]


def apriori(Y, Tv, h):
    one = arb(1)
    H = arb(0).union(h)
    F0 = cgr.rhs(Y, Tv, one)
    Bn = [Y[i] + F0[i] * H for i in range(4)]
    for _ in range(60):
        Bi = [cgr.tp_inflate(b, 0.1, 1e-30) for b in Bn]
        FB = cgr.rhs(Bi, Tv, one)
        Bn = [Y[i] + FB[i] * H for i in range(4)]
        if all(cgr.tp_contains(Bi[i], Bn[i]) for i in range(4)):
            return Bi
    raise RuntimeError("apriori failed")


def segment(Y0, Tseg, keep=False):
    N, H = CFG['N'], CFG['H']
    Y = list(Y0)
    pieces = []
    s = arb(0)
    for k in range(int(round(1 / float(H)))):
        B = apriori(Y, Tseg, H)
        Ser = taylor(Y, Tseg, N)
        C = [coef(Ser, j) for j in range(N + 1)]
        R = coef(taylor(B, Tseg, N), N + 1)
        Ynew = []
        for i in range(4):
            Ci = [C[j][i] for j in range(N + 1)]
            Ynew.append(cgr.tp_eval_s(Ci, R[i], H, N))
        if keep:
            pieces.append(cgr.Piece(s, H, C, R))
        Y = Ynew
        s = s + H
    return Y, pieces
