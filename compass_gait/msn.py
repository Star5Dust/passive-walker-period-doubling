# -*- coding: utf-8 -*-
"""Period-n gait by multiple shooting (k segments per stride).
Unknowns per stride j (block of 4k): (ts, ws, wn, T, Y_1(4), ..., Y_{k-1}(4)); gamma = last variable (index 4kn).
Residuals per stride: Y_{i+1} - phi_i(Y_i) (4 each), guard, reduced impact - x_{j+1 mod n} (3)."""
from flint import arb
from tpoly import TP
import cgr, cgm
from tputil import coeff, unit, const

ONE, ZERO = arb(1), arb(0)


def build(u, gam, n, k, keep=False, D=1):
    B = 4 * k
    nv = B * n + 1
    V = [TP.var(u[i], i, nv, D, ONE) for i in range(B * n)]
    G = TP.var(gam, B * n, nv, D, ONE)
    res, segs = [], []
    for st in range(n):
        o = B * st
        T = V[o + 3]
        Tseg = T * (ONE / k)
        Y = [V[o], G * 2 - V[o], V[o + 1], V[o + 2]]
        sg = []
        for j in range(k):
            Yend, pcs = cgm.segment(Y, Tseg, keep)
            sg.append((Y, Yend, pcs))
            if j < k - 1:
                nxt = V[o + 4 + 4 * j: o + 8 + 4 * j]
                res += [Yend[i] - nxt[i] for i in range(4)]
                Y = nxt
            else:
                g = Yend[0] + Yend[1] - G * 2
                xn = cgr.impact(Yend, ONE)
                o2 = B * ((st + 1) % n)
                res += [g] + [xn[i] - V[o2 + i] for i in range(3)]
        segs.append(sg)
    return res, segs


def jac(res, nv):
    return [[coeff(r, unit(j, nv)) for j in range(nv)] for r in res]


def stride_DP(sg, o, k, nv):
    """3x3 reduced Jacobian of one stride over the box (block offset o)."""
    M = None
    for j in range(k):
        Ys, Ye, _ = sg[j]
        if j == 0:
            M = [[coeff(Ye[i], unit(o + c, nv)) for c in (0, 1, 2, 3)] for i in range(4)]
        else:
            idx = [o + 4 + 4 * (j - 1) + i for i in range(4)]
            Jy = [[coeff(Ye[i], unit(c, nv)) for c in idx] for i in range(4)]
            JT = [coeff(Ye[i], unit(o + 3, nv)) for i in range(4)]
            M = [[sum((Jy[i][l] * M[l][c] for l in range(4)), ZERO) + (JT[i] if c == 3 else ZERO) for c in range(4)] for i in range(4)]
    Ye = sg[-1][1]
    Yl = [TP(dict([((0, 0, 0, 0), const(Ye[i]))] + [(unit(c, 4), M[i][c]) for c in range(4)]), 4, 1) for i in range(4)]
    g = Yl[0] + Yl[1]
    xn = cgr.impact(Yl, ONE)
    gT = coeff(g, unit(3, 4))
    return [[coeff(xn[i], unit(j, 4)) - coeff(xn[i], unit(3, 4)) * coeff(g, unit(j, 4)) / gT for j in range(3)] for i in range(3)]


def monodromy(segs, n, k):
    nv = 4 * k * n + 1
    A = None
    for st in range(n):
        D = stride_DP(segs[st], 4 * k * st, k, nv)
        A = D if A is None else [[sum((D[i][l] * A[l][j] for l in range(3)), ZERO) for j in range(3)] for i in range(3)]
    return A


# ---------- monodromy as a degree-1 TP (needs segments built with D=2) ----------
from tputil import deriv, truncate


def _ext(X, extra):
    """Extend TP variable tuples by `extra` zeros."""
    return TP({e + (0,) * extra: v for e, v in X.c.items()}, X.n + extra, X.D)


def _drop(X, extra):
    return TP({e[:-extra]: v for e, v in X.c.items() if not any(e[-extra:])}, X.n - extra, X.D)


def stride_DP_tp(sg, o, k, nv):
    M = None
    for j in range(k):
        Ys, Ye, _ = sg[j]
        if j == 0:
            M = [[truncate(deriv(Ye[i], o + c), 1) for c in (0, 1, 2, 3)] for i in range(4)]
        else:
            idx = [o + 4 + 4 * (j - 1) + i for i in range(4)]
            Jy = [[truncate(deriv(Ye[i], c), 1) for c in idx] for i in range(4)]
            JT = [truncate(deriv(Ye[i], o + 3), 1) for i in range(4)]
            newM = []
            for i in range(4):
                row = []
                for c in range(4):
                    acc = Jy[i][0] * M[0][c]
                    for l in (1, 2, 3):
                        acc = acc + Jy[i][l] * M[l][c]
                    if c == 3:
                        acc = acc + JT[i]
                    row.append(truncate(acc, 1))
                newM.append(row)
            M = newM
    Ye = sg[-1][1]
    # impact Jacobian w.r.t. the end state, as degree-1 TPs in the global variables
    Yx = [_ext(truncate(Ye[i], 1), 4) + TP.var(ZERO, nv + i, nv + 4, 2, ONE) for i in range(4)]
    Yx = [TP(y.c, nv + 4, 2) for y in Yx]
    xn = cgr.impact(Yx, ONE)
    DI = [[truncate(_drop(truncate(deriv(xn[i], nv + l), 1), 4), 1) for l in range(4)] for i in range(3)]

    def mv(Rw, col):
        acc = Rw[0] * M[0][col]
        for l in (1, 2, 3):
            acc = acc + Rw[l] * M[l][col]
        return truncate(acc, 1)
    gx = [truncate(M[0][c] + M[1][c], 1) for c in range(4)]
    igT = cgr.recip(gx[3], ONE)
    A = [[None] * 3 for _ in range(3)]
    for i in range(3):
        xT = mv(DI[i], 3)
        for j in range(3):
            A[i][j] = truncate(mv(DI[i], j) - xT * gx[j] * igT, 1)
    return A


def monodromy_tp(segs, n, k):
    nv = 4 * k * n + 1
    A = None
    for st in range(n):
        D = stride_DP_tp(segs[st], 4 * k * st, k, nv)
        if A is None:
            A = D
        else:
            A = [[truncate(D[i][0] * A[0][j] + D[i][1] * A[1][j] + D[i][2] * A[2][j], 1) for j in range(3)] for i in range(3)]
    return A


# ---------- reduced stride Jacobian as a degree-q TP (segments built with D = q+1) ----------
def stride_DP_tpq(sg, o, k, nv, q):
    M = None
    for j in range(k):
        Ys, Ye, _ = sg[j]
        if j == 0:
            M = [[truncate(deriv(Ye[i], o + c), q) for c in (0, 1, 2, 3)] for i in range(4)]
        else:
            idx = [o + 4 + 4 * (j - 1) + i for i in range(4)]
            Jy = [[truncate(deriv(Ye[i], c), q) for c in idx] for i in range(4)]
            JT = [truncate(deriv(Ye[i], o + 3), q) for i in range(4)]
            newM = []
            for i in range(4):
                row = []
                for c in range(4):
                    acc = Jy[i][0] * M[0][c]
                    for l in (1, 2, 3):
                        acc = acc + Jy[i][l] * M[l][c]
                    if c == 3:
                        acc = acc + JT[i]
                    row.append(truncate(acc, q))
                newM.append(row)
            M = newM
    Ye = sg[-1][1]
    Yx = []
    for i in range(4):
        y = _ext(truncate(Ye[i], q), 4)
        c = dict(y.c)
        c[unit(nv + i, nv + 4)] = ONE
        Yx.append(TP(c, nv + 4, q + 1))
    xn = cgr.impact(Yx, ONE)
    DI = [[truncate(_drop(truncate(deriv(xn[i], nv + l), q), 4), q) for l in range(4)] for i in range(3)]

    def mv(Rw, col):
        acc = Rw[0] * M[0][col]
        for l in (1, 2, 3):
            acc = acc + Rw[l] * M[l][col]
        return truncate(acc, q)
    gx = [truncate(M[0][c] + M[1][c], q) for c in range(4)]
    igT = cgr.recip(gx[3], ONE)
    A = [[None] * 3 for _ in range(3)]
    for i in range(3):
        xT = mv(DI[i], 3)
        for j in range(3):
            A[i][j] = truncate(mv(DI[i], j) - xT * gx[j] * igT, q)
    return A
