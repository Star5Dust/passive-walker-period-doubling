# -*- coding: utf-8 -*-
"""Rigorous stride map of the compass-gait walker (Goswami-Thuilot-Espiau 1998), Arb ball arithmetic.
Nondimensional: leg mass 1, leg length 1, g = 1; hip mass BETA; leg mass at distance A from the foot.
Angles from the vertical, clockwise positive (walking direction +x, slope gamma downhill).
State y = (ts, tn, ws, wn): stance angle, swing angle, their rates.
Stride variables (TP variables): 0 ts0, 1 ws0, 2 wn0, 3 gamma, 4 T (stride time); tn0 = 2 gamma - ts0.
Time rescaled t = T s, s in [0,1]: dy/ds = T f(y).
Output of stride(): TP's (truncated multivariate polynomials, degree DEG) of
  guard  g = ts(T) + tn(T) - 2 gamma
  xnext  = reduced post-impact state (ts+, ws+, wn+) = (tn(T), Qp^{-1} Qm (ws,wn)(T))."""
from flint import arb, arb_series, ctx
from tpoly import TP

NVAR = 5
CFG = dict(N=20, H=arb(1) / 16, DEG=1, prec=128)
PAR = dict(beta=arb(2), a=arb(1) / 2)


def setprec(p):
    ctx.prec = p
    CFG['prec'] = p


def recip(X, one):
    a0, u = X.split()
    i0 = one / a0
    res = TP.const(i0, X.n, X.D)
    p = TP.const(i0, X.n, X.D)
    m = u * (-i0)
    for _ in range(X.D):
        p = p * m
        res = res + p
    return res


def rhs(Y, T, one):
    ts, tn, ws, wn = Y
    a, be = PAR['a'], PAR['beta']
    b = 1 - a
    d = tn - ts
    sd, cd = d.sin(), d.cos()
    mC1 = ts.sin() * (a + be + 1) - wn * wn * sd * b
    W = ws * ws * sd - tn.sin()
    E = sd * sd + (a * a + be)
    iE = recip(E, one)
    accs = (mC1 + cd * W) * iE
    accn = (cd * mC1 + W * (a * a + be + 1)) * iE * (one / b)
    return [T * ws, T * wn, T * accs, T * accn]


def impact(Y, one):
    ts, tn, ws, wn = Y
    a, be = PAR['a'], PAR['beta']
    b = 1 - a
    c = (tn - ts).cos()
    # Qp = [[b c - (a^2+be+1), b (c - b)], [b c, -b^2]] ; Qm = [[a b - (2a+be) c, a b], [a b, 0]]
    p11 = c * b - (a * a + be + 1); p12 = (c - b) * b; p21 = c * b; p22 = -b * b
    m11 = c * (-(2 * a + be)) + a * b; m12 = a * b; m21 = a * b
    r1 = m11 * ws + wn * m12
    r2 = ws * m21
    det = p11 * p22 - p12 * p21
    idet = recip(det, one)
    wsp = (r1 * p22 - p12 * r2) * idet
    wnp = (p11 * r2 - p21 * r1) * idet
    return [tn, wsp, wnp]


def init_vars(z, D, zero, one, fixed=()):
    """z = (ts0, ws0, wn0, gamma, T) as arb. Returns list of TP variables (coeff type arb).
    Variables listed in fixed are constants (no derivative)."""
    return [TP.const(z[i], NVAR, D) if i in fixed else TP.var(z[i], i, NVAR, D, one) for i in range(NVAR)]


def to_series(X):
    return TP({e: arb_series([v]) for e, v in X.c.items()}, X.n, X.D)


def taylor(Y0, gamv, Tv, n):
    """Picard iteration in arb_series: returns list over components of TP with arb_series coeffs (len n+2)."""
    ctx.cap = n + 2
    one = arb_series([1])
    Ys = [to_series(y) for y in Y0]
    Ts = to_series(Tv)
    Y = list(Ys)
    for it in range(n + 1):
        ctx.cap = min(it + 2, n + 2)
        F = rhs(Y, Ts, one)
        Y = [Ys[i] + TP({e: v.integral() for e, v in F[i].c.items()}, NVAR, F[i].D) for i in range(4)]
    return Y


def coef(Yser, k):
    return [TP({e: v[k] for e, v in y.c.items()}, NVAR, y.D) for y in Yser]


def tp_inflate(X, eps_rel, eps_abs):
    return TP({e: v + arb(0, eps_rel * float(v.rad()) + eps_abs) for e, v in X.c.items()}, X.n, X.D)


def tp_contains(A, B):
    for e, v in B.c.items():
        if e not in A.c or not A.c[e].contains(v):
            return False
    return True


def apriori(Y, Tv, h):
    one = arb(1)
    H = arb(0).union(h)
    F0 = rhs(Y, Tv, one)
    Bn = [Y[i] + F0[i] * H for i in range(4)]
    for _ in range(60):
        Bi = [tp_inflate(b, 0.1, 1e-30) for b in Bn]
        # make sure every coefficient of Y is present
        FB = rhs(Bi, Tv, one)
        Bn = [Y[i] + FB[i] * H for i in range(4)]
        if all(tp_contains(Bi[i], Bn[i]) for i in range(4)):
            return Bi
    raise RuntimeError("apriori failed")


def tp_eval_s(Cs, Rn1, s, N):
    """Horner in s on TP coefficient lists; Cs[k] TP, Rn1 TP remainder coefficient."""
    v = Cs[N]
    for k in range(N - 1, -1, -1):
        v = v * s + Cs[k]
    return v + Rn1 * (s ** (N + 1))


class Piece:
    __slots__ = ("s0", "h", "C", "R")

    def __init__(self, s0, h, C, R):
        self.s0, self.h, self.C, self.R = s0, h, C, R


def flow(z, D=None, keep=False, fixed=()):
    """Integrate over s in [0,1]. z: list of 5 arb (may be balls). Returns Y(1) as TP's, pieces."""
    D = CFG['DEG'] if D is None else D
    N, H = CFG['N'], CFG['H']
    one, zero = arb(1), arb(0)
    V = init_vars(z, D, zero, one, fixed)
    ts0, ws0, wn0, gam, Tv = V
    Y = [ts0, gam * 2 - ts0, ws0, wn0]
    s = arb(0)
    pieces = []
    nsteps = int(round(1 / float(H)))
    for k in range(nsteps):
        h = H
        B = apriori(Y, Tv, h)
        Ser = taylor(Y, gam, Tv, N)
        C = [coef(Ser, j) for j in range(N + 1)]            # C[j][i]
        SerB = taylor(B, gam, Tv, N)
        R = coef(SerB, N + 1)
        Ynew = []
        for i in range(4):
            Ci = [C[j][i] for j in range(N + 1)]
            Ynew.append(tp_eval_s(Ci, R[i], h, N))
        if keep:
            pieces.append(Piece(s, h, C, R))
        Y = Ynew
        s = s + h
    return Y, pieces, V


def stride(z, D=None, keep=False, fixed=()):
    Y, pieces, V = flow(z, D, keep, fixed)
    one = arb(1)
    g = Y[0] + Y[1] - V[3] * 2
    xn = impact(Y, one)
    return dict(g=g, x=xn, Y=Y, pieces=pieces, V=V)
