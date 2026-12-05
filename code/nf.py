# -*- coding: utf-8 -*-
"""Rigorous enclosure of the period-doubling normal-form coefficient
   c = <p, P3(q)> - 1/2 <p, B(q, w)>,  w = (A - I)^{-1} B(q, q),
where P(x0 + d) = P(x0) + A d + P2(d) + P3(d) + O(|d|^4) is the Poincare (stride) map, P2, P3 its
homogeneous Taylor parts (P2(q) = B(q,q)/2, P3(q) = C(q,q,q)/6), q, p the right/left eigenvectors
for the eigenvalue -1 with <p, q> = 1.  (Kuznetsov, Elements of Applied Bifurcation Theory, 3rd ed.,
Sect. 4.4/8.? ; for the 1-D map x -> -x + a x^2 + b x^3 it reduces to a^2 + b.)
c > 0  <=>  supercritical: a stable period-2 orbit exists on the side where the fixed point is unstable.
All coefficients are enclosed over the box K x Gamma that contains the critical point."""
from flint import arb, arb_series, ctx
from tpoly import TP, monomials
import pw2

ONE, ZERO = arb(1), arb(0)
D = 3
M2 = monomials(2, D)        # exponents in (d_theta0, d_thetadot0)
NM = len(M2)


def f_tp(Y, g):
    th, thd, ph, phd = Y
    a = th - g
    s = a.sin(); c = a.cos(); sp = ph.sin()
    return [thd, s, phd, s + thd * thd * sp - c * sp]


def flat(Ys):
    out = []
    for P in Ys:
        z = None
        for e in M2:
            v = P.c.get(e)
            if v is None:
                v = P.c[(0, 0)] * 0
            out.append(v)
    return out


def unflat(L):
    return [TP({e: L[k * NM + i] for i, e in enumerate(M2)}, 2, D) for k in range(4)]


def rhs_flat(L, g):
    return flat(f_tp(unflat(L), g))


def taylor_coeffs(y, g, n):
    ctx.cap = n + 2
    gs = arb_series([g])
    d = len(y)
    Y = [arb_series([v]) for v in y]
    for _ in range(n + 1):
        F = rhs_flat(Y, gs)
        Y = [arb_series([y[i]]) + F[i].integral() for i in range(d)]
    return [[Y[i][k] for k in range(n + 2)] for i in range(d)]


def apriori(y, g, h):
    d = len(y)
    H = arb(0).union(h)
    f0 = rhs_flat(y, g)
    Bn = [y[i] + H * f0[i] for i in range(d)]
    for _ in range(100):
        Bi = [b + arb(0, 0.1 * float(b.rad()) + 1e-30) for b in Bn]
        fB = rhs_flat(Bi, g)
        Bn = [y[i] + H * fB[i] for i in range(d)]
        if all(Bi[i].contains(Bn[i]) for i in range(d)):
            return Bi
    raise RuntimeError("a-priori enclosure failed")


def integrate(y0, g, T, N=12, hstep=arb(1) / 8):
    y = list(y0); t = arb(0); Tlo = arb(T.lower())
    while True:
        if ((Tlo - t) > hstep) is True:
            h, last = hstep, False
        else:
            h, last = T - t, True
        B = apriori(y, g, h)
        C = taylor_coeffs(y, g, N)
        R = taylor_coeffs(B, g, N)
        ynew = [pw2.peval(C[i], h, N) + R[i][N + 1] * h ** (N + 1) for i in range(len(y))]
        if last:
            return ynew
        y = ynew; t = t + h


def embed3(P):
    return TP({(e[0], e[1], 0): v for e, v in P.c.items()}, 3, D)


def integ_s(P):
    c = {}
    for e, v in P.c.items():
        if sum(e) + 1 <= D:
            c[(e[0], e[1], e[2] + 1)] = v / (e[2] + 1)
    return TP(c, 3, D)


def stride_poly(th0, thd0, T, g):
    """Third-order Taylor polynomial of the stride map P around (th0, thd0) whose step time is T.
    Returns (P1, P2) as TP in 3 vars (last variable eliminated), and the polynomial S(d)."""
    a = TP.var(th0, 0, 2, D, ONE)
    b = TP.var(thd0, 1, 2, D, ONE)
    Y0 = [a, b, 2 * a, (1 - (2 * a).cos()) * b]
    yT = unflat(integrate(flat(Y0), g, T))
    Y = [embed3(P) for P in yT]
    # Taylor expansion in s = t - T by Picard iteration on polynomials
    Ys = list(Y)
    for _ in range(D + 1):
        F = f_tp(Ys, g)
        Ys = [Y[k] + integ_s(F[k]) for k in range(4)]
    H = Ys[2] - 2 * Ys[0]
    Hs = H.c[(0, 0, 1)]
    S = TP({}, 3, D)
    S.c[(0, 0, 0)] = ZERO
    for _ in range(D + 1):
        HS = H.subs_last(S)
        S = S - HS * (ONE / Hs)
        S = TP({e: v for e, v in S.c.items() if e[2] == 0}, 3, D)
    Th = Ys[0].subs_last(S)
    Thd = Ys[1].subs_last(S)
    P1 = -Th
    P2 = (2 * Th).cos() * Thd
    return [P1, P2], S, H


def hom(P, k, v):
    """Evaluate the homogeneous degree-k part of P (3-var TP with last var absent) at vector v."""
    acc = ZERO
    for e, c in P.c.items():
        if e[2] == 0 and e[0] + e[1] == k:
            acc = acc + c * v[0] ** e[0] * v[1] ** e[1]
    return acc


def coefficient(th0, thd0, T, g):
    Pp, S, H = stride_poly(th0, thd0, T, g)
    A = [[Pp[i].c.get((1, 0, 0), ZERO), Pp[i].c.get((0, 1, 0), ZERO)] for i in range(2)]
    q = [A[0][1], -ONE - A[0][0]]
    p = [A[1][0], -ONE - A[0][0]]
    pq = p[0] * q[0] + p[1] * q[1]
    p = [p[0] / pq, p[1] / pq]
    P2q = [hom(Pp[i], 2, q) for i in range(2)]
    Bqq = [2 * v for v in P2q]
    # (A - I)^{-1}
    a11, a12, a21, a22 = A[0][0] - 1, A[0][1], A[1][0], A[1][1] - 1
    det = a11 * a22 - a12 * a21
    w = [(a22 * Bqq[0] - a12 * Bqq[1]) / det, (-a21 * Bqq[0] + a11 * Bqq[1]) / det]
    qw = [q[0] + w[0], q[1] + w[1]]
    Bqw = [hom(Pp[i], 2, qw) - hom(Pp[i], 2, q) - hom(Pp[i], 2, w) for i in range(2)]
    P3q = [hom(Pp[i], 3, q) for i in range(2)]
    c = p[0] * P3q[0] + p[1] * P3q[1] - (p[0] * Bqw[0] + p[1] * Bqw[1]) / 2
    trA = A[0][0] + A[1][1]
    detA = A[0][0] * A[1][1] - A[0][1] * A[1][0]
    return dict(c=c, A=A, q=q, p=p, tr=trA, det=detA, S0=S.c.get((0, 0, 0)), H0=H.c.get((0, 0, 0)))
