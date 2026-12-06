# -*- coding: utf-8 -*-
"""Period-doubling of a period-n gait: augmented zero problem (z, gamma) -> (F(z,gamma), q_minus(M)) = 0
verified by a Krawczyk test in dimension 3n+1 at high precision; then the normal-form coefficient of
P^n by composing the n third-order stride polynomials.  Usage: python3 crit_n.py z.npy gamma_guess  (n = len(z) // 3)"""
import sys
import numpy as np
from flint import arb, ctx
import pw2, nf, orbit, crit
from tpoly import TP

ONE, ZERO = arb(1), arb(0)


def Faug(w):
    z, g = w[:-1], w[-1]
    A = orbit.evaluate_orbit(z, g)
    return A['F'] + [A['q']['q_minus']], A


def newton(w, iters=6):
    for _ in range(iters):
        F, _ = Faug(w)
        m = len(w)
        J = [[F[i].d[j] for j in range(m)] for i in range(m)]
        dw = crit.solve_mid(J, [Fi.v for Fi in F])
        w = [arb((w[i] - dw[i]).mid()) for i in range(m)]
    return w, max(abs(float(Fi.v.mid())) for Fi in F)


def krawczyk(w, rad):
    m = len(w)
    F0, _ = Faug(w)
    W = [w[i] + arb(0, rad) for i in range(m)]
    FW, A = Faug(W)
    J = [[FW[i].d[j] for j in range(m)] for i in range(m)]
    C = crit.inverse_mid([[F0[i].d[j] for j in range(m)] for i in range(m)])
    K = []
    for i in range(m):
        acc = w[i] - sum((C[i][j] * F0[j].v for j in range(m)), ZERO)
        for j in range(m):
            mm = (ONE if i == j else ZERO) - sum((C[i][k] * J[k][j] for k in range(m)), ZERO)
            acc += mm * (W[j] - w[j])
        K.append(acc)
    return all(W[i].contains_interior(K[i]) for i in range(m)), K, W, A


def compose(Pout, Pin, x_out):
    """Pout(x_out + d) as TP in d (2 vars embedded in 3), Pin(d) the inner map value (TP, constant = x_out
    up to the enclosure); returns Pout(Pin(d)) expanded around d=0."""
    D = nf.D
    # inner deviation u = Pin - x_out (constant term is ~0)
    u = [Pin[i] - x_out[i] for i in range(2)]
    upow = [[TP.const(ONE, 3, D)], [TP.const(ONE, 3, D)]]
    for i in range(2):
        for k in range(1, D + 1):
            upow[i].append(upow[i][-1] * u[i])
    out = []
    for comp in Pout:
        acc = TP.const(ZERO, 3, D)
        for e, c in comp.c.items():
            acc = acc + upow[0][e[0]] * upow[1][e[1]] * c
        out.append(acc)
    return out


def coefficient_n(xs, Ts, g):
    n = len(xs)
    polys = [nf.stride_poly(xs[k][0], xs[k][1], Ts[k], g)[0] for k in range(n)]
    # P^n around x_0: compose P_{n-1} o ... o P_0 ; P_k expanded around x_k
    total = polys[0]
    for k in range(1, n):
        total = compose(polys[k], total, xs[k])
    return nf_from_poly(total)


def nf_from_poly(Pp):
    hom = nf.hom
    A = [[Pp[i].c.get((1, 0, 0), ZERO), Pp[i].c.get((0, 1, 0), ZERO)] for i in range(2)]
    q = [A[0][1], -ONE - A[0][0]]
    p = [A[1][0], -ONE - A[0][0]]
    pq = p[0] * q[0] + p[1] * q[1]
    p = [p[0] / pq, p[1] / pq]
    Bqq = [2 * hom(Pp[i], 2, q) for i in range(2)]
    a11, a12, a21, a22 = A[0][0] - 1, A[0][1], A[1][0], A[1][1] - 1
    det = a11 * a22 - a12 * a21
    w = [(a22 * Bqq[0] - a12 * Bqq[1]) / det, (-a21 * Bqq[0] + a11 * Bqq[1]) / det]
    qw = [q[0] + w[0], q[1] + w[1]]
    Bqw = [hom(Pp[i], 2, qw) - hom(Pp[i], 2, q) - hom(Pp[i], 2, w) for i in range(2)]
    P3q = [hom(Pp[i], 3, q) for i in range(2)]
    c = p[0] * P3q[0] + p[1] * P3q[1] - (p[0] * Bqw[0] + p[1] * Bqw[1]) / 2
    return dict(c=c, A=A, tr=A[0][0] + A[1][1], det=A[0][0] * A[1][1] - A[0][1] * A[1][0])


if __name__ == "__main__":
    crit.setprec(192, 26, 16)
    nf.integrate.__defaults__ = (26, arb(1) / 16)
    z = list(np.load(sys.argv[1]))
    w = [arb(float(v)) for v in z] + [arb(sys.argv[2])]
    w, res = newton(w, 8)
    print("newton residual", res)
    for r in (1e-30, 1e-27, 1e-24, 1e-20):
        ok, K, W, A = krawczyk(w, r)
        print("radius", r, "ok", ok, "max K rad %.1e" % max(float(k.rad()) for k in K))
        if ok:
            break
    if not ok:
        raise SystemExit("FAILED: no trial radius passed the Krawczyk test")
    Kx = [K[i].intersection(W[i]) for i in range(len(K))]
    n = (len(Kx) - 1) // 3
    print("gamma* in", Kx[-1].str(30))
    for k in range(n):
        print("stride", k, "theta", Kx[3 * k].str(25), "thetadot", Kx[3 * k + 1].str(25), "T", Kx[3 * k + 2].str(25))
    E = orbit.evaluate_orbit(Kx[:-1], Kx[-1])
    print("det M", E['det'].v.str(20), "(other multiplier = -det)")
    xs = [(Kx[3 * k], Kx[3 * k + 1]) for k in range(n)]
    Ts = [Kx[3 * k + 2] for k in range(n)]
    r = coefficient_n(xs, Ts, Kx[-1])
    print("normal form coefficient c in", r['c'].str(15))
    print("tr", r['tr'].str(20), "det", r['det'].str(20))
