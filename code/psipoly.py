# -*- coding: utf-8 -*-
"""Taylor polynomial (total degree <= D) of the free-time stride map
     Psi(w, gamma) = ( -theta(T), cos(2 theta(T)) thetadot(T), phi(T) - 2 theta(T) ),   w = (theta0, thetadot0, T),
in the 4 variables (d theta0, d thetadot0, d gamma, s = dT), with ball coefficients.
If the base point is a box, every coefficient encloses the corresponding Taylor coefficient
(partial derivative divided by the factorials) at every point of the box."""
from flint import arb, arb_series, ctx
from tpoly import TP, monomials
import pw2

ONE, ZERO = arb(1), arb(0)


def f_tp(Y, g):
    th, thd, ph, phd = Y
    a = th - g
    s = a.sin(); c = a.cos(); sp = ph.sin()
    return [thd, s, phd, s + thd * thd * sp - c * sp]


class Flow:
    def __init__(self, D, N=12, hstep=arb(1) / 8):
        self.D = D
        self.MON = monomials(3, D)
        self.NM = len(self.MON)
        self.N = N
        self.hstep = hstep

    def flat(self, Ys, zero):
        out = []
        for P in Ys:
            for e in self.MON:
                v = P.c.get(e)
                out.append(zero if v is None else v)
        return out

    def unflat(self, L):
        NM = self.NM
        return [TP({e: L[k * NM + i] for i, e in enumerate(self.MON)}, 3, self.D) for k in range(4)]

    def rhs(self, L, g, zero, one):
        Y = self.unflat(L)
        gj = TP({(0, 0, 0): g, (0, 0, 1): one}, 3, self.D)
        return self.flat(f_tp(Y, gj), zero)

    def taylor(self, y, g, n):
        ctx.cap = n + 2
        zs, os_ = arb_series([0]), arb_series([1])
        gs = arb_series([g])
        d = len(y)
        Y = [arb_series([v]) for v in y]
        for _ in range(n + 1):
            F = self.rhs(Y, gs, zs, os_)
            Y = [arb_series([y[i]]) + F[i].integral() for i in range(d)]
        return [[Y[i][k] for k in range(n + 2)] for i in range(d)]

    def apriori(self, y, g, h):
        d = len(y)
        H = arb(0).union(h)
        f0 = self.rhs(y, g, ZERO, ONE)
        Bn = [y[i] + H * f0[i] for i in range(d)]
        for _ in range(200):
            Bi = [b + arb(0, 0.1 * float(b.rad()) + 1e-30) for b in Bn]
            fB = self.rhs(Bi, g, ZERO, ONE)
            Bn = [y[i] + H * fB[i] for i in range(d)]
            if all(Bi[i].contains(Bn[i]) for i in range(d)):
                return Bi
        raise RuntimeError("a-priori enclosure failed")

    def integrate(self, y0, g, T):
        y = list(y0); t = arb(0); Tlo = arb(T.lower()); N = self.N
        while True:
            if ((Tlo - t) > self.hstep) is True:
                h, last = self.hstep, False
            else:
                h, last = T - t, True
            B = self.apriori(y, g, h)
            C = self.taylor(y, g, N)
            R = self.taylor(B, g, N)
            ynew = [pw2.peval(C[i], h, N) + R[i][N + 1] * h ** (N + 1) for i in range(len(y))]
            if last:
                return ynew
            y = ynew; t = t + h


def psi_poly(th0, thd0, T, g, D=4, N=12, hstep=arb(1) / 8):
    """Returns [Psi_1, Psi_2, Psi_3] as TP in 4 variables (d theta0, d thetadot0, d gamma, s)."""
    fl = Flow(D, N, hstep)
    a = TP({(0, 0, 0): th0, (1, 0, 0): ONE}, 3, D)
    b = TP({(0, 0, 0): thd0, (0, 1, 0): ONE}, 3, D)
    Y0 = [a, b, 2 * a, (1 - (2 * a).cos()) * b]
    yT = fl.unflat(fl.integrate(fl.flat(Y0, ZERO), g, T))
    Y = [TP({(e[0], e[1], e[2], 0): v for e, v in P.c.items()}, 4, D) for P in yT]
    g4 = TP({(0, 0, 0, 0): g, (0, 0, 1, 0): ONE}, 4, D)

    def integ_s(P):
        c = {}
        for e, v in P.c.items():
            if sum(e) + 1 <= D:
                c[(e[0], e[1], e[2], e[3] + 1)] = v / (e[3] + 1)
        return TP(c, 4, D)

    Ys = list(Y)
    for _ in range(D + 1):
        F = f_tp(Ys, g4)
        Ys = [Y[k] + integ_s(F[k]) for k in range(4)]
    return [-Ys[0], (2 * Ys[0]).cos() * Ys[1], Ys[2] - 2 * Ys[0]]


FACT = [1, 1, 2, 6, 24]


class Tensors:
    """Partial derivatives of Psi from the polynomial. w-indices: 0 = theta0, 1 = thetadot0, 2 = T."""

    def __init__(self, polys):
        self.p = polys

    def d(self, i, js, g=0):
        n = [0, 0, 0]
        for j in js:
            n[j] += 1
        e = (n[0], n[1], g, n[2])
        c = self.p[i].c.get(e, ZERO)
        return c * (FACT[n[0]] * FACT[n[1]] * FACT[n[2]] * FACT[g])

    def form(self, vecs, g=0, free=0):
        """D^k Psi [vecs..., (free indices)] : returns nested lists over i (3) and the free w-indices."""
        k = len(vecs)

        def contr(i, fixed):
            # sum over index tuples for vecs
            acc = ZERO
            idx = [0] * k
            while True:
                term = self.d(i, list(idx) + list(fixed), g)
                for t in range(k):
                    term = term * vecs[t][idx[t]]
                acc = acc + term
                t = 0
                while t < k:
                    idx[t] += 1
                    if idx[t] < 3:
                        break
                    idx[t] = 0; t += 1
                if t == k:
                    break
            return acc

        if free == 0:
            return [contr(i, []) for i in range(3)]
        if free == 1:
            return [[contr(i, [j]) for j in range(3)] for i in range(3)]
        raise ValueError
