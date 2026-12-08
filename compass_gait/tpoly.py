# -*- coding: utf-8 -*-
"""Truncated multivariate polynomials (total degree <= D) over a coefficient ring that supports
+ - * and .sin() .cos() (arb or arb_series).  Used for third-order derivatives of the flow."""
from itertools import product


def monomials(n, D):
    return [e for e in product(range(D + 1), repeat=n) if sum(e) <= D]


class TP:
    __slots__ = ("c", "n", "D")

    def __init__(self, c, n, D):
        self.c, self.n, self.D = c, n, D      # c: dict exponent tuple -> coefficient

    @staticmethod
    def const(v, n, D):
        return TP({(0,) * n: v}, n, D)

    @staticmethod
    def var(v, i, n, D, one):
        e = [0] * n
        e[i] = 1
        return TP({(0,) * n: v, tuple(e): one}, n, D)

    def __add__(a, b):
        if not isinstance(b, TP):
            c = dict(a.c)
            z = (0,) * a.n
            c[z] = c[z] + b if z in c else b
            return TP(c, a.n, a.D)
        c = dict(a.c)
        for e, v in b.c.items():
            c[e] = c[e] + v if e in c else v
        return TP(c, a.n, a.D)
    __radd__ = __add__

    def __neg__(a):
        return TP({e: -v for e, v in a.c.items()}, a.n, a.D)

    def __sub__(a, b):
        return a + (-b)

    def __rsub__(a, b):
        return (-a) + b

    def __mul__(a, b):
        if not isinstance(b, TP):
            return TP({e: v * b for e, v in a.c.items()}, a.n, a.D)
        c = {}
        D = a.D
        for e1, v1 in a.c.items():
            s1 = sum(e1)
            for e2, v2 in b.c.items():
                if s1 + sum(e2) > D:
                    continue
                e = tuple(x + y for x, y in zip(e1, e2))
                p = v1 * v2
                c[e] = c[e] + p if e in c else p
        return TP(c, a.n, a.D)
    __rmul__ = __mul__

    def split(a):
        z = (0,) * a.n
        a0 = a.c.get(z)
        u = TP({e: v for e, v in a.c.items() if e != z}, a.n, a.D)
        return a0, u

    def _powers(u, D):
        P = [None, u]
        for k in range(2, D + 1):
            P.append(P[-1] * u)
        return P

    def sin(a):
        a0, u = a.split()
        s0, c0 = a0.sin(), a0.cos()
        P = TP._powers(u, a.D)
        # sin(a0+u) = s0 cos u + c0 sin u
        res = TP.const(s0, a.n, a.D)
        fact = 1
        for k in range(1, a.D + 1):
            fact *= k
            # derivative k of sin at a0: sin(a0 + k pi/2)
            dk = [s0, c0, -s0, -c0][k % 4]
            res = res + P[k] * (dk * _inv(fact, s0))
        return res

    def cos(a):
        a0, u = a.split()
        s0, c0 = a0.sin(), a0.cos()
        P = TP._powers(u, a.D)
        res = TP.const(c0, a.n, a.D)
        fact = 1
        for k in range(1, a.D + 1):
            fact *= k
            dk = [c0, -s0, -c0, s0][k % 4]
            res = res + P[k] * (dk * _inv(fact, s0))
        return res

    def get(self, e, zero):
        return self.c.get(tuple(e), zero)

    def subs_last(self, S):
        """Substitute the last variable by polynomial S (in the same variables, S without last var)."""
        n, D = self.n, self.D
        res = None
        Spow = [TP.const(_one_like(S), n, D)]
        for k in range(1, D + 1):
            Spow.append(Spow[-1] * S)
        for e, v in self.c.items():
            k = e[-1]
            e0 = tuple(list(e[:-1]) + [0])
            term = TP({e0: v}, n, D) * Spow[k]
            res = term if res is None else res + term
        return res


def _inv(fact, like):
    from flint import arb
    return arb(1) / fact


def _one_like(S):
    from flint import arb
    return arb(1)
