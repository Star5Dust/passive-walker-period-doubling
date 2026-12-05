# -*- coding: utf-8 -*-
"""Forward-mode automatic differentiation (orders 1 and 2) over any ring whose
elements support + - * and .sin() .cos() (arb or arb_series)."""


class Jet2:
    """Value, gradient and Hessian (upper triangle) in n variables."""
    __slots__ = ("v", "d", "s", "n")

    def __init__(self, v, d, s, n):
        self.v, self.d, self.s, self.n = v, d, s, n

    @staticmethod
    def const(v, n, zero):
        return Jet2(v, [zero] * n, [zero] * (n * (n + 1) // 2), n)

    @staticmethod
    def var(v, i, n, zero, one):
        d = [zero] * n
        d[i] = one
        return Jet2(v, d, [zero] * (n * (n + 1) // 2), n)

    def _pairs(self):
        n = self.n
        return [(i, j) for i in range(n) for j in range(i, n)]

    def __add__(a, b):
        if not isinstance(b, Jet2):
            return Jet2(a.v + b, a.d, a.s, a.n)
        return Jet2(a.v + b.v, [x + y for x, y in zip(a.d, b.d)], [x + y for x, y in zip(a.s, b.s)], a.n)
    __radd__ = __add__

    def __neg__(a):
        return Jet2(-a.v, [-x for x in a.d], [-x for x in a.s], a.n)

    def __sub__(a, b):
        return a + (-b)

    def __rsub__(a, b):
        return (-a) + b

    def __mul__(a, b):
        if not isinstance(b, Jet2):
            return Jet2(a.v * b, [x * b for x in a.d], [x * b for x in a.s], a.n)
        n = a.n
        d = [a.d[i] * b.v + a.v * b.d[i] for i in range(n)]
        s = []
        k = 0
        for i in range(n):
            for j in range(i, n):
                s.append(a.s[k] * b.v + a.d[i] * b.d[j] + a.d[j] * b.d[i] + a.v * b.s[k])
                k += 1
        return Jet2(a.v * b.v, d, s, n)
    __rmul__ = __mul__

    def _compose(a, g0, g1, g2):
        n = a.n
        d = [g1 * x for x in a.d]
        s = []
        k = 0
        for i in range(n):
            for j in range(i, n):
                s.append(g1 * a.s[k] + g2 * a.d[i] * a.d[j])
                k += 1
        return Jet2(g0, d, s, n)

    def sin(a):
        sv, cv = a.v.sin(), a.v.cos()
        return a._compose(sv, cv, -sv)

    def cos(a):
        sv, cv = a.v.sin(), a.v.cos()
        return a._compose(cv, -sv, -cv)

    def flat(self):
        return [self.v] + list(self.d) + list(self.s)

    @staticmethod
    def unflat(L, n):
        m = n * (n + 1) // 2
        return Jet2(L[0], list(L[1:1 + n]), list(L[1 + n:1 + n + m]), n)

    def hess(self, i, j):
        if i > j:
            i, j = j, i
        n = self.n
        k = i * n - i * (i - 1) // 2 + (j - i)
        return self.s[k]


class Jet1:
    """Value and gradient in n variables."""
    __slots__ = ("v", "d")

    def __init__(self, v, d):
        self.v, self.d = v, list(d)

    def __add__(a, b):
        if not isinstance(b, Jet1):
            return Jet1(a.v + b, a.d)
        return Jet1(a.v + b.v, [x + y for x, y in zip(a.d, b.d)])
    __radd__ = __add__

    def __neg__(a):
        return Jet1(-a.v, [-x for x in a.d])

    def __sub__(a, b):
        return a + (-b)

    def __rsub__(a, b):
        return (-a) + b

    def __mul__(a, b):
        if not isinstance(b, Jet1):
            return Jet1(a.v * b, [x * b for x in a.d])
        return Jet1(a.v * b.v, [x * b.v + a.v * y for x, y in zip(a.d, b.d)])
    __rmul__ = __mul__

    def __truediv__(a, b):
        if not isinstance(b, Jet1):
            return Jet1(a.v / b, [x / b for x in a.d])
        q = a.v / b.v
        return Jet1(q, [(x - q * y) / b.v for x, y in zip(a.d, b.d)])

    def sin(a):
        c = a.v.cos()
        return Jet1(a.v.sin(), [c * x for x in a.d])

    def cos(a):
        s = a.v.sin()
        return Jet1(a.v.cos(), [-s * x for x in a.d])
