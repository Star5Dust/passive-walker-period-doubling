# -*- coding: utf-8 -*-
"""Helpers on TP objects: derivative, embedding into a larger variable set, numeric extraction."""
from flint import arb
from tpoly import TP

ZERO = arb(0)


def coeff(X, e):
    return X.c.get(tuple(e), ZERO)


def unit(i, n):
    e = [0] * n
    e[i] = 1
    return tuple(e)


def deriv(X, i):
    """d/dvar_i, degree D-1 (kept with same D label; harmless)."""
    c = {}
    for e, v in X.c.items():
        if e[i] > 0:
            f = list(e)
            f[i] -= 1
            c[tuple(f)] = v * e[i]
    return TP(c, X.n, X.D)


def embed(X, mapping, n):
    """Rename local variable j -> global mapping[j]."""
    c = {}
    for e, v in X.c.items():
        f = [0] * n
        for j, k in enumerate(e):
            if k:
                f[mapping[j]] += k
        f = tuple(f)
        c[f] = c[f] + v if f in c else v
    return TP(c, n, X.D)


def truncate(X, D):
    return TP({e: v for e, v in X.c.items() if sum(e) <= D}, X.n, D)


def const(X):
    return coeff(X, (0,) * X.n)


def grad(X):
    return [coeff(X, unit(i, X.n)) for i in range(X.n)]
