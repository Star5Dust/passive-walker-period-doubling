# -*- coding: utf-8 -*-
"""Period-n gaits (multiple shooting over n strides).
Unknowns z = (theta_0, thetadot_0, T_0, ..., theta_{n-1}, thetadot_{n-1}, T_{n-1}); parameter gamma.
Equations for each stride k (indices mod n):
  -theta(T_k; x_k) - theta_{k+1} = 0,  cos(2 theta) thetadot (T_k; x_k) - thetadot_{k+1} = 0,
  phi(T_k; x_k) - 2 theta(T_k; x_k) = 0.
Monodromy M = DP(x_{n-1}) ... DP(x_0); Jury quantities of M as Jet1 in the global variables
(z, gamma) [gamma is the last variable]."""
import numpy as np
from flint import arb
import pw2
from jets import Jet1

ONE, ZERO = arb(1), arb(0)


def to_global(J, k, n):
    """Local Jet1 (theta_k, thetadot_k, gamma, T_k) -> global Jet1 (3n + 1 variables)."""
    d = [ZERO] * (3 * n + 1)
    d[3 * k] = J.d[0]; d[3 * k + 1] = J.d[1]; d[3 * k + 2] = J.d[3]; d[3 * n] = J.d[2]
    return Jet1(J.v, d)


def evaluate_orbit(z, g, keep=False):
    n = len(z) // 3
    F, DPs, steps, Hs = [], [], [], []
    for k in range(n):
        E = pw2.evaluate(z[3 * k], z[3 * k + 1], g, z[3 * k + 2], keep=keep)
        steps.append(E['steps'])
        nk = (k + 1) % n
        G = [to_global(Gi, k, n) for Gi in E['G']]
        # G from pw2 contains "- theta_k" and "- thetadot_k" (period-1 form); replace by the next stride's state
        G[0] = G[0] + Jet1(z[3 * k], _unit(3 * k, n)) - Jet1(z[3 * nk], _unit(3 * nk, n))
        G[1] = G[1] + Jet1(z[3 * k + 1], _unit(3 * k + 1, n)) - Jet1(z[3 * nk + 1], _unit(3 * nk + 1, n))
        F += G
        Hs.append(E['DGj'])
        DPs.append([[to_global(E['DP'][i][j], k, n) for j in range(2)] for i in range(2)])
    M = DPs[0]
    for k in range(1, n):
        A = DPs[k]
        M = [[A[i][0] * M[0][j] + A[i][1] * M[1][j] for j in range(2)] for i in range(2)]
    tr = M[0][0] + M[1][1]
    det = M[0][0] * M[1][1] - M[0][1] * M[1][0]
    q = dict(q_plus=1 - tr + det, q_minus=1 + tr + det, q_det=1 - det)
    return dict(F=F, q=q, tr=tr, det=det, steps=steps, H=Hs)


def _unit(i, n):
    d = [ZERO] * (3 * n + 1)
    d[i] = ONE
    return d


def mid_inv(J):
    return np.linalg.inv(np.array([[float(x.mid()) for x in r] for r in J]))


def verify_interval(zhat, rad, glo, ghi):
    """Parametric Krawczyk in dimension 3n with the mean-value form in gamma; Jury quantities by the
    mean-value form along the branch (as in pw2.verify_fast)."""
    m = len(zhat)
    Gam = arb(glo).union(arb(ghi)); gh = arb(Gam.mid()); dg = Gam - gh
    zh = [arb(v) for v in zhat]
    Z = [arb(zhat[i], rad[i]) for i in range(m)]
    A = evaluate_orbit(zh, gh)
    B = evaluate_orbit(Z, Gam, keep=True)
    F0 = [f.v for f in A['F']]
    DF = [[B['F'][i].d[j] for j in range(m)] for i in range(m)]
    Fg = [B['F'][i].d[m] for i in range(m)]
    Cf = mid_inv(DF)
    C = [[arb(float(Cf[i][j])) for j in range(m)] for i in range(m)]
    K, aff = [], []
    for i in range(m):
        cf0 = sum((C[i][j] * F0[j] for j in range(m)), ZERO)
        cfg = sum((C[i][j] * Fg[j] for j in range(m)), ZERO)
        lin = ZERO
        for j in range(m):
            mm = (ONE if i == j else ZERO) - sum((C[i][k] * DF[k][j] for k in range(m)), ZERO)
            lin += mm * (Z[j] - zh[j])
        K.append(zh[i] - cf0 - cfg * dg + lin)
        aff.append((-cf0 + lin, -cfg))
    ok = all(Z[i].contains_interior(K[i]) for i in range(m))
    res = dict(ok=ok, K=K, Z=Z, A=A, B=B)
    if not ok:
        return res
    qs = {}
    for name in ("q_plus", "q_minus", "q_det"):
        grad = B['q'][name].d
        const = A['q'][name].v + sum((grad[i] * aff[i][0] for i in range(m)), ZERO)
        slope = grad[m] + sum((grad[i] * aff[i][1] for i in range(m)), ZERO)
        qs[name] = const + slope * dg
    res['q'] = qs
    res['stable'] = all((qs[k] > 0) is True for k in qs)
    return res


def newton(z, g, iters=4):
    z = [float(v) for v in z]
    m = len(z)
    for _ in range(iters):
        A = evaluate_orbit([arb(v) for v in z], arb(g))
        Fv = np.array([float(f.v.mid()) for f in A['F']])
        J = np.array([[float(f.d[j].mid()) for j in range(m)] for f in A['F']])
        z = list(np.array(z) - np.linalg.solve(J, Fv))
    Fg = np.array([float(f.d[m].mid()) for f in A['F']])
    return z, -np.linalg.solve(J, Fg), float(np.abs(Fv).max()), A
