# -*- coding: utf-8 -*-
"""
Second-order (jet) rigorous verifier for the period-1 gait of the simplest walking model.

Variables: x = (theta0, thetadot0) post-heelstrike state, T = step time, gamma = slope.
Integration of the state together with its first and second derivatives with respect to
(theta0, thetadot0, gamma) by an Arb Taylor method (a-priori enclosure + Lagrange remainder).

Outputs, as Jet1 objects in the 4 variables (theta0, thetadot0, gamma, T):
  G  = (-theta(T)-theta0, cos(2theta(T))thetadot(T)-thetadot0, phi(T)-2theta(T))
  the Jury quantities  q_plus = 1 - tr + det,  q_minus = 1 + tr + det,  q_det = 1 - det
of the 2x2 Poincare-map derivative DP (defined by the implicit-time formula at time T).
"""
import numpy as np
from flint import arb, arb_series, ctx
from jets import Jet2, Jet1

ctx.prec = 64
N = 12
HSTEP = arb(1) / 8
NV = 3                         # jet variables: theta0, thetadot0, gamma
M = 1 + NV + NV * (NV + 1) // 2  # entries per jet = 10
ZERO, ONE = arb(0), arb(1)


def f_jets(Y, gj):
    th, thd, ph, phd = Y
    a = th - gj
    s = a.sin(); c = a.cos(); sp = ph.sin()
    return [thd, s, phd, s + thd * thd * sp - c * sp]


def rhs_flat(Yf, gj, zero):
    Y = [Jet2.unflat(Yf[k * M:(k + 1) * M], NV) for k in range(4)]
    F = f_jets(Y, gj)
    out = []
    for J in F:
        out += J.flat()
    return out


def gamma_jet(g, zero, one):
    return Jet2.var(g, 2, NV, zero, one)


def taylor_coeffs(y, g, n):
    ctx.cap = n + 2
    zs = arb_series([0]); os_ = arb_series([1])
    gj = Jet2.var(arb_series([g]), 2, NV, zs, os_)
    d = len(y)
    Y = [arb_series([v]) for v in y]
    for _ in range(n + 1):
        F = rhs_flat(Y, gj, zs)
        Y = [arb_series([y[i]]) + F[i].integral() for i in range(d)]
    return [[Y[i][k] for k in range(n + 2)] for i in range(d)]


def rhs_point(y, g):
    gj = gamma_jet(g, ZERO, ONE)
    return rhs_flat(y, gj, ZERO)


def apriori(y, g, h):
    """Epsilon-inflation: B_{k+1} = inflate(y + [0,h] f(B_k)); stop when y + [0,h] f(B) is contained in B."""
    d = len(y)
    H = arb(0).union(h)
    f0 = rhs_point(y, g)
    Bn = [y[i] + H * f0[i] for i in range(d)]
    for _ in range(100):
        Bi = [b + arb(0, 0.1 * float(b.rad()) + 1e-30) for b in Bn]
        fB = rhs_point(Bi, g)
        Bn = [y[i] + H * fB[i] for i in range(d)]
        if all(Bi[i].contains(Bn[i]) for i in range(d)):
            return Bi
    raise RuntimeError("a-priori enclosure failed")


def peval(C, s, n):
    v = arb(0)
    for k in range(n, -1, -1):
        v = v * s + C[k]
    return v


class Step:
    __slots__ = ("t0", "h", "C", "R")

    def __init__(self, t0, h, C, R):
        self.t0, self.h, self.C, self.R = t0, h, C, R

    def val(self, i, s):
        return peval(self.C[i], s, N) + self.R[i][N + 1] * s ** (N + 1)


def integrate(y0, g, T, keep=False, hstep=HSTEP):
    y = list(y0)
    t = arb(0)
    steps = []
    Tlo = arb(T.lower())
    while True:
        if ((Tlo - t) > hstep) is True:
            h, last = hstep, False
        else:
            h, last = T - t, True
        B = apriori(y, g, h)
        C = taylor_coeffs(y, g, N)
        R = taylor_coeffs(B, g, N)
        ynew = [peval(C[i], h, N) + R[i][N + 1] * h ** (N + 1) for i in range(len(y))]
        if keep:
            steps.append(Step(t, h, C, R))
        if last:
            return ynew, steps
        y = ynew
        t = t + h


def init_jets(th0, thd0):
    a = Jet2.var(th0, 0, NV, ZERO, ONE)
    b = Jet2.var(thd0, 1, NV, ZERO, ONE)
    c2 = (2 * a).cos()
    Y = [a, b, 2 * a, (1 - c2) * b]
    out = []
    for J in Y:
        out += J.flat()
    return out


def evaluate(th0, thd0, g, T, keep=False):
    """Return dict with Jet1 objects (variables theta0, thetadot0, gamma, T) for G (3), q_plus,
    q_minus, q_det, and the integration steps (if keep)."""
    y0 = init_jets(th0, thd0)
    yT, steps = integrate(y0, g, T, keep)
    J = [Jet2.unflat(yT[k * M:(k + 1) * M], NV) for k in range(4)]
    gj = gamma_jet(g, ZERO, ONE)
    F = f_jets(J, gj)                 # d/dt of every jet component at time T
    # Jet1 in 4 variables (theta0, thetadot0, gamma, T)
    Y1 = [Jet1(J[k].v, [J[k].d[0], J[k].d[1], J[k].d[2], F[k].v]) for k in range(4)]
    # U[i][k] = d y_k / d x_i  (i = theta0, thetadot0, gamma)
    U = [[Jet1(J[k].d[i], [J[k].hess(i, 0), J[k].hess(i, 1), J[k].hess(i, 2), F[k].d[i]]) for k in range(4)]
         for i in range(3)]
    g1 = Jet1(g, [ZERO, ZERO, ONE, ZERO])
    th0j = Jet1(th0, [ONE, ZERO, ZERO, ZERO])
    thd0j = Jet1(thd0, [ZERO, ONE, ZERO, ZERO])
    f1 = f_jets(Y1, g1)
    th, thd, ph = Y1[0], Y1[1], Y1[2]
    c2 = (2 * th).cos(); s2 = (2 * th).sin()
    G = [-th - th0j, c2 * thd - thd0j, ph - 2 * th]
    dhf = f1[2] - 2 * f1[0]
    DP = [[None, None], [None, None]]
    for j in range(2):
        u = U[j]
        Tx = (u[2] - 2 * u[0]) / dhf
        w = [u[i] - f1[i] * Tx for i in range(4)]
        DP[0][j] = -w[0]
        DP[1][j] = -2 * s2 * thd * w[0] + c2 * w[1]
    tr = DP[0][0] + DP[1][1]
    det = DP[0][0] * DP[1][1] - DP[0][1] * DP[1][0]
    q = dict(q_plus=1 - tr + det, q_minus=1 + tr + det, q_det=1 - det)
    # Jacobian of G as Jet1 objects: DGj[i][p] = dG_i/dl_p, l = (theta0, thetadot0, gamma, T);
    # its gradient holds the second derivatives of G.
    cols = [U[0], U[1], U[2], f1]
    DGj = [[None] * 4 for _ in range(3)]
    for p in range(4):
        cp = cols[p]
        DGj[0][p] = -cp[0] - (ONE if p == 0 else ZERO)
        DGj[1][p] = -2 * s2 * thd * cp[0] + c2 * cp[1] - (ONE if p == 1 else ZERO)
        DGj[2][p] = cp[2] - 2 * cp[0]
    return dict(G=G, q=q, tr=tr, det=det, DP=DP, steps=steps, yT=Y1, dhf=dhf, DGj=DGj)


def verify_interval(xhat, rad, glo, ghi, check_stability=True, verbose=False):
    """Interval-parameter Krawczyk test on gamma in [glo, ghi] (arb or str).
    xhat=(theta0, thetadot0, T) floats near the fixed point at the midpoint; rad = box radii.
    Returns dict(ok, K, q-enclosures)."""
    G_lo, G_hi = arb(glo), arb(ghi)
    Gam = G_lo.union(G_hi)
    gh = arb(Gam.mid())
    dgam = Gam - gh
    xh = [arb(v) for v in xhat]
    X = [arb(xhat[i], rad[i]) for i in range(3)]
    A = evaluate(xh[0], xh[1], gh, xh[2])                       # centre
    B = evaluate(X[0], X[1], Gam, X[2])                          # box Z = X x Gamma
    G0 = [Gi.v for Gi in A['G']]
    cols = (0, 1, 3)                                             # theta0, thetadot0, T
    DG = [[B['G'][i].d[c] for c in cols] for i in range(3)]
    Gg = [B['G'][i].d[2] for i in range(3)]
    Cf = np.linalg.inv(np.array([[float(x.mid()) for x in r] for r in DG]))
    C = [[arb(float(Cf[i][j])) for j in range(3)] for i in range(3)]
    K, aff, E = [], [], []
    for i in range(3):
        cg0 = sum((C[i][j] * G0[j] for j in range(3)), arb(0))
        cgg = sum((C[i][j] * Gg[j] for j in range(3)), arb(0))
        lin = arb(0)
        for j in range(3):
            m = (ONE if i == j else ZERO) - sum((C[i][k] * DG[k][j] for k in range(3)), arb(0))
            lin += m * (X[j] - xh[j])
        K.append(xh[i] - cg0 - cgg * dgam + lin)
        aff.append((-cg0 + lin, -cgg))        # x*-xhat in  (aff0) + (aff1)*dgam
    ok = all(X[i].contains_interior(K[i]) for i in range(3))
    res = dict(ok=ok, K=K, X=X)
    if verbose:
        print("  K/X radius ratio", ["%.3f" % (float(K[i].rad()) / rad[i]) for i in range(3)], "ok", ok)
    if not ok or not check_stability:
        return res
    # tighten the box to K and re-evaluate the derivative data there
    Kx = [K[i].intersection(X[i]).union(xh[i]) for i in range(3)]   # convex, contains xhat and x*
    B2 = evaluate(Kx[0], Kx[1], Gam, Kx[2], keep=True)
    # recompute the affine description on the tightened box
    aff = []
    for i in range(3):
        cg0 = sum((C[i][j] * G0[j] for j in range(3)), arb(0))
        DG2 = [[B2['G'][k].d[c] for c in cols] for k in range(3)]
        Gg2 = [B2['G'][k].d[2] for k in range(3)]
        cgg = sum((C[i][j] * Gg2[j] for j in range(3)), arb(0))
        lin = arb(0)
        for j in range(3):
            m = (ONE if i == j else ZERO) - sum((C[i][k] * DG2[k][j] for k in range(3)), arb(0))
            lin += m * (Kx[j] - xh[j])
        aff.append((-cg0 + lin, -cgg))
    qs = {}
    for name in ("q_plus", "q_minus", "q_det"):
        q0 = A['q'][name].v
        grad = B2['q'][name].d          # over Z' = K x Gamma, variables (th0, thd0, gamma, T)
        idx = (0, 1, 3)
        const = q0 + sum((grad[idx[i]] * aff[i][0] for i in range(3)), arb(0))
        slope = grad[2] + sum((grad[idx[i]] * aff[i][1] for i in range(3)), arb(0))
        qs[name] = const + slope * dgam
    res['q'] = qs
    res['stable'] = all((qs[n] > 0) is True for n in qs)
    res['B2'] = B2
    res['Kx'] = Kx
    return res


def newton_point(x, g, iters=3):
    """Floating Newton refinement of (theta0, thetadot0, T) using the jet evaluator at a point.
    Returns x and dx/dgamma (floats)."""
    x = list(x)
    for _ in range(iters):
        A = evaluate(arb(x[0]), arb(x[1]), arb(g), arb(x[2]))
        G = np.array([float(v.v.mid()) for v in A['G']])
        D = np.array([[float(A['G'][i].d[c].mid()) for c in (0, 1, 3)] for i in range(3)])
        x = list(np.array(x) - np.linalg.solve(D, G))
    Gg = np.array([float(A['G'][i].d[2].mid()) for i in range(3)])
    return x, -np.linalg.solve(D, Gg), float(np.abs(G).max())


def check_no_early_strike(steps, T, pieces=8, tail=0.25):
    """For every trajectory in the box: on [0, Tlo - tail] each time piece has theta>0 or h<0
    (h = phi - 2 theta); on [Tlo - tail, Thi] h' = phidot - 2 thetadot > 0.
    Also returns enclosure of min over pieces where theta<=0 is possible of h, and max of thetadot."""
    Tlo = arb(T.lower())
    cut = Tlo - tail
    ok = True
    thd_max = None
    for st in steps:
        hh = st.h if (st.h.rad() == 0) else arb(st.h.upper())
        for p in range(pieces):
            s = (hh * p / pieces).union(hh * (p + 1) / pieces)
            tpiece = st.t0 + s
            th = st.val(0, s); thd = st.val(10, s); ph = st.val(20, s); phd = st.val(30, s)
            thd_max = thd if thd_max is None else thd_max.union(thd)
            if (arb(tpiece.upper()) < cut) is True:
                if not ((th > 0) is True or (ph - 2 * th < 0) is True):
                    return False, float(tpiece.mid()), thd_max
            else:
                if not ((phd - 2 * thd > 0) is True):
                    return False, float(tpiece.mid()), thd_max
    return ok, None, thd_max


def verify_fast(xhat, rad, glo, ghi, A=None):
    """Two evaluations per interval: A at the centre (xhat, gamma_mid), B on Z = X x Gamma (kept steps).
    Returns dict(ok, stable, K, q, B, A)."""
    Gam = arb(glo).union(arb(ghi))
    gh = arb(Gam.mid())
    dgam = Gam - gh
    xh = [arb(v) for v in xhat]
    X = [arb(xhat[i], rad[i]) for i in range(3)]
    if A is None:
        A = evaluate(xh[0], xh[1], gh, xh[2])
    B = evaluate(X[0], X[1], Gam, X[2], keep=True)
    G0 = [Gi.v for Gi in A['G']]
    cols = (0, 1, 3)
    DG = [[B['G'][i].d[c] for c in cols] for i in range(3)]
    Gg = [B['G'][i].d[2] for i in range(3)]
    Cf = np.linalg.inv(np.array([[float(x.mid()) for x in r] for r in DG]))
    C = [[arb(float(Cf[i][j])) for j in range(3)] for i in range(3)]
    K, aff = [], []
    for i in range(3):
        cg0 = sum((C[i][j] * G0[j] for j in range(3)), arb(0))
        cgg = sum((C[i][j] * Gg[j] for j in range(3)), arb(0))
        lin = arb(0)
        for j in range(3):
            m = (ONE if i == j else ZERO) - sum((C[i][k] * DG[k][j] for k in range(3)), arb(0))
            lin += m * (X[j] - xh[j])
        K.append(xh[i] - cg0 - cgg * dgam + lin)
        aff.append((-cg0 + lin, -cgg))
    ok = all(X[i].contains_interior(K[i]) for i in range(3))
    res = dict(ok=ok, K=K, X=X, A=A, B=B, Gam=Gam)
    if not ok:
        return res
    qs = {}
    idx = (0, 1, 3)
    for name in ("q_plus", "q_minus", "q_det"):
        q0 = A['q'][name].v
        grad = B['q'][name].d
        const = q0 + sum((grad[idx[i]] * aff[i][0] for i in range(3)), arb(0))
        slope = grad[2] + sum((grad[idx[i]] * aff[i][1] for i in range(3)), arb(0))
        qs[name] = const + slope * dgam
    res['q'] = qs
    res['stable'] = all((qs[n] > 0) is True for n in qs)
    # predictor data for the next interval (floats)
    D = np.array([[float(A['G'][i].d[c].mid()) for c in cols] for i in range(3)])
    Ggf = np.array([float(A['G'][i].d[2].mid()) for i in range(3)])
    Gf = np.array([float(v.mid()) for v in G0])
    res['xnew'] = list(np.array(xhat) - np.linalg.solve(D, Gf))
    res['dx'] = -np.linalg.solve(D, Ggf)
    return res
