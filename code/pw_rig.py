# -*- coding: utf-8 -*-
"""
Rigorous (ball-arithmetic) tools for the simplest walking model
(Garcia, Chatterjee, Ruina, Coleman 1998), beta = 0 limit.

Swing-phase ODE (time scaled by sqrt(l/g)):
    theta'' = sin(theta - gamma)
    phi''   = sin(theta - gamma) + theta'^2 sin(phi) - cos(theta - gamma) sin(phi)
Heelstrike surface: h = phi - 2 theta = 0 with theta < 0.
Jump: (theta, theta') -> (-theta, cos(2 theta) theta'),
      phi+ = 2 theta+, phi'+ = (1 - cos(2 theta+)) theta'+.

All quantities are arb balls (python-flint / Arb).  Every enclosure below is
mathematically rigorous provided Arb is correct:
  * a-priori enclosure on each step by the Picard-Lindelof test
        y0 + [0,h] f(B) subset B,
  * Taylor polynomial of degree N at the step start + Lagrange remainder whose
    (N+1)-th coefficient is computed with initial data B.
Extended state (dimension 12): y (4), v1 = dy/dtheta0 (4), v2 = dy/dthetadot0 (4).
"""
from flint import arb, arb_series, ctx

ctx.prec = 160
N = 20                     # Taylor degree
HSTEP = arb(1) / 16         # nominal step


def rhs_series(Y, g, var):
    """Right-hand side on power series. Y: list of arb_series (4 or 12)."""
    th, thd, ph, phd = Y[0], Y[1], Y[2], Y[3]
    s = (th - g).sin(); c = (th - g).cos()
    sp = ph.sin(); cp = ph.cos()
    out = [thd, s, phd, s + thd * thd * sp - c * sp]
    if var:
        a_th = c                         # d(thdd)/dth
        b_th = c + s * sp                # d(phdd)/dth
        b_thd = 2 * thd * sp             # d(phdd)/dthd
        b_ph = thd * thd * cp - c * cp   # d(phdd)/dph
        for k in (4, 8):
            u0, u1, u2, u3 = Y[k], Y[k + 1], Y[k + 2], Y[k + 3]
            out += [u1, a_th * u0, u3, b_th * u0 + b_thd * u1 + b_ph * u2]
        if len(Y) == 16:   # v3 = dy/dgamma, forced
            u0, u1, u2, u3 = Y[12], Y[13], Y[14], Y[15]
            out += [u1, a_th * u0 - c, u3, b_th * u0 + b_thd * u1 + b_ph * u2 - b_th]
    return out


def rhs_point(Y, g, var):
    th, thd, ph, phd = Y[0], Y[1], Y[2], Y[3]
    s = (th - g).sin(); c = (th - g).cos()
    sp = ph.sin(); cp = ph.cos()
    out = [thd, s, phd, s + thd * thd * sp - c * sp]
    if var:
        a_th = c; b_th = c + s * sp; b_thd = 2 * thd * sp; b_ph = thd * thd * cp - c * cp
        for k in (4, 8):
            u0, u1, u2, u3 = Y[k], Y[k + 1], Y[k + 2], Y[k + 3]
            out += [u1, a_th * u0, u3, b_th * u0 + b_thd * u1 + b_ph * u2]
        if len(Y) == 16:
            u0, u1, u2, u3 = Y[12], Y[13], Y[14], Y[15]
            out += [u1, a_th * u0 - c, u3, b_th * u0 + b_thd * u1 + b_ph * u2 - b_th]
    return out


def taylor_coeffs(y, g, n, var):
    """Taylor coefficients 0..n+1 of the solution through y (balls allowed)."""
    ctx.cap = n + 2
    d = len(y)
    Y = [arb_series([v]) for v in y]
    for _ in range(n + 1):
        F = rhs_series(Y, g, var)
        Y = [arb_series([y[i]]) + F[i].integral() for i in range(d)]
    return [[Y[i][k] for k in range(n + 2)] for i in range(d)]


def apriori(y, g, h, var):
    """Box B with y + [0,h] f(B) subset B (Picard-Lindelof)."""
    d = len(y)
    H = arb(0).union(h)
    f0 = rhs_point(y, g, var)
    B = [y[i] + H * f0[i] for i in range(d)]
    for it in range(60):
        Bi = [b + arb(0, 0.05 * float(b.rad()) + 1e-30) for b in B]
        Bi = [arb(0, 0) + b for b in Bi]
        fB = rhs_point(Bi, g, var)
        Bn = [y[i] + H * fB[i] for i in range(d)]
        if all(Bi[i].contains(Bn[i]) for i in range(d)):
            return Bi
        B = [Bi[i].union(Bn[i]) for i in range(d)]
    raise RuntimeError("a-priori enclosure failed")


def poly_eval(C, s, n):
    v = arb(0)
    for k in range(n, -1, -1):
        v = v * s + C[k]
    return v


class Step:
    __slots__ = ("t0", "h", "C", "R")

    def __init__(self, t0, h, C, R):
        self.t0, self.h, self.C, self.R = t0, h, C, R

    def value(self, i, s):
        """Enclosure of component i at local time s (ball, may be an interval subset of [0,h])."""
        return poly_eval(self.C[i], s, N) + self.R[i][N + 1] * s ** (N + 1)


def integrate(y0, g, T, var, keep=False, hstep=HSTEP):
    """Enclose y(T) (T may be a ball). Returns (y(T), list of Steps if keep)."""
    y = list(y0)
    t = arb(0)
    steps = []
    Tlo = arb(T.lower())
    while True:
        rem = Tlo - t
        if (rem > hstep) is True:
            h = hstep
            last = False
        else:
            h = T - t           # interval step (contains [Tlo,Thi]-t)
            last = True
        B = apriori(y, g, h, var)
        C = taylor_coeffs(y, g, N, var)
        R = taylor_coeffs(B, g, N, var)
        ynew = [poly_eval(C[i], h, N) + R[i][N + 1] * h ** (N + 1) for i in range(len(y))]
        if keep:
            steps.append(Step(t, h, C, R))
        if last:
            return ynew, steps
        y = ynew
        t = t + h


def init_state(th0, thd0, var, gvar=False):
    c2 = (2 * th0).cos(); s2 = (2 * th0).sin()
    y = [th0, thd0, 2 * th0, (1 - c2) * thd0]
    if gvar:
        y += [arb(1), arb(0), arb(2), 2 * s2 * thd0]
        y += [arb(0), arb(1), arb(0), 1 - c2]
        y += [arb(0)] * 4                                 # d/dgamma
        return y
    if var:
        y += [arb(1), arb(0), arb(2), 2 * s2 * thd0]      # d/dtheta0
        y += [arb(0), arb(1), arb(0), 1 - c2]            # d/dthetadot0
    return y


def G_and_DG(th0, thd0, T, g, need_D=True):
    """G(theta0, thetadot0, T) = (-theta(T)-theta0, cos(2theta(T))thetadot(T)-thetadot0, phi(T)-2theta(T)).
    Returns G (3 balls) and DG (3x3 balls) and the 2x2 Poincare derivative enclosure DP."""
    y0 = init_state(th0, thd0, need_D)
    yT, _ = integrate(y0, g, T, need_D)
    th, thd, ph, phd = yT[:4]
    c2 = (2 * th).cos(); s2 = (2 * th).sin()
    G = [-th - th0, c2 * thd - thd0, ph - 2 * th]
    if not need_D:
        return G, None, None
    f = rhs_point(yT[:4], g, False)
    cols = [yT[4:8], yT[8:12], f]
    DG = [[None] * 3 for _ in range(3)]
    for j in range(3):
        u = cols[j]
        DG[0][j] = -u[0] - (1 if j == 0 else 0)
        DG[1][j] = -2 * s2 * thd * u[0] + c2 * u[1] - (1 if j == 1 else 0)
        DG[2][j] = u[2] - 2 * u[0]
    # Poincare map derivative: P = jump(y(T(x);x)), h(y(T))=0
    dh_f = f[2] - 2 * f[0]
    DP = [[None] * 2 for _ in range(2)]
    for j in range(2):
        u = cols[j]
        Tx = -(u[2] - 2 * u[0]) / dh_f
        w = [u[i] + f[i] * Tx for i in range(4)]
        DP[0][j] = -w[0]
        DP[1][j] = -2 * s2 * thd * w[0] + c2 * w[1]
    return G, DG, DP


# ---------- small interval linear algebra (3x3) ----------
def mat_inv_float(M):
    import numpy as np
    A = np.array([[float(x.mid()) for x in r] for r in M])
    return np.linalg.inv(A)


def krawczyk(xhat, rad, g, verbose=False):
    """xhat: 3 floats (theta0, thetadot0, T); rad: 3 floats (box radii); g: arb (may be a ball).
    Returns (ok, info). ok=True means: for every gamma in g there is a unique zero of G in X.
    """
    xh = [arb(v) for v in xhat]
    X = [arb(xhat[i], rad[i]) for i in range(3)]
    # G at the centre (with interval gamma)
    Gc, _, _ = G_and_DG(xh[0], xh[1], xh[2], g, need_D=False)
    # Jacobian over the box
    _, DG, DP = G_and_DG(X[0], X[1], X[2], g, need_D=True)
    C = mat_inv_float(DG)
    Ca = [[arb(float(C[i][j])) for j in range(3)] for i in range(3)]
    K = []
    for i in range(3):
        acc = xh[i]
        for j in range(3):
            acc -= Ca[i][j] * Gc[j]
        for j in range(3):
            m = (1 if i == j else 0)
            for k in range(3):
                m = m - Ca[i][k] * DG[k][j]
            acc += m * (X[j] - xh[j])
        K.append(acc)
    inside = all(X[i].contains_interior(K[i]) for i in range(3))
    info = dict(K=K, X=X, DP=DP, G=Gc)
    if verbose:
        print("K radii", [float(k.rad()) for k in K], "X radii", rad, "inside", inside)
    return inside, info


def jury(DP):
    """Return (tr, det, p(1), p(-1)) of the 2x2 interval matrix; both eigenvalues in open unit disc
    iff |det|<1, p(1)=1-tr+det>0, p(-1)=1+tr+det>0."""
    tr = DP[0][0] + DP[1][1]
    det = DP[0][0] * DP[1][1] - DP[0][1] * DP[1][0]
    return tr, det, 1 - tr + det, 1 + tr + det


def G_gamma(th0, thd0, T, g):
    """Mean-value data in gamma: returns (G(x, g), dG/dgamma(x, g)) for x=(th0,thd0,T); g may be a ball."""
    y0 = init_state(th0, thd0, True, gvar=True)
    yT, _ = integrate(y0, g, T, True)
    th, thd, ph, phd = yT[:4]
    c2 = (2 * th).cos(); s2 = (2 * th).sin()
    G = [-th - th0, c2 * thd - thd0, ph - 2 * th]
    u = yT[12:16]
    Gg = [-u[0], -2 * s2 * thd * u[0] + c2 * u[1], u[2] - 2 * u[0]]
    return G, Gg


def krawczyk2(xhat, rad, g, verbose=False):
    """Krawczyk test with the parameter handled by the mean-value form in gamma."""
    xh = [arb(v) for v in xhat]
    X = [arb(xhat[i], rad[i]) for i in range(3)]
    gh = arb(g.mid())
    G0, _ = G_gamma(xh[0], xh[1], xh[2], gh)
    _, Gg = G_gamma(xh[0], xh[1], xh[2], g)
    Gc = [G0[i] + Gg[i] * (g - gh) for i in range(3)]
    _, DG, DP = G_and_DG(X[0], X[1], X[2], g, need_D=True)
    C = mat_inv_float(DG)
    Ca = [[arb(float(C[i][j])) for j in range(3)] for i in range(3)]
    K = []
    dgam = g - gh
    for i in range(3):
        acc = xh[i]
        cg0 = arb(0); cgg = arb(0)
        for j in range(3):
            cg0 += Ca[i][j] * G0[j]
            cgg += Ca[i][j] * Gg[j]
        acc -= cg0 + cgg * dgam          # C*G(xhat,gamma) via mean value form, no dependency loss
        for j in range(3):
            m = (1 if i == j else 0)
            for k in range(3):
                m = m - Ca[i][k] * DG[k][j]
            acc += m * (X[j] - xh[j])
        K.append(acc)
    inside = all(X[i].contains_interior(K[i]) for i in range(3))
    if verbose:
        print("K radii", ["%.2e" % float(k.rad()) for k in K], "X radii", ["%.2e" % r for r in rad], "inside", inside)
    return inside, dict(K=K, X=X, DP=DP, G=Gc)
