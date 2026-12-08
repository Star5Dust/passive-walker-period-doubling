# -*- coding: utf-8 -*-
"""Period-doubling point of a period-n gait of the compass-gait walker.
Augmented system in w = (ts_k, ws_k, wn_k, T_k)_{k<n}, gamma  (dim 4n+1):
  g_k = 0,  Phi_k(z_k) - x_{k+1} = 0,  det(I + M) = 0,  M = DP_{n-1}...DP_0 (3x3 reduced monodromy).
Interval Krawczyk test, then the period-doubling normal-form coefficient c of P^n at the enclosure.
Usage: python3 pdcert.py n w.npy prec"""
import sys, json
import numpy as np
from flint import arb, ctx
from tpoly import TP
import cgr
from tputil import deriv, embed, truncate, const, grad, coeff, unit

ONE, ZERO = arb(1), arb(0)


def gvar(v, i, n, D):
    return TP.var(v, i, n, D, ONE)


def strides_global(w, n, D):
    """Returns residual TPs (global vars, degree D-1) and DP_k (degree D-1)."""
    m = 4 * n + 1
    F, DPs = [None] * (4 * n), []
    for k in range(n):
        z = [w[4 * k], w[4 * k + 1], w[4 * k + 2], w[4 * n], w[4 * k + 3]]
        S = cgr.stride(z, D)
        mp = [4 * k, 4 * k + 1, 4 * k + 2, 4 * n, 4 * k + 3]
        g, Phi = S['g'], S['x']
        kn = (k + 1) % n
        F[4 * k] = truncate(embed(g, mp, m), D - 1)
        for i in range(3):
            F[4 * k + 1 + i] = truncate(embed(Phi[i], mp, m) - gvar(w[4 * kn + i], 4 * kn + i, m, D), D - 1)
        gT = deriv(g, 4)
        igT = cgr.recip(truncate(gT, D - 1), ONE) if D > 1 else TP.const(ONE / const(gT), 5, 0)
        DP = [[None] * 3 for _ in range(3)]
        for i in range(3):
            PT = deriv(Phi[i], 4)
            for j in range(3):
                DP[i][j] = truncate(embed(truncate(deriv(Phi[i], j) - PT * deriv(g, j) * igT, D - 1), mp, m), D - 1)
        DPs.append(DP)
    return F, DPs


def matmul(A, B):
    return [[sum((A[i][k] * B[k][j] for k in range(3)), ZERO * 0 + A[i][0] * 0) for j in range(3)] for i in range(3)]


def mat3(A, B):
    out = [[None] * 3 for _ in range(3)]
    for i in range(3):
        for j in range(3):
            acc = A[i][0] * B[0][j]
            for k in (1, 2):
                acc = acc + A[i][k] * B[k][j]
            out[i][j] = acc
    return out


def det3(A):
    return (A[0][0] * (A[1][1] * A[2][2] - A[1][2] * A[2][1])
            - A[0][1] * (A[1][0] * A[2][2] - A[1][2] * A[2][0])
            + A[0][2] * (A[1][0] * A[2][1] - A[1][1] * A[2][0]))


def monodromy(DPs):
    M = DPs[0]
    for k in range(1, len(DPs)):
        M = mat3(DPs[k], M)
    return M


def qminus(M):
    IM = [[M[i][j] + (ONE if i == j else ZERO) for j in range(3)] for i in range(3)]
    return det3(IM)


def Faug(w, n, D):
    F, DPs = strides_global(w, n, D)
    M = monodromy(DPs)
    return F + [qminus(M)], M


def solve_mid(J, r):
    A = np.array([[float(x.mid()) for x in row] for row in J])
    return np.linalg.solve(A, np.array([float(x.mid()) for x in r]))


def newton(w, n, iters):
    m = 4 * n + 1
    for it in range(iters):
        F, _ = Faug(w, n, 2)
        J = [[coeff(Fi, unit(j, m)) for j in range(m)] for Fi in F]
        dw = solve_mid(J, [const(Fi) for Fi in F])
        w = [arb((w[i] - arb(float(dw[i]))).mid()) if abs(dw[i]) > 1e-15 else w[i] for i in range(m)]
        res = max(abs(float(const(Fi).mid())) for Fi in F)
        print('  newton', it, 'res %.2e' % res, flush=True)
    return w


def newton_hp(w, n, iters):
    """Newton with high-precision update (arb solve via mid-inverse iteration)."""
    m = 4 * n + 1
    for it in range(iters):
        F, _ = Faug(w, n, 2)
        J = [[coeff(Fi, unit(j, m)) for j in range(m)] for Fi in F]
        r = [const(Fi) for Fi in F]
        C = np.linalg.inv(np.array([[float(x.mid()) for x in row] for row in J]))
        Ca = [[arb(float(C[i][j])) for j in range(m)] for i in range(m)]
        # one step of iterative refinement in arb: solve J dw = r
        dw = [sum((Ca[i][j] * r[j] for j in range(m)), ZERO) for i in range(m)]
        for _ in range(4):
            res = [r[i] - sum((J[i][j] * dw[j] for j in range(m)), ZERO) for i in range(m)]
            corr = [sum((Ca[i][j] * res[j] for j in range(m)), ZERO) for i in range(m)]
            dw = [dw[i] + corr[i] for i in range(m)]
        w = [arb((w[i] - dw[i]).mid()) for i in range(m)]
        print('  newton_hp', it, 'res %.2e' % max(abs(float(x.mid())) for x in r), flush=True)
    return w


def krawczyk(w, n, rad):
    m = 4 * n + 1
    F0, _ = Faug(w, n, 1)
    W = [w[i] + arb(0, rad) for i in range(m)]
    FW, MW = Faug(W, n, 2)
    J = [[coeff(Fi, unit(j, m)) for j in range(m)] for Fi in FW]
    # midpoint Jacobian for preconditioner
    Fm, _ = Faug(w, n, 2)
    Jm = [[coeff(Fi, unit(j, m)) for j in range(m)] for Fi in Fm]
    Cf = np.linalg.inv(np.array([[float(x.mid()) for x in row] for row in Jm]))
    C = [[arb(float(Cf[i][j])) for j in range(m)] for i in range(m)]
    f0 = [const(Fi) for Fi in F0]
    K = []
    for i in range(m):
        acc = w[i] - sum((C[i][j] * f0[j] for j in range(m)), ZERO)
        for j in range(m):
            mm = (ONE if i == j else ZERO) - sum((C[i][k] * J[k][j] for k in range(m)), ZERO)
            acc += mm * (W[j] - w[j])
        K.append(acc)
    ok = all(W[i].contains_interior(K[i]) for i in range(m))
    return ok, K, W


# ---------- normal form ----------
def reduced_stride(z, D):
    """Reduced stride map x -> x' as TP in (x0,x1,x2) (vars 0..2 of 5; gamma fixed, T eliminated).
    Expansion point z is the exact (enclosed) periodic point, so the guard has zero constant term."""
    S = cgr.stride(z, D, fixed=(3,))
    g, Phi = S['g'], S['x']
    g = TP({e: v for e, v in g.c.items() if any(e)}, g.n, g.D)      # g(x*,T*) = 0 exactly
    gT = coeff(g, unit(4, 5))
    tau = TP({}, 5, D)
    for _ in range(D + 1):
        r = g.subs_last(tau) if tau.c else TP({e: v for e, v in g.c.items() if e[4] == 0}, 5, D)
        tau = tau - r * (ONE / gT)
        tau = TP({e: v for e, v in tau.c.items() if e[4] == 0}, 5, D)
    out = []
    for i in range(3):
        P = Phi[i].subs_last(tau) if tau.c else Phi[i]
        out.append(TP({e: v for e, v in P.c.items() if e[4] == 0}, 5, D))
    return out, tau


def compose(Pout, Pin, xc):
    """Pout expanded at xc (exact point = Pin constant); returns Pout(Pin) with zero-constant deviation."""
    D = Pout[0].D
    u = [TP({e: v for e, v in (Pin[i]).c.items() if any(e)}, 5, D) for i in range(3)]
    upow = [[TP.const(ONE, 5, D)] for _ in range(3)]
    for i in range(3):
        for k in range(1, D + 1):
            upow[i].append(upow[i][-1] * u[i])
    out = []
    for comp in Pout:
        acc = TP.const(ZERO, 5, D)
        for e, c in comp.c.items():
            acc = acc + upow[0][e[0]] * upow[1][e[1]] * upow[2][e[2]] * c
        out.append(acc)
    return out


def hom(P, k, v):
    acc = ZERO
    for e, c in P.c.items():
        if sum(e) == k:
            t = c
            for i in range(3):
                for _ in range(e[i]):
                    t = t * v[i]
            acc += t
    return acc


def normal_form(Pp):
    A = [[coeff(Pp[i], unit(j, 5)) for j in range(3)] for i in range(3)]
    An = np.array([[float(x.mid()) for x in r] for r in A])
    wv, V = np.linalg.eig(An)
    k = int(np.argmin(np.abs(wv + 1)))
    q0 = np.real(V[:, k]); q0 = q0 / np.linalg.norm(q0)
    wt, U = np.linalg.eig(An.T)
    kk = int(np.argmin(np.abs(wt + 1)))
    p0 = np.real(U[:, kk])
    # rigorous: refine q as exact null vector of (A+I) with q[imax]=1 via solving the 2x2 subsystem
    def nullvec(B, v0):
        i0 = int(np.argmax(np.abs(v0)))
        idx = [j for j in range(3) if j != i0]
        # rows: choose two rows with best conditioning
        best = None
        for rows in ((0, 1), (0, 2), (1, 2)):
            Mf = np.array([[float(B[r][c].mid()) for c in idx] for r in rows])
            cnd = np.linalg.cond(Mf)
            if best is None or cnd < best[0]:
                best = (cnd, rows)
        rows = best[1]
        a11, a12 = B[rows[0]][idx[0]], B[rows[0]][idx[1]]
        a21, a22 = B[rows[1]][idx[0]], B[rows[1]][idx[1]]
        b1, b2 = -B[rows[0]][i0], -B[rows[1]][i0]
        dt = a11 * a22 - a12 * a21
        v = [None] * 3
        v[i0] = ONE
        v[idx[0]] = (b1 * a22 - a12 * b2) / dt
        v[idx[1]] = (a11 * b2 - a21 * b1) / dt
        return v
    B = [[A[i][j] + (ONE if i == j else ZERO) for j in range(3)] for i in range(3)]
    BT = [[B[j][i] for j in range(3)] for i in range(3)]
    q = nullvec(B, q0)
    p = nullvec(BT, p0)
    pq = sum((p[i] * q[i] for i in range(3)), ZERO)
    p = [x / pq for x in p]
    P2q = [hom(Pp[i], 2, q) for i in range(3)]
    Bqq = [2 * x for x in P2q]
    # u = (I - A)^{-1} Bqq  (I - A invertible: eigenvalues of A away from 1)
    IA = [[(ONE if i == j else ZERO) - A[i][j] for j in range(3)] for i in range(3)]
    dI = det3(IA)
    u = []
    for c in range(3):
        Mc = [[(Bqq[i] if j == c else IA[i][j]) for j in range(3)] for i in range(3)]
        u.append(det3(Mc) / dI)
    qu = [q[i] + u[i] for i in range(3)]
    Bqu = [hom(Pp[i], 2, qu) - hom(Pp[i], 2, q) - hom(Pp[i], 2, u) for i in range(3)]
    P3q = [hom(Pp[i], 3, q) for i in range(3)]
    c = sum((p[i] * P3q[i] for i in range(3)), ZERO) + sum((p[i] * Bqu[i] for i in range(3)), ZERO) / 2
    return dict(c=c, A=A, q=q, p=p, detIA=dI)


if __name__ == "__main__":
    n = int(sys.argv[1]); prec = int(sys.argv[3])
    cgr.setprec(prec)
    cgr.CFG['N'] = int(sys.argv[4]) if len(sys.argv) > 4 else 30
    cgr.CFG['H'] = arb(1) / (int(sys.argv[5]) if len(sys.argv) > 5 else 32)
    w0 = np.load(sys.argv[2])
    w = [arb(float(v)) for v in w0]
    w = newton(w, n, 3)
    w = newton_hp(w, n, 3)
    ok = False
    for r in (1e-28, 1e-25, 1e-22, 1e-18, 1e-14):
        ok, K, W = krawczyk(w, n, r)
        print('radius', r, 'ok', ok, 'max K rad %.1e' % max(float(k.rad()) for k in K), flush=True)
        if ok:
            break
    if not ok:
        raise SystemExit('FAILED')
    Kx = [K[i].intersection(W[i]) for i in range(len(K))]
    print('gamma* in', Kx[-1].str(40))
    print('gamma* deg approx', float(Kx[-1].mid()) * 180 / np.pi)
    for k in range(n):
        print('stride', k, [Kx[4 * k + i].str(25) for i in range(4)])
    # normal form of P^n at the enclosure
    polys = []
    for k in range(n):
        z = [Kx[4 * k], Kx[4 * k + 1], Kx[4 * k + 2], Kx[4 * n], Kx[4 * k + 3]]
        P, tau = reduced_stride(z, 3)
        polys.append(P)
    tot = polys[0]
    for k in range(1, n):
        tot = compose(polys[k], tot, None)
    r = normal_form(tot)
    print('A=', [[x.str(12) for x in row] for row in r['A']])
    print('det(I-A)', r['detIA'].str(12))
    print('normal form coefficient c in', r['c'].str(15))
    json.dump(dict(n=n, prec=prec, w=[x.str(60) for x in Kx], c=r['c'].str(20)), open('pd_n%d.json' % n, 'w'), indent=1)
