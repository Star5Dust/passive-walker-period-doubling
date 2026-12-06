# -*- coding: utf-8 -*-
"""Critical point of the first period-doubling as an isolated zero of the augmented map
   F(theta0, thetadot0, gamma, T) = (G_1, G_2, G_3, q_minus),   q_minus = det(DP + I),
verified by a 4-D Krawczyk test (high precision), followed by an enclosure of the
normal-form coefficient on the resulting tiny box."""
import sys
from flint import arb, ctx
import pw2, nf

ONE, ZERO = arb(1), arb(0)
ORDER = (0, 1, 2, 3)    # jet variable order in pw2: theta0, thetadot0, gamma, T


def setprec(prec, N, h):
    ctx.prec = prec
    pw2.N = N
    pw2.HSTEP = arb(1) / h


def Fjets(z):
    E = pw2.evaluate(z[0], z[1], z[2], z[3])
    return E['G'] + [E['q']['q_minus']]


def solve_mid(A, b):
    """Gaussian elimination on midpoints (approximate, used only for Newton / preconditioner)."""
    n = len(b)
    A = [[arb(x.mid()) for x in r] for r in A]
    b = [arb(x.mid()) for x in b]
    for i in range(n):
        piv = max(range(i, n), key=lambda r: abs(float(A[r][i].mid())))
        A[i], A[piv] = A[piv], A[i]; b[i], b[piv] = b[piv], b[i]
        for r in range(i + 1, n):
            m = A[r][i] / A[i][i]
            A[r] = [A[r][k] - m * A[i][k] for k in range(n)]
            b[r] = b[r] - m * b[i]
    x = [ZERO] * n
    for i in range(n - 1, -1, -1):
        x[i] = (b[i] - sum((A[i][k] * x[k] for k in range(i + 1, n)), ZERO)) / A[i][i]
    return [arb(v.mid()) for v in x]


def inverse_mid(A):
    n = len(A)
    cols = [solve_mid(A, [ONE if i == j else ZERO for i in range(n)]) for j in range(n)]
    return [[cols[j][i] for j in range(n)] for i in range(n)]


def newton(z, iters=6):
    for _ in range(iters):
        F = Fjets(z)
        J = [[F[i].d[j] for j in ORDER] for i in range(4)]
        dz = solve_mid(J, [Fi.v for Fi in F])
        z = [arb((z[i] - dz[i]).mid()) for i in range(4)]
    return z, max(abs(float(Fi.v.mid())) for Fi in F)


def krawczyk4(z, rad):
    F0 = Fjets(z)
    Z = [z[i] + arb(0, rad[i]) for i in range(4)]
    FZ = Fjets(Z)
    J = [[FZ[i].d[j] for j in ORDER] for i in range(4)]
    C = inverse_mid([[F0[i].d[j] for j in ORDER] for i in range(4)])
    K = []
    for i in range(4):
        acc = z[i] - sum((C[i][j] * F0[j].v for j in range(4)), ZERO)
        for j in range(4):
            m = (ONE if i == j else ZERO) - sum((C[i][k] * J[k][j] for k in range(4)), ZERO)
            acc += m * (Z[j] - z[j])
        K.append(acc)
    ok = all(Z[i].contains_interior(K[i]) for i in range(4))
    return ok, K, Z, FZ


if __name__ == "__main__":
    prec, N, h = 192, 26, 16
    setprec(prec, N, h)
    nf_N, nf_h = 26, arb(1) / 16
    z = [arb("0.23716586359160488"), arb("-0.23192707642403593"), arb("0.015088437941119491"), arb("3.9124092124805214")]
    z, res = newton(z)
    print("newton residual", res)
    print("centre", [v.str(30) for v in z])
    for r in (1e-40, 1e-35, 1e-30, 1e-25):
        ok, K, Z, FZ = krawczyk4(z, [r] * 4)
        print("radius", r, "ok", ok, "K radii", ["%.1e" % float(k.rad()) for k in K])
        if ok:
            break
    if not ok:
        raise SystemExit("FAILED: no trial radius passed the Krawczyk test")
    Kx = [K[i].intersection(Z[i]) for i in range(4)]
    print("gamma* in", Kx[2].str(30))
    print("theta0* in", Kx[0].str(30)); print("thetadot0* in", Kx[1].str(30)); print("T* in", Kx[3].str(30))
    # other Floquet multiplier = -det(DP) at the critical point
    E = pw2.evaluate(Kx[0], Kx[1], Kx[2], Kx[3])
    print("det DP", E['det'].v.str(20), " (other multiplier = -det)")
    print("d q_minus/d gamma (partial)", E['q']['q_minus'].d[2].str(10))
    # normal-form coefficient
    old = nf.integrate.__defaults__
    nf.integrate.__defaults__ = (nf_N, nf_h)
    r = nf.coefficient(Kx[0], Kx[1], Kx[3], Kx[2])
    print("normal form coefficient c in", r['c'].str(15), " lower", float(r['c'].lower()))
    print("tr", r['tr'].str(20), "det", r['det'].str(20))
