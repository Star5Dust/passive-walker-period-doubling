# -*- coding: utf-8 -*-
"""Period-2 branch near the first period-doubling point: amplitude a in [0, a1], b = a^2.

Free-time stride map Psi(w, gamma), w = (theta0, thetadot0, T), E = diag(1, 1, 0).  Period-2 gait:
Psi(w0) = E w1, Psi(w1) = E w0 with w0 = m + a d, w1 = m - a d, d = (1, d2, d3).  Eigenvector/multiplier of the
two-stride map: u0 = e + a f, u1 = e - a f, multiplier lambda^2, with the regularising substitution
        e = d + b eps  (eps = (0, eps2, eps3)),      lambda = -1 + b ell.
Unknown Z = (m1, m2, m3, d2, d3, gamma, eps2, eps3, f1, f2, f3, ell), parameter b in [0, b1]:
   S   = PsiAvg - E m                                                   = 0
   A   = PsiDif + E d                                                   = 0
   E1~ = Q + (Av + E) eps - ell E d - b ell E eps + Df f                = 0
   E2  = Df (d + b eps) + (Av - E) f + b ell E f                        = 0
 PsiAvg = [Psi(w0)+Psi(w1)]/2,  PsiDif = [Psi(w0)-Psi(w1)]/(2a),  Av = [DPsi(w0)+DPsi(w1)]/2,
 Df = [DPsi(w0)-DPsi(w1)]/(2a),  Q = (Av d - PsiDif)/b.   (E1~ = (E1 - A)/b, E1 = Av e + b Df f - lambda E e.)
All of these are even in a; they are expanded in b with tensors T_k = D^k Psi at m (exact polynomial
arithmetic in b, class arb_poly) and Lagrange remainders with tensors TH_k enclosed on the hull
{m + t a d : |t| <= 1}:
   PsiAvg = T0 + (b/2) T2[d,d] + (b^2/24) TH4[d^4]          PsiDif = T1 d + (b/6) T3[d^3] + (b^2/120) TH5[d^5]
   Av     = T1 + (b/2) T3[d,d] + (b^2/24) TH5[d^4]          Df     = T2[d] + (b/6) T4[d^3] + (b^2/120) TH6[d^5]
   Q      = (1/3) T3[d^3] + b (TH5[d^5]/24 - TH5[d^5]/120)   etc.
Stability: lambda = -1 + b ell with ell > 0, so lambda^2 < 1 for b in (0, b1].

Krawczyk test in curve coordinates Z = Zh + Z' b + U, preconditioner C(b) = C0 + C1 b:
   K = -C(b) G(Zh + Z' b; b) + [I - C(b) J(Zh + Z' b + U; b)] U   inside int U   for every b in [0, b1].
"""
import sys, json
from math import comb
import numpy as np
from flint import arb, arb_poly
import mkpoly

ONE, ZERO = arb(1), arb(0)
NZ = 12
Ed = [1, 1, 0]
FACT = [1, 1, 2, 6, 24, 120, 720]
BP = arb_poly([0, 1])


def P(x):
    return x if isinstance(x, arb_poly) else arb_poly([x])


def ipow(x, k):
    if k == 0:
        return ONE
    if x.contains(0):
        u = arb(x.abs_upper())
        uk = ONE
        for _ in range(k):
            uk = uk * u
        # even power: [0, u^k];  odd power: [-u^k, u^k]   (arb's own ** returns nan for a zero-centred ball)
        return ZERO.union(uk) if k % 2 == 0 else (-uk).union(uk)
    r = ONE
    for _ in range(k):
        r = r * x
    return r


class Tens:
    def __init__(self, polys):
        self.p = polys

    def d(self, i, js, g=0):
        n = [0, 0, 0]
        for j in js:
            n[j] += 1
        c = self.p[i].get((n[0], n[1], g, n[2]))
        if c is None:
            return None
        return c * (FACT[n[0]] * FACT[n[1]] * FACT[n[2]] * FACT[g])

    def form(self, vecs, g=0, free=0, zero=ZERO):
        k = len(vecs)

        def contr(i, fixed):
            acc = zero
            idx = [0] * k
            while True:
                term = self.d(i, list(idx) + list(fixed), g)
                if term is not None:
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
        return [[contr(i, [j]) for j in range(3)] for i in range(3)]


class TM:
    def __init__(self, fpoint, fbox):
        self.Pc, _ = mkpoly.load(fpoint)
        self.Pb, self.meta = mkpoly.load(fbox)
        self.D = self.meta['D']
        self.x0 = [arb(mkpoly.M0[0]), arb(mkpoly.M0[1]), arb(mkpoly.G0), arb(mkpoly.M0[2])]   # (th0, thd0, gamma, T)
        r = self.meta['rad']
        self.dom = [arb(0, r[0]), arb(0, r[1]), arb(0, self.meta['rg']), arb(0, r[2])]

    def tensors(self, m, g, Dout, poly=False):
        """Taylor coefficients of Psi at the base point (m, g) (arb boxes, or arb_poly in b if poly)."""
        x = [m[0], m[1], g, m[2]]
        if poly:
            Delta = [P(x[j]) - self.x0[j] for j in range(4)]
            pw = []
            for j in range(4):
                L = [arb_poly([1])]
                for k in range(self.D):
                    L.append(L[-1] * Delta[j])
                pw.append(L)
        else:
            Delta = [x[j] - self.x0[j] for j in range(4)]
            for j in range(4):
                if not self.dom[j].contains(Delta[j]):
                    raise RuntimeError("base point outside the Taylor-model domain")
            pw = [[ipow(Delta[j], k) for k in range(self.D + 1)] for j in range(4)]
        polys = []
        for i in range(3):
            out = {}
            for al, c0 in self.Pc[i].c.items():
                c = self.Pb[i].c[al] if sum(al) == self.D else c0
                for b0 in range(min(al[0], Dout) + 1):
                    p0 = pw[0][al[0] - b0] * (c * comb(al[0], b0))
                    for b1 in range(min(al[1], Dout - b0) + 1):
                        p1 = p0 * pw[1][al[1] - b1] * comb(al[1], b1)
                        for b2 in range(min(al[2], Dout - b0 - b1) + 1):
                            p2 = p1 * pw[2][al[2] - b2] * comb(al[2], b2)
                            for b3 in range(min(al[3], Dout - b0 - b1 - b2) + 1):
                                t = p2 * pw[3][al[3] - b3] * comb(al[3], b3)
                                be = (b0, b1, b2, b3)
                                out[be] = out[be] + t if be in out else t
            polys.append(out)
        return Tens(polys)


def unpack(Z, one, zero):
    m = Z[0:3]; d = [one, Z[3], Z[4]]; g = Z[5]; ep = [zero, Z[6], Z[7]]; f = Z[8:11]; ell = Z[11]
    return m, d, g, ep, f, ell


def madd(*Ms):
    return [[sum((M[i][j] for M in Ms[1:]), Ms[0][i][j]) for j in range(3)] for i in range(3)]


def vadd(*Vs):
    return [sum((V[i] for V in Vs[1:]), Vs[0][i]) for i in range(3)]


def msc(M, s):
    return [[M[i][j] * s for j in range(3)] for i in range(3)]


def vsc(V, s):
    return [V[i] * s for i in range(3)]


def mv3(M, v):
    return [M[i][0] * v[0] + M[i][1] * v[1] + M[i][2] * v[2] for i in range(3)]


def build(Zp, T, TH, ZI, bpoly, withJ=True):
    """Zp: 12 arb_poly in s = b - bm (bpoly = bm + s); T: tensors at m(b) (arb_poly coefficients); TH: hull tensors (arb);
    ZI: 12 arb boxes containing Zp(b) for all b.  Returns G (12 arb_poly) and J (12 x 12 arb_poly)."""
    p1, p0 = arb_poly([1]), arb_poly([0])
    m, d, g, ep, f, ell = unpack(Zp, p1, p0)
    mI, dI, gI, epI, fI, ellI = unpack(ZI, ONE, ZERO)
    b = bpoly; b2 = b * b
    half, sixth = arb(1) / 2, arb(1) / 6
    b_2, b_6, b2_24, b2_120 = b * half, b * sixth, b2 * (arb(1) / 24), b2 * (arb(1) / 120)
    F = lambda vecs, gg=0, free=0: T.form(vecs, g=gg, free=free, zero=p0)
    H = lambda vecs, gg=0, free=0: TH.form(vecs, g=gg, free=free)
    PsiAvg = vadd(F([]), vsc(F([d, d]), b_2), vsc(H([dI] * 4), b2_24))
    PsiDif = vadd(F([d]), vsc(F([d] * 3), b_6), vsc(H([dI] * 5), b2_120))
    h5 = H([dI] * 5)
    Q = vadd(vsc(F([d] * 3), arb(1) / 3), [b * (h5[i] / 24 - h5[i] / 120) for i in range(3)])
    Av = madd(F([], free=1), msc(F([d, d], free=1), b_2), msc(H([dI] * 4, free=1), b2_24))
    T4d3 = F([d] * 3, free=1)
    h6 = H([dI] * 5, free=1)
    Df = madd(F([d], free=1), msc(T4d3, b_6), msc(h6, b2_120))
    G = []
    for i in range(3):
        G.append(PsiAvg[i] - Ed[i] * m[i])
    for i in range(3):
        G.append(PsiDif[i] + Ed[i] * d[i])
    Avep = mv3(Av, ep); Dff_ = mv3(Df, f)
    for i in range(3):
        G.append(Q[i] + Avep[i] + Ed[i] * ep[i] - ell * (Ed[i] * d[i]) - b * ell * (Ed[i] * ep[i]) + Dff_[i])
    e = [d[i] + b * ep[i] for i in range(3)]
    Dfe = mv3(Df, e); Avf = mv3(Av, f)
    for i in range(3):
        G.append(Dfe[i] + Avf[i] - Ed[i] * f[i] + b * ell * (Ed[i] * f[i]))
    if not withJ:
        return G, None
    X = dict(d=(d, dI), ep=(ep, epI), f=(f, fI))
    De, Dde, Dg, Dgd = {}, {}, {}, {}
    for name, (x, xI) in X.items():
        De[name] = madd(F([x], free=1), msc(F([d, d, x], free=1), b_2), msc(H([dI] * 4 + [xI], free=1), b2_24))
        Dde[name] = madd(F([d, x], free=1), msc(H([dI] * 3 + [xI], free=1), b_6))
        Dgd[name] = vadd(F([d, x], 1), vsc(H([dI] * 3 + [xI], 1), b_6))
        if name != 'd':
            Dg[name] = vadd(F([x], 1), vsc(F([d, d, x], 1), b_2), vsc(H([dI] * 4 + [xI], 1), b2_24))
    dmQ = madd(msc(T4d3, arb(1) / 3), [[b * (h6[i][j] / 24 - h6[i][j] / 120) for j in range(3)] for i in range(3)])
    Avg = vadd(F([], 1), vsc(F([d, d], 1), b_2), vsc(H([dI] * 4, 1), b2_24))
    Dg_d = vadd(F([d], 1), vsc(F([d] * 3, 1), b_6), vsc(H([dI] * 5, 1), b2_120))
    h5g = H([dI] * 5, 1)
    dgQ = vadd(vsc(F([d] * 3, 1), arb(1) / 3), [b * (h5g[i] / 24 - h5g[i] / 120) for i in range(3)])
    J = [[p0] * NZ for _ in range(NZ)]
    for i in range(3):
        E = Ed[i]
        r = J[i]                                   # S
        for k in range(3):
            r[k] = Av[i][k] - (1 if (i == k and E) else 0)
        for j in (1, 2):
            r[2 + j] = b * Df[i][j]
        r[5] = Avg[i]
        r = J[3 + i]                               # A
        for k in range(3):
            r[k] = Df[i][k]
        for j in (1, 2):
            r[2 + j] = Av[i][j] + (1 if (i == j and E) else 0)
        r[5] = Dg_d[i]
        r = J[6 + i]                               # E1~
        for k in range(3):
            r[k] = dmQ[i][k] + De['ep'][i][k] + Dde['f'][i][k]
        for j in (1, 2):
            r[2 + j] = Dde['d'][i][j] + b * Dde['ep'][i][j] + De['f'][i][j] - (ell if (i == j and E) else p0)
        r[5] = dgQ[i] + Dg['ep'][i] + Dgd['f'][i]
        for j in (1, 2):
            r[5 + j] = Av[i][j] + ((1 - b * ell) if (i == j and E) else p0)
        for j in range(3):
            r[8 + j] = Df[i][j]
        r[11] = -(E * d[i]) - b * (E * ep[i])
        r = J[9 + i]                               # E2
        for k in range(3):
            r[k] = Dde['d'][i][k] + b * Dde['ep'][i][k] + De['f'][i][k]
        for j in (1, 2):
            r[2 + j] = De['d'][i][j] + b * De['ep'][i][j] + Df[i][j] + b * Dde['f'][i][j]
        r[5] = Dgd['d'][i] + b * Dgd['ep'][i] + Dg['f'][i]
        for j in (1, 2):
            r[5 + j] = b * Df[i][j]
        for j in range(3):
            r[8 + j] = Av[i][j] + ((b * ell - 1) if (i == j and E) else p0)
        r[11] = b * (E * f[i])
    return G, J


def coef(p, k):
    return p[k] if k < p.length() else ZERO


def evalG(tm, Zc, Zp1, U, bm, S, a1, withJ=True):
    """Curve Z(b) = Zc + Zp1 (b - bm) + U,  b = bm + s,  s in S (arb interval).  Zc, Zp1 floats; U radii or None;
    a1 >= sqrt(max b).  Returns G, J as arb_poly in s, the hull box ZI of the tube and the hull of m + t a d."""
    Zpoly = [arb_poly([arb(float(Zc[i])) + (arb(0, U[i]) if U is not None else 0), arb(float(Zp1[i]))]) for i in range(NZ)]
    ZI = [arb(float(Zc[i])) + arb(float(Zp1[i])) * S + (arb(0, U[i]) if U is not None else 0) for i in range(NZ)]
    mI, dI, gI, epI, fI, ellI = unpack(ZI, ONE, ZERO)
    A1 = arb(0, a1)
    hw = [mI[i] + A1 * dI[i] for i in range(3)]
    TH = tm.tensors(hw, gI, 6)
    T = tm.tensors(Zpoly[0:3], Zpoly[5], 5, poly=True)
    G, J = build(Zpoly, T, TH, ZI, arb_poly([bm, 1]), withJ)
    return G, J, ZI, hw


def fl(A):
    return np.array([[float(x.mid()) for x in r] for r in A])


def coefmat(J, k, idx):
    return fl([[coef(J[i][j], k) for j in idx] for i in idx])


def newton(tm, bmf, Z=None, iters=6):
    """Floating-point solution at b = bmf and slope dZ/db."""
    M0, DH, G0 = mkpoly.M0, mkpoly.DH, mkpoly.G0
    if Z is None:
        Z = np.array(M0 + [-DH[1], DH[2], G0, 0.0, 0.0, -23.5, 10.0, -884.6, 1.19e4])
    z = np.zeros(NZ); allidx = list(range(NZ)); bm = arb(bmf); a1 = float(np.sqrt(bmf)) * (1 + 1e-9)
    for it in range(iters + 1):
        G, J, _, _ = evalG(tm, Z, z, None, bm, arb(0), a1)
        g0 = np.array([float(coef(p, 0).mid()) for p in G])
        J0 = coefmat(J, 0, allidx)
        if it == iters:
            break
        Z = Z - np.linalg.solve(J0, g0)
    g1 = np.array([float(coef(p, 1).mid()) for p in G])
    return Z, -np.linalg.solve(J0, g1), float(np.abs(np.linalg.solve(J0, g0)).max())


def peval(p, S):
    v = ZERO
    for k in range(p.length() - 1, -1, -1):
        v = v * S + p[k]
    return v


def krawczyk(G, J, Cp, U, S, idx):
    n = len(idx)
    CG = [sum((Cp[i][j] * G[idx[j]] for j in range(n)), arb_poly([0])) for i in range(n)]
    cg = [peval(p, S) for p in CG]
    Mx = [[None] * n for _ in range(n)]
    for i in range(n):
        for j in range(n):
            pij = sum((Cp[i][k] * J[idx[k]][idx[j]] for k in range(n)), arb_poly([0]))
            Mx[i][j] = (ONE if i == j else ZERO) - peval(pij, S)
    K = [-cg[i] + sum((Mx[i][j] * arb(0, U[idx[j]]) for j in range(n)), ZERO) for i in range(n)]
    ok = all(arb(0, U[idx[i]]).contains_interior(K[i]) for i in range(n))
    return ok, K, cg


def precond(J, idx):
    n = len(idx)
    C0f = np.linalg.inv(coefmat(J, 0, idx))
    C1f = -C0f @ coefmat(J, 1, idx) @ C0f
    return [[arb_poly([arb(float(C0f[i][j])), arb(float(C1f[i][j]))]) for j in range(n)] for i in range(n)]


def run(tm, blo, bhi, verbose=True, Ufac=2.0, name=""):
    """blo, bhi: arb.  Proves: for every b in [blo, bhi] the system has exactly one zero in the tube
    Zc + Zp1 (b - bm) + U (12 unknowns), and the (S, A) subsystem exactly one zero in the first six coordinates."""
    B = blo.union(bhi)
    bm = arb(B.mid()); S = B - bm
    a1 = float(arb(B.upper()).sqrt().upper()) * (1 + 1e-12) if float(B.upper()) > 0 else 0.0
    Zc, Zp1, res = newton(tm, float(bm.mid()))
    allidx = list(range(NZ)); yidx = list(range(6))
    G, J, ZI, hw = evalG(tm, Zc, Zp1, None, bm, S, a1)
    Cp = precond(J, allidx); Cy = precond(J, yidx)
    ok, K, cg = krawczyk(G, J, Cp, [1.0] * NZ, S, allidx)
    U = [Ufac * float(x.abs_upper()) + 1e-17 * max(1.0, abs(Zc[i])) for i, x in enumerate(cg)]
    ok = False
    for attempt in range(4):
        G2, J, ZI, hw = evalG(tm, Zc, Zp1, U, bm, S, a1)
        ok, K, cg = krawczyk(G, J, Cp, U, S, allidx)
        oky, Ky, cgy = krawczyk(G, J, Cy, U, S, yidx)
        if verbose:
            print(name, "attempt", attempt, "full:", ok, " (S,A) subsystem:", oky,
                  " max ratio %.3f / %.3f" % (max(float(K[i].abs_upper()) / U[i] for i in range(NZ)),
                                               max(float(Ky[i].abs_upper()) / U[i] for i in range(6))))
        if ok and oky:
            break
        U = [max(U[i], 2.0 * float(K[i].abs_upper()), 2.0 * float(Ky[i].abs_upper()) if i < 6 else 0.0) for i in range(NZ)]
    out = dict(ok=bool(ok and oky), Zc=list(Zc), Zp1=list(Zp1), U=U, bm=bm, S=S, B=B, a1=a1)
    if out['ok']:
        out['K'] = K
        out['hull'] = hw
        out['ZI'] = ZI
    return out


def tube(R, b):
    """Uniqueness region at parameter b (arb), and the enclosure of the zero there."""
    s = b - R['bm']
    base = [arb(float(R['Zc'][i])) + arb(float(R['Zp1'][i])) * s for i in range(NZ)]
    return base, [base[i] + arb(0, R['U'][i]) for i in range(NZ)], [base[i] + R['K'][i] for i in range(NZ)]
