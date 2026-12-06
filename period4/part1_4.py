# -*- coding: utf-8 -*-
"""Period-4 branch near the second period-doubling point gamma_2*: amplitude a in [0, a1], b = a^2.

Generalisation of part1c.py (period 2 from period 1) to period 4 from period 2.  Free-time stride map
Psi(w, gamma), w = (theta0, thetadot0, T), E = diag(1, 1, 0).  Period-4 gait w_0, w_1, w_2, w_3 with
Psi(w_k) = E w_{k+1} (indices mod 4), written as
     w_0 = m0 + a d0,  w_2 = m0 - a d0,  w_1 = m1 + a d1,  w_3 = m1 - a d1,     d0 = (1, d0_2, d0_3),
so that a = (theta_0 - theta_2)/2.  Lifted Floquet vectors of the four-stride map:
     u_0 = e0 + a f0, u_2 = e0 - a f0, u_1 = e1 + a f1, u_3 = e1 - a f1,
     DPsi(w_0) u_0 = E u_1,  DPsi(w_1) u_1 = lam E u_2,  DPsi(w_2) u_2 = E u_3,  DPsi(w_3) u_3 = lam E u_0,
so lam^2 is a multiplier of P^4.  Regularising substitution  e0 = d0 + b eps0 (eps0 = (0, *, *)),
e1 = d1 + b eps1,  lam = -1 + b ell.
Unknown Z (24): m0 (3), m1 (3), d0_2, d0_3, d1 (3), gamma, eps0_2, eps0_3, eps1 (3), f0 (3), f1 (3), ell.
Per stride k = 0, 1 (base m_k, direction d_k):  Avg_k = [Psi(m+ad)+Psi(m-ad)]/2,  Dif_k = [Psi(m+ad)-Psi(m-ad)]/(2a),
Av_k, Df_k the same for DPsi, Q_k = (Av_k d_k - Dif_k)/b  (all even in a, expanded in b exactly as in part1c.py).
Equations (24):
   S0 = Avg_0 - E m1                     A0 = Dif_0 - E d1
   S1 = Avg_1 - E m0                     A1 = Dif_1 + E d0
   E1_0 = Q_0 + Av_0 eps0 - E eps1 + Df_0 f0
   E2_0 = Df_0 e0 + Av_0 f0 - E f1
   E1_1 = Q_1 + Av_1 eps1 + E eps0 - ell E d0 - b ell E eps0 + Df_1 f1
   E2_1 = Df_1 e1 + Av_1 f1 + lam E f0
(E1_k = [averaged eigen-equation - A-equation]/b, as in part1c.)  At b = 0 the orbit projection (first 12 unknowns)
is the period-2 gait of Theorem C with its lifted two-stride (-1)-eigenvector; the auxiliary unknowns eps, f, ell are
fixed by the remaining equations.  For b > 0 it is the period-4 gait, and in the verified tube (0 < b ell < 1)
ell > 0 gives 0 < lam^2 < 1.
"""
import sys, json
import numpy as np
from flint import arb, arb_poly
import part1c as Q1
from part1c import Tens, coef, peval, krawczyk, precond, coefmat
import mkpoly, mkpoly4

ONE, ZERO = arb(1), arb(0)
NZ = 24
Ed = [1, 1, 0]
IDX = dict(m0=[0, 1, 2], m1=[3, 4, 5], d0=[None, 6, 7], d1=[8, 9, 10], g=11, ep0=[None, 12, 13], ep1=[14, 15, 16],
           f0=[17, 18, 19], f1=[20, 21, 22], ell=23)


class TM4(Q1.TM):
    def __init__(self, K, fpoint, fbox):
        self.Pc, _ = mkpoly.load(fpoint)
        self.Pb, self.meta = mkpoly.load(fbox)
        assert self.meta['K'] == K
        self.D = self.meta['D']
        m = mkpoly4.M0[K]
        self.x0 = [arb(m[0]), arb(m[1]), arb(mkpoly4.G0), arb(m[2])]
        r = self.meta['rad']
        self.dom = [arb(0, r[0]), arb(0, r[1]), arb(0, self.meta['rg']), arb(0, r[2])]


def unpack(Z, one, zero):
    g = lambda key: [Z[i] if i is not None else None for i in IDX[key]]
    m0, m1 = g('m0'), g('m1')
    d0 = [one] + g('d0')[1:]
    d1 = g('d1')
    ep0 = [zero] + g('ep0')[1:]
    ep1 = g('ep1')
    return dict(m0=m0, m1=m1, d0=d0, d1=d1, g=Z[IDX['g']], ep0=ep0, ep1=ep1, f0=g('f0'), f1=g('f1'), ell=Z[IDX['ell']])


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


def block(T, TH, d, dI, xs, b, p0):
    """Expansions in b (formulas of part1c.build) for one stride: T = tensors at m(b) (arb_poly coefficients),
    TH = hull tensors on {m + t a d}, d = direction (arb_poly), dI its box; xs = dict name -> (x, xI)
    for the vectors whose derivative contractions are needed."""
    b2 = b * b
    half, sixth = arb(1) / 2, arb(1) / 6
    b_2, b_6, b2_24, b2_120 = b * half, b * sixth, b2 * (arb(1) / 24), b2 * (arb(1) / 120)
    F = lambda vecs, gg=0, free=0: T.form(vecs, g=gg, free=free, zero=p0)
    H = lambda vecs, gg=0, free=0: TH.form(vecs, g=gg, free=free)
    B = {}
    B['Avg'] = vadd(F([]), vsc(F([d, d]), b_2), vsc(H([dI] * 4), b2_24))
    B['Dif'] = vadd(F([d]), vsc(F([d] * 3), b_6), vsc(H([dI] * 5), b2_120))
    h5 = H([dI] * 5)
    B['Q'] = vadd(vsc(F([d] * 3), arb(1) / 3), [b * (h5[i] / 24 - h5[i] / 120) for i in range(3)])
    B['Av'] = madd(F([], free=1), msc(F([d, d], free=1), b_2), msc(H([dI] * 4, free=1), b2_24))
    T4d3 = F([d] * 3, free=1)
    h6 = H([dI] * 5, free=1)
    B['Df'] = madd(F([d], free=1), msc(T4d3, b_6), msc(h6, b2_120))
    B['dmQ'] = madd(msc(T4d3, arb(1) / 3), [[b * (h6[i][j] / 24 - h6[i][j] / 120) for j in range(3)] for i in range(3)])
    B['Avg_g'] = vadd(F([], 1), vsc(F([d, d], 1), b_2), vsc(H([dI] * 4, 1), b2_24))
    B['Dif_g'] = vadd(F([d], 1), vsc(F([d] * 3, 1), b_6), vsc(H([dI] * 5, 1), b2_120))
    h5g = H([dI] * 5, 1)
    B['dgQ'] = vadd(vsc(F([d] * 3, 1), arb(1) / 3), [b * (h5g[i] / 24 - h5g[i] / 120) for i in range(3)])
    B['De'], B['Dde'], B['Dg'], B['Dgd'] = {}, {}, {}, {}
    for name, (x, xI) in xs.items():
        # De[x]  = D_m (Av x)  = D_d (Df x);   Dde[x] = D_m (Df x) = D_d (Av x) / b
        B['De'][name] = madd(F([x], free=1), msc(F([d, d, x], free=1), b_2), msc(H([dI] * 4 + [xI], free=1), b2_24))
        B['Dde'][name] = madd(F([d, x], free=1), msc(H([dI] * 3 + [xI], free=1), b_6))
        # Dg[x] = d/dgamma (Av x),  Dgd[x] = d/dgamma (Df x)
        B['Dg'][name] = vadd(F([x], 1), vsc(F([d, d, x], 1), b_2), vsc(H([dI] * 4 + [xI], 1), b2_24))
        B['Dgd'][name] = vadd(F([d, x], 1), vsc(H([dI] * 3 + [xI], 1), b_6))
    return B


def build(Zp, Ts, THs, ZI, bpoly, withJ=True):
    p1, p0 = arb_poly([1]), arb_poly([0])
    V = unpack(Zp, p1, p0)
    VI = unpack(ZI, ONE, ZERO)
    b = bpoly
    m0, m1, d0, d1, ep0, ep1, f0, f1, ell = (V[k] for k in ('m0', 'm1', 'd0', 'd1', 'ep0', 'ep1', 'f0', 'f1', 'ell'))
    B0 = block(Ts[0], THs[0], d0, VI['d0'], dict(d=(d0, VI['d0']), ep=(ep0, VI['ep0']), f=(f0, VI['f0'])), b, p0)
    B1 = block(Ts[1], THs[1], d1, VI['d1'], dict(d=(d1, VI['d1']), ep=(ep1, VI['ep1']), f=(f1, VI['f1'])), b, p0)
    lam = b * ell - 1
    e0 = [d0[i] + b * ep0[i] for i in range(3)]
    e1 = [d1[i] + b * ep1[i] for i in range(3)]
    G = [None] * NZ
    Av0ep, Df0f, Df0e, Av0f = mv3(B0['Av'], ep0), mv3(B0['Df'], f0), mv3(B0['Df'], e0), mv3(B0['Av'], f0)
    Av1ep, Df1f, Df1e, Av1f = mv3(B1['Av'], ep1), mv3(B1['Df'], f1), mv3(B1['Df'], e1), mv3(B1['Av'], f1)
    for i in range(3):
        E = Ed[i]
        G[i] = B0['Avg'][i] - E * m1[i]
        G[3 + i] = B0['Dif'][i] - E * d1[i]
        G[6 + i] = B1['Avg'][i] - E * m0[i]
        G[9 + i] = B1['Dif'][i] + E * d0[i]
        G[12 + i] = B0['Q'][i] + Av0ep[i] - E * ep1[i] + Df0f[i]
        G[15 + i] = Df0e[i] + Av0f[i] - E * f1[i]
        G[18 + i] = B1['Q'][i] + Av1ep[i] + E * ep0[i] - ell * (E * d0[i]) - b * ell * (E * ep0[i]) + Df1f[i]
        G[21 + i] = Df1e[i] + Av1f[i] + lam * (E * f0[i])
    if not withJ:
        return G, None
    J = [[p0] * NZ for _ in range(NZ)]

    def put(row0, key, Mat, cols=(0, 1, 2)):
        for i in range(3):
            for j in cols:
                c = IDX[key][j] if isinstance(IDX[key], list) else IDX[key]
                J[row0 + i][c] = J[row0 + i][c] + Mat[i][j]

    def putv(row0, key, vec):
        c = IDX[key]
        for i in range(3):
            J[row0 + i][c] = J[row0 + i][c] + vec[i]

    Em = [[(1 if (i == j and Ed[i]) else 0) * p1 for j in range(3)] for i in range(3)]
    negE = msc(Em, -1)
    # S0
    put(0, 'm0', B0['Av']); put(0, 'm1', negE); put(0, 'd0', msc(B0['Df'], b), (1, 2)); putv(0, 'g', B0['Avg_g'])
    # A0
    put(3, 'm0', B0['Df']); put(3, 'd0', B0['Av'], (1, 2)); put(3, 'd1', negE); putv(3, 'g', B0['Dif_g'])
    # S1
    put(6, 'm1', B1['Av']); put(6, 'm0', negE); put(6, 'd1', msc(B1['Df'], b)); putv(6, 'g', B1['Avg_g'])
    # A1
    put(9, 'm1', B1['Df']); put(9, 'd1', B1['Av']); put(9, 'd0', Em, (1, 2)); putv(9, 'g', B1['Dif_g'])
    for row0, Bk, mk, dk, epk, fk, epother, fother in ((12, B0, 'm0', 'd0', 'ep0', 'f0', 'ep1', 'f1'),
                                                       (18, B1, 'm1', 'd1', 'ep1', 'f1', 'ep0', 'f0')):
        dcols = (1, 2) if dk == 'd0' else (0, 1, 2)
        ecols = (1, 2) if epk == 'ep0' else (0, 1, 2)
        De, Dde, Dg, Dgd = Bk['De'], Bk['Dde'], Bk['Dg'], Bk['Dgd']
        # E1_k:  Q + Av eps + Df f  (+ coupling terms)
        put(row0, mk, madd(Bk['dmQ'], De['ep'], Dde['f']))
        put(row0, dk, madd(Dde['d'], msc(Dde['ep'], b), De['f']), dcols)
        putv(row0, 'g', vadd(Bk['dgQ'], Dg['ep'], Dgd['f']))
        put(row0, epk, Bk['Av'], ecols)
        put(row0, fk, Bk['Df'])
        # E2_k:  Df e + Av f  (+ coupling terms),  e = d + b eps
        r2 = row0 + 3
        put(r2, mk, madd(Dde['d'], msc(Dde['ep'], b), De['f']))
        put(r2, dk, madd(De['d'], msc(De['ep'], b), Bk['Df'], msc(Dde['f'], b)), dcols)
        putv(r2, 'g', vadd(Dgd['d'], vsc(Dgd['ep'], b), Dg['f']))
        put(r2, epk, msc(Bk['Df'], b), ecols)
        put(r2, fk, Bk['Av'])
    # couplings of E1_0, E2_0
    put(12, 'ep1', negE)
    put(15, 'f1', negE)
    # couplings of E1_1:  + E eps0 - ell E d0 - b ell E eps0
    put(18, 'ep0', msc(Em, 1 - b * ell), (1, 2))
    put(18, 'd0', msc(Em, -ell), (1, 2))
    putv(18, 'ell', [-(Ed[i] * d0[i]) - b * (Ed[i] * ep0[i]) for i in range(3)])
    # couplings of E2_1:  + lam E f0
    put(21, 'f0', msc(Em, lam))
    putv(21, 'ell', [b * (Ed[i] * f0[i]) for i in range(3)])
    return G, J


def evalG(tms, Zc, Zp1, U, bm, S, a1, withJ=True):
    Zpoly = [arb_poly([arb(float(Zc[i])) + (arb(0, U[i]) if U is not None else 0), arb(float(Zp1[i]))]) for i in range(NZ)]
    ZI = [arb(float(Zc[i])) + arb(float(Zp1[i])) * S + (arb(0, U[i]) if U is not None else 0) for i in range(NZ)]
    VI = unpack(ZI, ONE, ZERO)
    A1 = arb(0, a1)
    hws, Ts, THs = [], [], []
    for k, (mk, dk) in enumerate((('m0', 'd0'), ('m1', 'd1'))):
        hw = [VI[mk][i] + A1 * VI[dk][i] for i in range(3)]
        hws.append(hw)
        THs.append(tms[k].tensors(hw, VI['g'], 6))       # checks that the hull lies in the Taylor-model domain
        Ts.append(tms[k].tensors([Zpoly[c] for c in IDX[mk]], Zpoly[IDX['g']], 5, poly=True))
    G, J = build(Zpoly, Ts, THs, ZI, arb_poly([bm, 1]), withJ)
    return G, J, ZI, hws


def initial_guess():
    m0, m1 = mkpoly4.M0
    d0, d1 = mkpoly4.DH
    Z = np.zeros(NZ)
    Z[0:3] = m0; Z[3:6] = m1; Z[6:8] = d0[1:]; Z[8:11] = d1; Z[11] = mkpoly4.G0
    return Z


def newton(tms, bmf, Z=None, iters=6):
    if Z is None:
        Z = initial_guess()
    z = np.zeros(NZ); allidx = list(range(NZ)); bm = arb(bmf); a1 = float(np.sqrt(bmf)) * (1 + 1e-9)
    for it in range(iters + 1):
        G, J, _, _ = evalG(tms, Z, z, None, bm, arb(0), a1)
        g0 = np.array([float(coef(p, 0).mid()) for p in G])
        J0 = coefmat(J, 0, allidx)
        if it == iters:
            break
        Z = Z - np.linalg.solve(J0, g0)
    g1 = np.array([float(coef(p, 1).mid()) for p in G])
    return Z, -np.linalg.solve(J0, g1), float(np.abs(np.linalg.solve(J0, g0)).max())


def run(tms, blo, bhi, verbose=True, Ufac=2.0, name="", Z0=None):
    """For every b in [blo, bhi]: exactly one zero of the 24-dim system in the tube Zc + Zp1 (b - bm) + U, and the
    (S, A) subsystem (orbit equations, first 12 unknowns) has exactly one zero in the first 12 coordinates."""
    B = blo.union(bhi)
    bm = arb(B.mid()); S = B - bm
    a1 = float(arb(B.upper()).sqrt().upper()) * (1 + 1e-12) if float(B.upper()) > 0 else 0.0
    Zc, Zp1, res = newton(tms, float(bm.mid()), Z0)
    if verbose:
        print(name, "newton residual %.2e" % res)
    allidx = list(range(NZ)); yidx = list(range(12))
    G, J, ZI, hw = evalG(tms, Zc, Zp1, None, bm, S, a1)
    Cp = precond(J, allidx); Cy = precond(J, yidx)
    ok, K, cg = krawczyk(G, J, Cp, [1.0] * NZ, S, allidx)
    U = [Ufac * float(x.abs_upper()) + 1e-17 * max(1.0, abs(Zc[i])) for i, x in enumerate(cg)]
    ok = oky = False
    for attempt in range(5):
        G2, J, ZI, hw = evalG(tms, Zc, Zp1, U, bm, S, a1)
        ok, K, cg = krawczyk(G, J, Cp, U, S, allidx)
        oky, Ky, cgy = krawczyk(G, J, Cy, U, S, yidx)
        if verbose:
            print(name, "attempt", attempt, "full:", ok, " (S,A) subsystem:", oky,
                  " max ratio %.3f / %.3f" % (max(float(K[i].abs_upper()) / U[i] for i in range(NZ)),
                                               max(float(Ky[i].abs_upper()) / U[i] for i in range(12))))
        if ok and oky:
            break
        U = [max(U[i], 2.0 * float(K[i].abs_upper()), 2.0 * float(Ky[i].abs_upper()) if i < 12 else 0.0) for i in range(NZ)]
    out = dict(ok=bool(ok and oky), Zc=list(Zc), Zp1=list(Zp1), U=U, bm=bm, S=S, B=B, a1=a1)
    if out['ok']:
        out['K'] = K
        out['hull'] = hw
        out['ZI'] = ZI
    return out


def tube(R, b):
    s = b - R['bm']
    base = [arb(float(R['Zc'][i])) + arb(float(R['Zp1'][i])) * s for i in range(NZ)]
    return base, [base[i] + arb(0, R['U'][i]) for i in range(NZ)], [base[i] + R['K'][i] for i in range(NZ)]


if __name__ == "__main__":
    tms = [TM4(0, 'p4/pc6_0.json', 'p4/pb6_0.json'), TM4(1, 'p4/pc6_1.json', 'p4/pb6_1.json')]
    Z, Zp, res = newton(tms, 0.0)
    print("b=0 residual", res)
    print("Z", list(Z))
    print("dZ/db", list(Zp))
