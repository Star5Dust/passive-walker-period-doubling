# -*- coding: utf-8 -*-
"""Local (desingularised) analysis of the period-2 branch at the first period-doubling point.
Multiple shooting, B = 4k unknowns per stride, R1(U, gamma) = period-1 residual (msn.build with n = 1),
E U = (0,...,0, x) (x = U[0:3] placed in the last three rows).
Period-2 gait:  U0 = m + a d,  U1 = m - a d,  d[0] = 1  (a = half-amplitude of theta), b = a^2.
   S(Z, b) = [R1(U0) + R1(U1)] / 2                = 0
   A(Z, b) = [R1(U0) - R1(U1)] / (2a) + 2 E d     = 0,          Z = (m (B), d[1:] (B-1), gamma).
Both are even in a, hence functions of b, and at b = 0 the system is the regular period-doubling system
R1(m) = 0, (D R1(m) + 2E) d = 0.  With H = hull{m + t d : |t| <= a1} and the tensors of R1 enclosed on H:
   S_m in D R1(H),  S_d in b D2R1(H)[d, .],  S_gamma in D_gamma R1(H),          S_b in (1/2) D2R1(H)[d, d]
   A_m in D2R1(H)[d, .],  A_d in D R1(H) + 2E,  A_gamma in D2_{U gamma}R1(H)[d],  A_b in (1/6) D3R1(H)[d, d, d]
(mean-value forms along the segment U1 -> U0; the last one from h(a) = a(f'(a)+f'(-a)) - (f(a)-f(-a)),
h' = a (f''(a) - f''(-a)) in 2 a^2 f'''(H)).
Parametric Krawczyk on Zbox x [0, b1]  =>  for every a in [0, a1] a unique zero Z(a^2) in Zbox.
Stability: Pi(U0, U1, gamma) = det(I - DP(U1) DP(U0)) is symmetric in (U0, U1), Pi = 0 at b = 0, and
   dPi/db = (Pi_00 - Pi_01)(xi)[d, d] + (Pi_U0 + Pi_U1) . m_b + Pi_gamma gamma_b + 2 b (Pi_00 - Pi_01)(xi')[d, d_b]
is shown positive on [0, b1]; the other three Jury conditions are checked on the hull.
Usage: python3 desing.py a1 [out.json]"""
import sys, json, time
import numpy as np
from flint import arb
import cgr, cgm, cgn, msn, sweep1, sweep1m
from tputil import const, coeff, unit, embed
from tpoly import TP

ONE, ZERO = arb(1), arb(0)
cgr.setprec(128)
K = 8
cgm.CFG['N'] = 16
cgm.CFG['H'] = arb(1) / 4
B = 4 * K
NZ = 2 * B
FULL = False


def fm(x):
    return '%.8g +/- %.2g' % (float(x.mid()), float(x.rad()))


def evaluate(m, d, gam, a1, D, keep=False):
    """m, d: lists of B arb; gam arb; a1 float >= 0.  Returns residual TPs on the hull, segments."""
    T = arb(0, a1) if a1 > 0 else ZERO
    cgm.CFG['N'] = 16 if a1 > 0 else 40
    H = [m[i] + T * d[i] for i in range(B)]
    res, segs = msn.build(H, gam, 1, K, keep=keep, D=D)
    return res, segs, H


def assemble(res, d, bint):
    """Jacobian enclosure J (NZ x NZ) and G_b (NZ) from the tensors in res (TPs in B+1 variables)."""
    J = [[ZERO] * NZ for _ in range(NZ)]
    Gb = [ZERO] * NZ
    lin = []
    for i in range(B):
        g1 = [ZERO] * B
        gg = ZERO
        t2 = [ZERO] * B
        ugd = ZERO
        dd = ZERO
        ddd = ZERO
        for e, c in res[i].c.items():
            s = sum(e)
            if s == 1:
                j = e.index(1)
                if j < B:
                    g1[j] = c
                else:
                    gg = c
            elif s == 2:
                idx = [j for j, p in enumerate(e) if p]
                if len(idx) == 1:
                    p = idx[0]
                    if p < B:
                        t2[p] = t2[p] + 2 * c * d[p]
                        dd = dd + c * d[p] * d[p]
                else:
                    p, q = idx
                    if q < B:
                        t2[p] = t2[p] + c * d[q]
                        t2[q] = t2[q] + c * d[p]
                        dd = dd + c * d[p] * d[q]
                    else:
                        ugd = ugd + c * d[p]
            elif s == 3 and e[B] == 0:
                t = c
                for j, p in enumerate(e):
                    for _ in range(p):
                        t = t * d[j]
                ddd = ddd + t
        for j in range(B):
            J[i][j] = g1[j]
            J[B + i][j] = t2[j]
            if j >= 1:
                J[i][B - 1 + j] = bint * t2[j]
                J[B + i][B - 1 + j] = g1[j] + (2 if (i >= B - 3 and j == i - (B - 3)) else 0)
        J[i][NZ - 1] = gg
        J[B + i][NZ - 1] = ugd
        Gb[i] = dd
        Gb[B + i] = ddd
        lin.append(g1)
    return J, Gb, lin


def G_at(res, lin, d):
    """G(Z, 0) from a thin evaluation: S = R1(m), A = DR1(m) d + 2 E d."""
    S = [const(r) for r in res]
    A = []
    for i in range(B):
        acc = sum((lin[i][j] * d[j] for j in range(B)), ZERO)
        if i >= B - 3:
            acc = acc + 2 * d[i - (B - 3)]
        A.append(acc)
    return S + A


def unpack(Z):
    return Z[:B], [ONE] + Z[B:NZ - 1], Z[NZ - 1]


def start():
    """Float starting point from the certified single-shooting PD point."""
    w = json.load(open('pd_n1.json'))['w']
    x = np.array([float(arb(s).mid()) for s in w[:3]])
    g = float(arb(w[4]).mid())
    r = cgn.flow(x, g, full=True)
    T = r[1]
    u = list(x) + [T]
    for j in range(1, K):
        u += list(r[2].sol(j * T / K))
    m = [arb(float(v)) for v in u]
    res, _, _ = evaluate(m, [ZERO] * B, arb(g), 0.0, 1)
    Jf = np.array([[float(coeff(res[i], unit(j, B + 1)).mid()) for j in range(B)] for i in range(B)])
    for i in range(3):
        Jf[B - 3 + i][i] += 2.0
    # null vector with d[0] = 1 : least squares
    sol = np.linalg.lstsq(Jf[:, 1:], -Jf[:, 0], rcond=None)[0]
    d = [1.0] + list(sol)
    return [arb(float(v)) for v in u] + [arb(float(v)) for v in d[1:]] + [arb(g)]


def newton0(Z, iters=5):
    for it in range(iters):
        m, d, g = unpack(Z)
        res, _, _ = evaluate(m, d, g, 0.0, 2)
        J, Gb, lin = assemble(res, d, ZERO)
        G = G_at(res, lin, d)
        Cf = np.linalg.inv(np.array([[float(x.mid()) for x in r] for r in J]))
        C = [[arb(float(Cf[i][j])) for j in range(NZ)] for i in range(NZ)]
        Z = [arb((Z[i] - sum((C[i][j] * G[j] for j in range(NZ)), ZERO)).mid()) for i in range(NZ)]
        print('  newton', it, 'res %.2e' % max(float(abs(x).upper()) for x in G), flush=True)
    return Z, C, Cf, G, Gb


def krawczyk_point(Z, C, rad):
    """Thin (b = 0) Krawczyk test on Z +/- rad."""
    m, d, g = unpack(Z)
    res, _, _ = evaluate(m, d, g, 0.0, 1)
    lin = [[coeff(res[i], unit(j, B + 1)) for j in range(B)] for i in range(B)]
    G = G_at(res, lin, d)
    Zb = [Z[i] + arb(0, rad) for i in range(NZ)]
    mb, db, gb = unpack(Zb)
    resb, _, _ = evaluate(mb, db, gb, 0.0, 2)
    J, _, _ = assemble(resb, db, ZERO)
    Kx = []
    for i in range(NZ):
        acc = -sum((C[i][j] * G[j] for j in range(NZ)), ZERO)
        for j in range(NZ):
            acc += ((ONE if i == j else ZERO) - sum((C[i][l] * J[l][j] for l in range(NZ)), ZERO)) * arb(0, rad)
        Kx.append(acc)
    ok = all(arb(0, rad).contains_interior(Kx[i]) for i in range(NZ))
    return ok, [Z[i] + Kx[i] for i in range(NZ)]


def det3(A):
    return (A[0][0] * (A[1][1] * A[2][2] - A[1][2] * A[2][1])
            - A[0][1] * (A[1][0] * A[2][2] - A[1][2] * A[2][0])
            + A[0][2] * (A[1][0] * A[2][1] - A[1][1] * A[2][0]))


def local_box(Z, C, a1, rZ, verbose=True):
    b1 = a1 * a1
    bint = arb(0).union(arb(a1) ** 2)
    Zbox = [Z[i] + arb(0, rZ[i]) for i in range(NZ)]
    m, d, g = unpack(Z)
    mB, dB, gB = unpack(Zbox)
    # centre residual at b = 0
    res0, seg0, _ = evaluate(m, d, g, 0.0, 1)
    lin0 = [[coeff(res0[i], unit(j, B + 1)) for j in range(B)] for i in range(B)]
    G0 = G_at(res0, lin0, d)
    t0 = time.time()
    resH, segs, H = evaluate(mB, dB, gB, a1, 3, keep=True)
    if verbose:
        print('  hull evaluation D=3: %.0f s, max hull radius %.2e' % (time.time() - t0, max(float(h.rad()) for h in H)), flush=True)
    J, Gb, _ = assemble(resH, dB, bint)
    R = [[(ONE if i == j else ZERO) - sum((C[i][l] * J[l][j] for l in range(NZ)), ZERO) for j in range(NZ)] for i in range(NZ)]
    CG0 = [sum((C[i][j] * G0[j] for j in range(NZ)), ZERO) for i in range(NZ)]
    CGb = [sum((C[i][j] * Gb[j] for j in range(NZ)), ZERO) for i in range(NZ)]
    Kx = [-CG0[i] - CGb[i] * bint + sum((R[i][j] * arb(0, rZ[j]) for j in range(NZ)), ZERO) for i in range(NZ)]
    ok = all(arb(0, rZ[i]).contains_interior(Kx[i]) for i in range(NZ))
    ratio = max(float(abs(Kx[i]).upper()) / rZ[i] for i in range(NZ))
    Rn = max(float(sum((abs(R[i][j]) for j in range(NZ)), ZERO).upper()) for i in range(NZ))
    out = dict(ok=ok, ratio=ratio, Rnorm=Rn, CGb=[float(abs(x).upper()) for x in CGb])
    if verbose:
        print('  Krawczyk ok=%s ratio=%.3f |I-CJ|_inf=%.3g' % (ok, ratio, Rn), flush=True)
    if not ok:
        return out
    # Z_b = -J^{-1} G_b : interval enclosure X with -C G_b + R X inside int X
    x0 = [-v for v in CGb]
    rad = [0.1 * float(abs(v).upper()) + 1e-30 for v in x0]
    Zb = None
    for _ in range(40):
        X = [x0[i] + arb(0, rad[i]) for i in range(NZ)]
        Y = [x0[i] + sum((R[i][j] * X[j] for j in range(NZ)), ZERO) for i in range(NZ)]
        if all(X[i].contains_interior(Y[i]) for i in range(NZ)):
            Zb = Y
            break
        rad = [2 * r for r in rad]
    if Zb is None:
        out['stab'] = 'Z_b solve failed'
        return out
    mb = Zb[:B]
    db = [ZERO] + Zb[B:NZ - 1]
    gb = Zb[NZ - 1]
    out['gamma_b'] = fm(gb)
    out['gamma_b_pos'] = (gb > 0) is True
    if not FULL:
        # reduced stride Jacobian: mean-value form about the thin centre, derivatives enclosed on the hull
        Dpc = msn.stride_DP(seg0[0], 0, K, B + 1)
        DT = msn.stride_DP_tp(segs[0], 0, K, B + 1)
        aint = arb(0).union(arb(a1))
        Kmm = Kx[:B]
        Kg = Kx[NZ - 1]

        def Dp_at(sgn):
            dev = [Kmm[j] + sgn * aint * dB[j] for j in range(B)] + [Kg]
            return [[Dpc[p][q] + sum((coeff(DT[p][q], unit(j, B + 1)) * dev[j] for j in range(B + 1)), ZERO) for q in range(3)] for p in range(3)]
        P0 = Dp_at(1)
        P1 = Dp_at(-1)
        M2 = [[P1[i][0] * P0[0][j] + P1[i][1] * P0[1][j] + P1[i][2] * P0[2][j] for j in range(3)] for i in range(3)]
        Jq = sweep1.jury(M2)
        others = (Jq[1] > 0) is True and (Jq[2] > 0) is True and (Jq[3] > 0) is True
        strike = sweep1m.strike_ok(segs[0], gB)
        out.update(jury=[fm(x) for x in Jq], others=others, strike=strike, gamma=fm(Z[NZ - 1] + Kx[NZ - 1]))
        if verbose:
            print('  gamma_b = %s positive: %s | other Jury: %s %s | strike: %s' % (fm(gb), out['gamma_b_pos'], others, [fm(x) for x in Jq], strike), flush=True)
        out['Kx'] = Kx
        return out
    # Pi as a degree-2 TP in (U0, U1, gamma) on H x H x gamma-box
    t0 = time.time()
    Dp = msn.stride_DP_tpq(segs[0], 0, K, B + 1, 2)
    nv = 2 * B + 1
    map0 = list(range(B)) + [2 * B]
    map1 = list(range(B, 2 * B)) + [2 * B]
    D0 = [[TP(embed(Dp[i][j], map0, nv).c, nv, 2) for j in range(3)] for i in range(3)]
    D1 = [[TP(embed(Dp[i][j], map1, nv).c, nv, 2) for j in range(3)] for i in range(3)]
    M2 = [[D1[i][0] * D0[0][j] + D1[i][1] * D0[1][j] + D1[i][2] * D0[2][j] for j in range(3)] for i in range(3)]
    IM = [[(-M2[i][j]) + (ONE if i == j else ZERO) for j in range(3)] for i in range(3)]
    Pi = det3(IM)
    if verbose:
        print('  Pi polynomial: %.0f s, %d terms' % (time.time() - t0, len(Pi.c)), flush=True)
    term1 = ZERO
    term4 = ZERO
    term2 = ZERO
    term3 = ZERO
    for e, c in Pi.c.items():
        s = sum(e)
        if s == 1:
            j = e.index(1)
            if j < B:
                term2 += c * mb[j]
            elif j < 2 * B:
                term2 += c * mb[j - B]
            else:
                term3 += c * gb
        elif s == 2:
            idx = [j for j, p in enumerate(e) if p]
            if len(idx) == 1:
                p = idx[0]
                if p < B:
                    term1 += 2 * c * dB[p] * dB[p]
                    term4 += 2 * c * dB[p] * db[p]
            else:
                p, q = idx
                if q < B:
                    term1 += 2 * c * dB[p] * dB[q]
                    term4 += c * (dB[p] * db[q] + dB[q] * db[p])
                elif p < B and q < 2 * B:
                    term1 -= c * dB[p] * dB[q - B]
                    term4 -= c * dB[p] * db[q - B]
    term4 = 2 * bint * term4
    dPi = term1 + term2 + term3 + term4
    A = [[const(M2[i][j]) for j in range(3)] for i in range(3)]
    Jq = sweep1.jury(A)
    others = (Jq[1] > 0) is True and (Jq[2] > 0) is True and (Jq[3] > 0) is True
    strike = sweep1m.strike_ok(segs[0], gB)
    out.update(term1=fm(term1), term2=fm(term2), term3=fm(term3), term4=fm(term4), dPi=fm(dPi),
               dPi_pos=(dPi > 0) is True, jury=[fm(x) for x in Jq], others=others, strike=strike,
               gamma=fm(Z[NZ - 1] + Kx[NZ - 1]))
    if verbose:
        print('  dPi/db = %s  (terms %s | %s | %s | %s)  positive: %s' % (fm(dPi), fm(term1), fm(term2), fm(term3), fm(term4), out['dPi_pos']), flush=True)
        print('  other Jury:', others, [fm(x) for x in Jq], ' strike:', strike, flush=True)
    out['Kx'] = Kx
    return out


if __name__ == '__main__':
    a1 = float(sys.argv[1])
    Z = start()
    Z, C, Cf, G, Gb0 = newton0(Z)
    okp, Y0 = krawczyk_point(Z, C, 1e-28)
    print('thin Krawczyk at b=0 (radius 1e-28):', okp, ' gamma(0) in', Y0[NZ - 1].str(35), flush=True)
    pd = [arb(s) for s in json.load(open('pd_n1.json'))['w']]
    same = all(pd[i].contains(Y0[i]) for i in range(4)) and pd[4].contains(Y0[NZ - 1])
    print('b=0 point inside the certified single-shooting PD enclosure:', same, flush=True)
    b1 = a1 * a1
    CGb = [sum((C[i][j] * Gb0[j] for j in range(NZ)), ZERO) for i in range(NZ)]
    zbmax = max(float(abs(v).upper()) for v in CGb)
    print('|Z_b| at b=0 (max component): %.3g' % zbmax, flush=True)
    rZ = [3.0 * float(abs(CGb[i]).upper()) * b1 + 0.02 * zbmax * b1 + 1e-20 for i in range(NZ)]
    r = local_box(Z, C, a1, rZ)
    summary = {k_: v for k_, v in r.items() if k_ not in ('Kx', 'CGb')}
    summary.update(a1=a1, b1=b1, point_ok=okp, same_as_pdcert=same, gamma0=Y0[NZ - 1].str(35))
    print(json.dumps(summary, indent=1))
    if len(sys.argv) > 2:
        summary['Z'] = [x.str(45, radius=False) for x in Z]
        summary['rZ'] = rZ
        summary['Kx'] = [[r['Kx'][i].mid().str(20, radius=False), float(r['Kx'][i].rad())] for i in range(NZ)] if 'Kx' in r else None
        json.dump(summary, open(sys.argv[2], 'w'), indent=1)
