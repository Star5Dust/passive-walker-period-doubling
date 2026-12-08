# -*- coding: utf-8 -*-
"""Tube sweep of the period-2 branch in desingularised coordinates, parametrised by the half-amplitude a.
Multiple shooting with k segments per stride (B = 4k).  U0 = m + a d, U1 = m - a d, d[0] = 1,
Z = (m (B), d[1:] (B-1), gamma)  (NZ = 2B unknowns),  F0 = Psi(U0) - E U1, F1 = Psi(U1) - E U0 the two stride
residuals of the period-2 multiple-shooting system (msn.build, n = 2):
      S = (F0 + F1) / 2 = 0,        A = (F0 - F1) / (2a) = 0.
The jets of F0, F1 are computed in the native variables (U0, U1, gamma) and composed with (Z, a) -> (U0, U1, gamma).
For a = am + delta, |delta| <= w/2: tube Z in Zc + v delta + E, Krawczyk test for every a (as in sweept.py).
Certified for every a in the interval:
  * a unique zero Z(a) in the tube cross-section (so a period-2 gait with theta_0 - theta_1 = 2a > 0);
  * dgamma/da > 0 on the solution curve (interval tangent solve)  =>  the fixed-slope period-2 Jacobian is
    nonsingular  =>  det(I - M2) != 0  (no multiplier +1);
  * the other three Jury conditions (no multiplier -1, no complex pair on the unit circle) on the native hull;
  * the strike conditions on the native hull.
If the first interval is run with require_p1, all four Jury conditions are checked there (p(1) > 0 at the top).
Usage: python3 sweepz.py a_hi a_lo out.json start.npy gamma_start [p1]"""
import sys, json, time
import numpy as np
from flint import arb
import cgr, cgm, cgn, msn, sweep1, sweep1m, sweepn
from tputil import const, coeff, unit
from tpoly import TP

ONE, ZERO = arb(1), arb(0)
cgr.setprec(128)
K = 8
B = 4 * K
NZ = 2 * B
NV = NZ + 1
N_THIN, N_BOX = 26, 16
cgm.CFG['H'] = arb(1) / 4
EFAC = 4.0


def zvars(Z, a, D):
    M_ = [TP.var(Z[j], j, NV, D, ONE) if D >= 1 else TP.const(Z[j], NV, D) for j in range(B)]
    Dd = [TP.const(ONE, NV, D)] + [TP.var(Z[B - 1 + j], B - 1 + j, NV, D, ONE) if D >= 1 else TP.const(Z[B - 1 + j], NV, D) for j in range(1, B)]
    G = TP.var(Z[NZ - 1], NZ - 1, NV, D, ONE) if D >= 1 else TP.const(Z[NZ - 1], NV, D)
    Aa = TP.var(a, NZ, NV, D, ONE) if D >= 1 else TP.const(a, NV, D)
    return M_, Dd, G, Aa


def build_z(Z, a, keep=False, D=1):
    """Z: NZ arb, a: arb (> 0).  Returns the NZ residual TPs (S, A) in the NV variables (Z, a) and the
    native segments."""
    cgm.CFG['N'] = N_THIN if not keep else N_BOX
    M_, Dd, G, Aa = zvars(Z, a, D)
    phi = [M_[j] + Aa * Dd[j] for j in range(B)] + [M_[j] - Aa * Dd[j] for j in range(B)] + [G]
    z0 = (0,) * NV
    base = [p.c[z0] for p in phi]
    res, segs = msn.build(base[:NZ], base[NZ], 2, K, keep=keep, D=D)
    dev = [TP({e: v for e, v in p.c.items() if any(e)}, NV, D) for p in phi]
    out = []
    zn = (0,) * (NZ + 1)
    for r in res:
        acc = TP.const(r.c.get(zn, ZERO), NV, D)
        for e, c in r.c.items():
            term = None
            for j, p in enumerate(e):
                for _ in range(p):
                    term = dev[j] if term is None else term * dev[j]
            if term is not None:
                acc = acc + term * c
        out.append(acc)
    F0, F1 = out[:B], out[B:]
    half = ONE / 2
    inv2a = cgr.recip(Aa * 2, ONE) if D >= 1 else TP.const(ONE / (2 * a), NV, D)
    S = [(F0[i] + F1[i]) * half for i in range(B)]
    A = [(F0[i] - F1[i]) * inv2a for i in range(B)]
    return S + A, segs


def jacz(res):
    return [[coeff(r, unit(j, NV)) for j in range(NV)] for r in res]


def centre(Zc, am, iters=3):
    Za = [x if isinstance(x, arb) else arb(x) for x in Zc]
    a = arb(am)
    for it in range(iters + 1):
        r0, _ = build_z(Za, a, D=1)
        J0 = jacz(r0)
        F0 = [const(r) for r in r0]
        Cf = np.linalg.inv(np.array([[float(J0[i][j].mid()) for j in range(NZ)] for i in range(NZ)]))
        if it < iters:
            C = [[arb(float(Cf[i][j])) for j in range(NZ)] for i in range(NZ)]
            Za = [arb((Za[i] - sum((C[i][j] * F0[j] for j in range(NZ)), ZERO)).mid()) for i in range(NZ)]
    return Za, J0, F0, Cf


EST = dict(c=0.0)


def verify(w, am, cen, retry=True):
    M = NZ
    Za, J0, F0, Cf = cen
    a0 = arb(am)
    Dl = arb(0, w / 2)
    Apar = a0 + Dl
    C = [[arb(float(Cf[i][j])) for j in range(M)] for i in range(M)]
    vf = -Cf.dot(np.array([float(J0[i][M].mid()) for i in range(M)]))
    v = [float(x) for x in vf]
    vmax = max(abs(x) for x in v)
    e0 = max(2e-2 * vmax * w, 6.0 * EST['c'] * w * w) + 1e-18
    U = [Za[j] + arb(0, abs(v[j]) * w / 2 + e0) for j in range(M)]
    rU, segU = build_z(U, Apar, keep=True, D=2)
    vv = [arb(x) for x in v] + [ONE]
    dvec = [vv[j] * Dl for j in range(M + 1)]
    Fp = []
    for i in range(M):
        lin = sum((J0[i][j] * vv[j] for j in range(M + 1)), ZERO) * Dl
        quad = ZERO
        for e, c in rU[i].c.items():
            if sum(e) == 2:
                t = c
                for j, p in enumerate(e):
                    for _ in range(p):
                        t = t * dvec[j]
                quad += t
        Fp.append(F0[i] + lin + quad)
    CF = [sum((C[i][j] * Fp[j] for j in range(M)), ZERO) for i in range(M)]
    cfm = max(float(abs(x).upper()) for x in CF)
    EST['c'] = max(EST['c'] * 0.7, cfm / (w * w))
    E = [max(EFAC * float(abs(CF[i]).upper()), 1e-26) for i in range(M)]
    if max(E) > e0 and retry:
        return verify(w, am, cen, retry=False)
    out = dict(ok=False, ratio=9.0, Za=Za, v=v)
    if max(E) > e0:
        return out
    z = [dvec[j] + arb(0, E[j]) for j in range(M)]
    DJ = [None] * M
    Fa = [None] * M
    for i in range(M):
        row = [J0[i][l] for l in range(M)]
        fa = J0[i][M]
        for e, c in rU[i].c.items():
            if sum(e) != 2:
                continue
            idx = [j for j, p in enumerate(e) if p]
            if len(idx) == 1:
                l = idx[0]
                if l < M:
                    row[l] = row[l] + 2 * c * z[l]
                else:
                    fa = fa + 2 * c * Dl
            else:
                p_, q_ = idx
                if q_ < M:
                    row[p_] = row[p_] + c * z[q_]
                    row[q_] = row[q_] + c * z[p_]
                else:
                    row[p_] = row[p_] + c * Dl
                    fa = fa + c * z[p_]
        DJ[i] = row
        Fa[i] = fa
    R = [[(ONE if i == j else ZERO) - sum((C[i][l] * DJ[l][j] for l in range(M)), ZERO) for j in range(M)] for i in range(M)]
    Kx = [-CF[i] + sum((R[i][j] * arb(0, E[j]) for j in range(M)), ZERO) for i in range(M)]
    ok = all(arb(0, E[i]).contains_interior(Kx[i]) for i in range(M))
    out.update(ok=ok, ratio=max(float(abs(Kx[i]).upper()) / E[i] for i in range(M)))
    if not ok:
        return out
    # tangent dZ/da on the solution curve:  X = -C Fa + R X
    x0 = [-sum((C[i][j] * Fa[j] for j in range(M)), ZERO) for i in range(M)]
    rad = [0.05 * float(abs(x).upper()) + 1e-30 for x in x0]
    X = None
    for _ in range(30):
        Xt = [x0[i] + arb(0, rad[i]) for i in range(M)]
        Y = [x0[i] + sum((R[i][j] * Xt[j] for j in range(M)), ZERO) for i in range(M)]
        if all(Xt[i].contains_interior(Y[i]) for i in range(M)):
            X = Y
            break
        rad = [1.6 * r for r in rad]
    if X is None:
        out['gp'] = None
        out['gp_pos'] = False
    else:
        gp = X[M - 1]
        out['gp'] = '%.6g +/- %.2g' % (float(gp.mid()), float(gp.rad()))
        out['gp_pos'] = (gp > 0) is True
    Am = msn.monodromy(segU, 2, K)
    Jq = sweep1.jury(Am)
    out['jury'] = [float(x.lower()) for x in Jq]
    out['others'] = all((Jq[i] > 0) is True for i in (1, 2, 3))
    out['p1'] = (Jq[0] > 0) is True
    gam_tube = Za[M - 1] + vv[M - 1] * Dl + arb(0, E[M - 1])
    out['strike'] = sweepn.strike_all(segU, U[M - 1])
    out['E'] = E
    out['Kx'] = Kx
    out['gam'] = gam_tube.str(20)
    out['gam_lo'] = gam_tube.lower().str(25, radius=False)
    return out


def start_point(x3, g):
    u = sweepn.numeric_u(x3, g, 2)
    if u[0] < u[B]:
        u = np.concatenate([u[B:], u[:B]])
    a = 0.5 * (u[0] - u[B])
    m = 0.5 * (u[:B] + u[B:])
    d = (u[:B] - u[B:]) / (2 * a)
    return list(m) + list(d[1:]) + [g], a


def link(prev, new, astar):
    """prev/new: dicts with Za, v, E, Kx, am.  True if the two tube solutions at a = astar coincide.
    (In-sweep indicator only; the rigorous check with explicit margins is done from the stored data by gapcheck.py.)"""
    da_p = arb(astar) - arb(prev['am'])
    da_n = arb(astar) - arb(new['am'])
    pp = [prev['Za'][i] + arb(prev['v'][i]) * da_p for i in range(NZ)]
    pn = [new['Za'][i] + arb(new['v'][i]) * da_n for i in range(NZ)]
    c1 = all((pp[i] + arb(0, prev['E'][i])).contains(pn[i] + new['Kx'][i]) for i in range(NZ))
    c2 = all((pn[i] + arb(0, new['E'][i])).contains(pp[i] + prev['Kx'][i]) for i in range(NZ))
    return c1 or c2


def pack(r, a, a2, am, ww, linked):
    return dict(a_hi=repr(a), a_lo=repr(a2), am=repr(am), w=repr(ww),
                Za=[x.str(45, radius=False) for x in r['Za']], v=r['v'], E=r['E'],
                Kx=[[x.mid().str(25, radius=False), float(x.rad())] for x in r['Kx']],
                gp=r['gp'], jury=r['jury'], p1=r['p1'], gam=r['gam'], gam_lo=r['gam_lo'], linked_to_prev=linked)


if __name__ == '__main__':
    a_hi, a_lo, outf = float(sys.argv[1]), float(sys.argv[2]), sys.argv[3]
    x3 = np.load(sys.argv[4])[:3]
    g0 = float(sys.argv[5])
    need_p1 = len(sys.argv) > 6 and sys.argv[6] == 'p1'
    Zs, a_num = start_point(x3, g0)
    print('start: numeric amplitude', a_num, flush=True)
    a = a_hi
    w = 1e-9 if need_p1 else 0.02 * a
    Zprev, vprev, aprev = Zs, None, a_num
    res = []
    prev = None
    t0 = time.time()
    while a > a_lo:
        w = min(w, 0.3 * a)
        a2 = max(a - w, a_lo)
        if a2 - a_lo < 0.15 * w:
            a2 = a_lo
        am = 0.5 * (a + a2)
        ww = (a - a2) * (1 + 1e-9) + 1e-17
        if vprev is None:
            Zc = Zprev
        else:
            Zc = [arb((Zprev[i] + arb(vprev[i]) * (arb(am) - arb(aprev))).mid()) for i in range(NZ)]
        cen = centre(Zc, am, iters=(8 if vprev is None else 3))
        r = verify(ww, am, cen)
        good = r['ok'] and r['gp_pos'] and r['others'] and r['strike'] and (r['p1'] or not (need_p1 and not res))
        if good:
            cur = dict(Za=r['Za'], v=r['v'], E=r['E'], Kx=r['Kx'], am=am)
            linked = link(prev, cur, a) if prev is not None else None
            res.append(pack(r, a, a2, am, ww, linked))
            prev = cur
            a = a2
            w = max(w * 1.4, 0.02 * a) if (need_p1 and len(res) == 1) else w * 1.4
        else:
            w *= 0.5
            if w < 1e-13:
                print('FAILED at', a, {q: r[q] for q in r if q not in ('Za', 'v', 'E', 'Kx')}, flush=True)
                break
        Zprev, vprev, aprev = r['Za'], r['v'], am
        print('a=%.6e w=%.2e ok=%s ratio=%.3f gp=%s others=%s p1=%s strike=%s link=%s jury=%s gam=%s t=%.0f' % (
            a, w, r['ok'], r['ratio'], r.get('gp'), r.get('others'), r.get('p1'), r.get('strike'),
            (res[-1]['linked_to_prev'] if good else '-'), ['%.3g' % x for x in r.get('jury', [])], r.get('gam'), time.time() - t0), flush=True)
        json.dump(dict(a_hi=sys.argv[1], a_lo=sys.argv[2], done=a, intervals=res), open(outf, 'w'))
