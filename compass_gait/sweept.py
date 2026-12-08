# -*- coding: utf-8 -*-
"""Tube version of the parametric Krawczyk sweep (period-n, multiple shooting).
For gamma = gm + delta, delta in D = [-w/2, w/2], predictor p(delta) = uc + v delta (v ~ du/dgamma at the centre),
box X(delta) = p(delta) + E.  Krawczyk test for every gamma separately:
   -C F(p(delta), gamma) + (I - C D_uF(X(delta), gamma)) E  inside int E,
with  F(p(delta)) in F0 + J0 (v,1) delta + Q_U[(v,1) delta]                (Q_U = quadratic part enclosed over U)
      D_uF(X(delta)) in J0_u + d/dz(D_uF)(U) . ((v,1) delta + (E,0)),
U = axis-aligned hull of the tube (all second derivatives enclosed on U by a degree-2 evaluation).
Gives, for every gamma in the interval, a unique period-n point in X(gamma) (Krawczyk), stability of the
reduced monodromy along the tube, and the strike conditions on U.
Usage: python3 sweept.py n glo ghi out.json w0 start.npy"""
import sys, json, time
import numpy as np
from flint import arb
import cgr, cgm, cgn, msn, sweep1, sweep1m, sweepn
from tputil import const, coeff, unit
from tpoly import TP

ONE, ZERO = arb(1), arb(0)
cgr.setprec(128)
K = 8
cgm.CFG['N'] = 16
cgm.CFG['H'] = arb(1) / 4
sweepn.K = K


def unit2(i, j, n):
    e = [0] * n
    e[i] += 1
    e[j] += 1
    return tuple(e)


EST = dict(c=0.0)


def verify(uc, v, w, gm_f, n, retry=True):
    k = K
    m = 4 * k * n
    gm = arb(gm_f)
    Dl = arb(0, w / 2)
    Gam = gm + Dl
    ua = [arb(x) for x in uc]
    for it in range(2):
        r0, segc = msn.build(ua, gm, n, k, D=1)
        J0 = msn.jac(r0, m + 1)
        F0 = [const(r) for r in r0]
        Cf = np.linalg.inv(np.array([[float(J0[i][j].mid()) for j in range(m)] for i in range(m)]))
        C = [[arb(float(Cf[i][j])) for j in range(m)] for i in range(m)]
        if it == 0:
            ua = [arb((ua[i] - sum((C[i][j] * F0[j] for j in range(m)), ZERO)).mid()) for i in range(m)]
    Ac = msn.monodromy(segc, n, k)
    uc = [float(x.mid()) for x in ua]
    vf = -Cf.dot(np.array([float(J0[i][m].mid()) for i in range(m)]))
    v = list(vf)
    # E0: provisional tube thickness
    vmax = max(abs(x) for x in v)
    e0 = max(1e-2 * vmax * w, 4.0 * EST['c'] * w * w) + 1e-18
    E0 = [e0 for j in range(m)]
    U = [ua[j] + arb(0, abs(v[j]) * w / 2 + E0[j]) for j in range(m)]
    rU, segU = msn.build(U, Gam, n, k, keep=True, D=2)
    vv = [arb(x) for x in v] + [ONE]
    dvec = [vv[j] * Dl for j in range(m + 1)]
    # residual along predictor
    Fp = []
    for i in range(m):
        Ti = rU[i]
        lin = sum((J0[i][j] * vv[j] for j in range(m + 1)), ZERO) * Dl
        quad = ZERO
        for e, c in Ti.c.items():
            if sum(e) == 2:
                t = c
                for j, p in enumerate(e):
                    for _ in range(p):
                        t = t * dvec[j]
                quad += t
        Fp.append(F0[i] + lin + quad)
    CF = [sum((C[i][j] * Fp[j] for j in range(m)), ZERO) for i in range(m)]
    # second-derivative tensor pieces: dJ[i][l] = sum_j s * coeff(e_l + e_j) * z_j , z = (v delta + E, delta)
    def DuF(E):
        z = [dvec[j] + (arb(0, E[j]) if j < m else ZERO) for j in range(m + 1)]
        DJ = [[None] * m for _ in range(m)]
        for i in range(m):
            Ti = rU[i]
            row = [J0[i][l] for l in range(m)]
            for e, c in Ti.c.items():
                if sum(e) != 2:
                    continue
                idx = [j for j, p in enumerate(e) if p]
                if len(idx) == 1:
                    l = idx[0]
                    if l < m:
                        row[l] = row[l] + 2 * c * z[l]
                else:
                    a, b = idx
                    if a < m:
                        row[a] = row[a] + c * z[b]
                    if b < m:
                        row[b] = row[b] + c * z[a]
            DJ[i] = row
        return DJ
    cfm = max(float(abs(x).upper()) for x in CF)
    EST['c'] = max(EST['c'] * 0.7, cfm / (w * w))
    E = [max(2.5 * float(abs(CF[i]).upper()), 1e-24) for i in range(m)]
    if max(E) > e0 and retry:
        return verify(uc, v, w, gm_f, n, retry=False)
    E = [min(E[i], E0[i]) if E[i] < E0[i] else E[i] for i in range(m)]
    ok = False
    for attempt in range(3):
        if any(E[i] > E0[i] for i in range(m)):
            break
        DJ = DuF(E)
        R = [[(ONE if i == j else ZERO) - sum((C[i][l] * DJ[l][j] for l in range(m)), ZERO) for j in range(m)] for i in range(m)]
        Kx = [-CF[i] + sum((R[i][j] * arb(0, E[j]) for j in range(m)), ZERO) for i in range(m)]
        ok = all(arb(0, E[i]).contains_interior(Kx[i]) for i in range(m))
        if ok:
            break
        E = [max(E[i], 1.5 * float(abs(Kx[i]).upper())) for i in range(m)]
    out = dict(ok=ok, ratio=max(float(abs(Kx[i]).upper()) / E[i] for i in range(m)) if 'Kx' in dir() else 9)
    if not ok:
        return out
    # stability along the tube
    AT = msn.monodromy_tp(segU, n, k)
    z = [dvec[j] + (arb(0, E[j]) if j < m else ZERO) for j in range(m + 1)]
    A = [[Ac[a][b] + sum((coeff(AT[a][b], unit(j, m + 1)) * z[j] for j in range(m + 1)), ZERO) for b in range(3)] for a in range(3)]
    try:
        rho = sweep1m.specrad_bound(A)
        out['rho'] = float(rho.upper()); st1 = (rho < 1) is True
    except Exception:
        out['rho'] = None; st1 = False
    Jq = sweep1.jury(A)
    out['jury_min'] = min(float(x.lower()) for x in Jq)
    out['stable'] = st1 or all((x > 0) is True for x in Jq)
    out['strike'] = sweepn.strike_all(segU, Gam)
    out['E'] = max(E)
    out['uc'] = uc; out['v'] = v
    out['K'] = [(ua[4 * k * s + i] + vv[4 * k * s + i] * Dl + arb(0, E[4 * k * s + i])).str(15) for s in range(n) for i in range(4)]
    return out


def tangent(uc, gm_f, n, h=1e-7):
    a = sweepn.numeric_u(uc[:3], gm_f - h, n)
    b = sweepn.numeric_u(uc[:3], gm_f + h, n)
    return (b - a) / (2 * h)


if __name__ == '__main__':
    n = int(sys.argv[1])
    glo, ghi, outf = float(sys.argv[2]), float(sys.argv[3]), sys.argv[4]
    w = float(sys.argv[5])
    x3 = np.load(sys.argv[6])[:3]
    sgn = 1 if ghi > glo else -1
    g = glo
    ucur = sweepn.numeric_u(x3, glo, n)
    res = []
    t0 = time.time()
    while (g < ghi) if sgn > 0 else (g > ghi):
        g2 = min(g + w, ghi) if sgn > 0 else max(g - w, ghi)
        a, b = min(g, g2), max(g, g2)
        gmf = 0.5 * (a + b)
        um = sweepn.numeric_u(ucur[:3], gmf, n)
        v = None
        # make sure the float interval [a,b] is inside gm + [-ww/2, ww/2]
        ww = (b - a) * (1 + 1e-9) + 1e-17
        r = verify(list(um), None, ww, gmf, n)
        good = r['ok'] and r.get('stable') and r.get('strike')
        if good:
            res.append(dict(glo=repr(a), ghi=repr(b), gm=repr(gmf), w=repr(ww), uc=r['uc'], v=list(map(float, r['v'])),
                            E=r['E'], rho=r['rho'], jury_min=r['jury_min'], K=r['K']))
            g = g2
            ucur = sweepn.numeric_u(um[:3], b if sgn > 0 else a, n)
            w *= 1.3
        else:
            w *= 0.5
            if w < 1e-13:
                print('FAILED at', g, r, flush=True)
                break
        print('%.12f w=%.2e ok=%s ratio=%.3f stable=%s rho=%s jury=%s strike=%s E=%s t=%.0f' % (g, w, r['ok'], r['ratio'], r.get('stable'), r.get('rho'), r.get('jury_min'), r.get('strike'), r.get('E'), time.time() - t0), flush=True)
        json.dump(dict(n=n, glo=sys.argv[2], ghi=sys.argv[3], done=g, intervals=res), open(outf, 'w'))
