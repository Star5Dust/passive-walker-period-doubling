# -*- coding: utf-8 -*-
"""Parametric Krawczyk sweep for period-n gaits (multiple shooting), with stability (Jury or eigenbasis norm)
and strike checks.  Usage: python3 sweepn.py n glo ghi out.json w0 start.npy"""
import sys, json, time
import numpy as np
from flint import arb
import cgr, cgm, cgn, msn, sweep1, sweep1m
from tputil import const, coeff, unit
CURVE = True

ONE, ZERO = arb(1), arb(0)
cgr.setprec(128)
K = 8
cgm.CFG['N'] = 16
cgm.CFG['H'] = arb(1) / 4


def numeric_u(x3, g, n, k=K):
    x, ier = cgn.fix(np.array(x3), g, n)
    u = []
    for st in range(n):
        r = cgn.flow(x, g, full=True)
        T = r[1]
        u += list(x) + [T]
        for j in range(1, k):
            u += list(r[2].sol(j * T / k))
        x = cgn.P(x, g)[0]
    return np.array(u)


def strike_all(segs, gam):
    return all(sweep1m.strike_ok(sg, gam) for sg in segs)


def verify(uc, rad, glo, ghi, n):
    k = K
    m = 4 * k * n
    Gam = arb(glo).union(arb(ghi))
    gm = arb(Gam.mid())
    ua = [arb(v) for v in uc]
    r0, _ = msn.build(ua, gm, n, k, D=0)
    F0 = [const(r) for r in r0]
    U = [arb(uc[i], rad[i]) for i in range(m)]
    rB, segs = msn.build(U, Gam, n, k, keep=True)
    J = msn.jac(rB, m + 1)
    DG = [row[:m] for row in J]
    Gg = [row[m] for row in J]
    Cf = np.linalg.inv(np.array([[float(x.mid()) for x in r] for r in DG]))
    C = [[arb(float(Cf[i][j])) for j in range(m)] for i in range(m)]
    Kx = []
    for i in range(m):
        acc = ua[i] - sum((C[i][j] * F0[j] for j in range(m)), ZERO) - sum((C[i][j] * Gg[j] for j in range(m)), ZERO) * (Gam - gm)
        for j in range(m):
            mm = (ONE if i == j else ZERO) - sum((C[i][l] * DG[l][j] for l in range(m)), ZERO)
            acc += mm * (U[j] - ua[j])
        Kx.append(acc)
    ok = all(U[i].contains_interior(Kx[i]) for i in range(m))
    out = dict(ok=ok, ratio=max(float(Kx[i].rad()) / rad[i] for i in range(m)))
    if not ok:
        return out
    if CURVE:
        # A along the solution curve: A(c) + dA(U) . (aff0 + aff1 delta, delta)
        _, segc = msn.build(ua, gm, n, k, keep=False, D=1)
        Ac = msn.monodromy(segc, n, k)
        rB2, segs2 = msn.build(U, Gam, n, k, keep=False, D=2)
        AT = msn.monodromy_tp(segs2, n, k)
        aff0, aff1 = [], []
        for i in range(m):
            lin = sum(((((ONE if i == j else ZERO) - sum((C[i][l] * DG[l][j] for l in range(m)), ZERO)) * (U[j] - ua[j])) for j in range(m)), ZERO)
            aff0.append(-sum((C[i][j] * F0[j] for j in range(m)), ZERO) + lin)
            aff1.append(-sum((C[i][j] * Gg[j] for j in range(m)), ZERO))
        dlt = Gam - gm
        A = [[None] * 3 for _ in range(3)]
        for a in range(3):
            for b in range(3):
                T_ = AT[a][b]
                gr = [coeff(T_, unit(j, m + 1)) for j in range(m + 1)]
                c0 = sum((gr[j] * aff0[j] for j in range(m)), ZERO)
                c1 = sum((gr[j] * aff1[j] for j in range(m)), ZERO) + gr[m]
                A[a][b] = Ac[a][b] + c0 + c1 * dlt
    else:
        A = msn.monodromy(segs, n, k)
    try:
        rho = sweep1m.specrad_bound(A)
        out['rho'] = float(rho.upper())
        st1 = (rho < 1) is True
    except Exception:
        out['rho'] = None
        st1 = False
    Jq = sweep1.jury(A)
    out['jury_min'] = min(float(x.lower()) for x in Jq)
    st2 = all((x > 0) is True for x in Jq)
    out['stable'] = st1 or st2
    out['test'] = 'norm' if st1 else ('jury' if st2 else 'none')
    out['strike'] = strike_all(segs, Gam)
    out['K'] = [Kx[4 * k * s + i].str(15) for s in range(n) for i in range(4)]
    return out


if __name__ == '__main__':
    n = int(sys.argv[1])
    glo, ghi, outf = float(sys.argv[2]), float(sys.argv[3]), sys.argv[4]
    w = float(sys.argv[5])
    x3 = np.load(sys.argv[6])[:3]
    direction = 1 if ghi > glo else -1      # allow sweeping downward
    g = glo
    ucur = numeric_u(x3, glo, n)
    res = []
    t0 = time.time()
    while (g < ghi) if direction > 0 else (g > ghi):
        g2 = min(g + w, ghi) if direction > 0 else max(g - w, ghi)
        a, b = min(g, g2), max(g, g2)
        um = numeric_u(ucur[:3], 0.5 * (a + b), n)
        ul = numeric_u(um[:3], a, n)
        uh = numeric_u(um[:3], b, n)
        spread = np.maximum(np.abs(uh - um), np.abs(ul - um))
        rad = list(1.5 * spread + 0.05 * spread.max() + 1e-14)
        r = verify(list(um), rad, repr(a), repr(b), n)
        good = r['ok'] and r.get('stable') and r.get('strike')
        if good:
            res.append(dict(glo=repr(a), ghi=repr(b), uc=list(map(float, um)), rad=rad, rho=r['rho'], jury_min=r['jury_min'], test=r['test'], K=r['K']))
            g = g2
            ucur = uh if direction > 0 else ul
            w *= 1.15
        else:
            w *= 0.5
            if w < 1e-13:
                print('FAILED at', g, r, flush=True)
                break
        print('%.12f w=%.2e ok=%s ratio=%.3f stable=%s rho=%s jury=%s strike=%s t=%.0f' % (g, w, r['ok'], r['ratio'], r.get('stable'), r.get('rho'), r.get('jury_min'), r.get('strike'), time.time() - t0), flush=True)
        json.dump(dict(n=n, glo=sys.argv[2], ghi=sys.argv[3], done=g, intervals=res), open(outf, 'w'))
