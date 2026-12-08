# -*- coding: utf-8 -*-
"""Theorem A analogue: for every gamma in [glo, ghi] a period-1 gait exists, is unique in the box, and is
asymptotically stable (Jury conditions for the 3x3 reduced monodromy over the whole box), with a valid strike.
Usage: python3 sweep1.py glo ghi out.json  (glo, ghi floats in rad)."""
import sys, json, time
import numpy as np
from flint import arb
import cgr, cgn
from tputil import coeff, unit, const, deriv

ONE, ZERO = arb(1), arb(0)
cgr.setprec(128)
cgr.CFG['N'] = 24
cgr.CFG['H'] = arb(1) / 24


def residual(S, x):
    """G = (g, Phi - x) as TPs in local vars (ts, ws, wn, gamma, T)."""
    return [S['g']] + [S['x'][i] - x[i] for i in range(3)]


def eval_box(xc, rad, Gam, keep=False):
    z = [arb(xc[0], rad[0]), arb(xc[1], rad[1]), arb(xc[2], rad[2]), Gam, arb(xc[3], rad[3])]
    S = cgr.stride(z, 1, keep=keep)
    V = S['V']
    G = [S['g']] + [S['x'][i] - V[i] for i in range(3)]
    return S, G, z


VARS = (0, 1, 2, 4)


def jury(A):
    tr = A[0][0] + A[1][1] + A[2][2]
    m2 = (A[0][0] * A[1][1] - A[0][1] * A[1][0]) + (A[0][0] * A[2][2] - A[0][2] * A[2][0]) + (A[1][1] * A[2][2] - A[1][2] * A[2][1])
    det = (A[0][0] * (A[1][1] * A[2][2] - A[1][2] * A[2][1]) - A[0][1] * (A[1][0] * A[2][2] - A[1][2] * A[2][0])
           + A[0][2] * (A[1][0] * A[2][1] - A[1][1] * A[2][0]))
    a2, a1, a0 = -tr, m2, -det
    p1 = 1 + a2 + a1 + a0
    pm1 = -(-1 + a2 - a1 + a0)
    c3 = 1 - abs(a0)
    c4 = 1 - a0 * a0 - abs(a0 * a2 - a1)
    return [p1, pm1, c3, c4]


def strike_ok(S, gam, sub=4):
    N = cgr.CFG['N']
    P = S['pieces']
    for ip, pc in enumerate(P):
        for j in range(sub):
            s = (pc.h * j / sub).union(pc.h * (j + 1) / sub)
            st = []
            for i in range(4):
                Ci = [pc.C[k][i] for k in range(N + 1)]
                st.append(const(cgr.tp_eval_s(Ci, pc.R[i], s, N)))
            ts, tn, ws, wn = st
            if ip == len(P) - 1 and j == sub - 1:
                if not ((ws + wn > 0) is True and (tn < ts) is True):
                    return False
            elif not ((tn - ts > 0) is True or (ts + tn - 2 * gam < 0) is True):
                return False
    return True


def verify(xc, rad, glo, ghi):
    Gam = arb(glo).union(arb(ghi))
    gm = arb(Gam.mid())
    xa = [arb(v) for v in xc]
    S0 = cgr.stride([xa[0], xa[1], xa[2], gm, xa[3]], 0, fixed=(0, 1, 2, 3, 4))
    G0 = [const(S0['g'])] + [const(S0['x'][i]) - xa[i] for i in range(3)]
    S, G, z = eval_box(xc, rad, Gam, keep=True)
    DG = [[coeff(Gi, unit(v, 5)) for v in VARS] for Gi in G]
    Gg = [coeff(Gi, unit(3, 5)) for Gi in G]
    Cf = np.linalg.inv(np.array([[float(x.mid()) for x in r] for r in DG]))
    C = [[arb(float(Cf[i][j])) for j in range(4)] for i in range(4)]
    X = [z[0], z[1], z[2], z[4]]
    K = []
    for i in range(4):
        acc = xa[i] - sum((C[i][j] * G0[j] for j in range(4)), ZERO) - sum((C[i][j] * Gg[j] for j in range(4)), ZERO) * (Gam - gm)
        for j in range(4):
            mm = (ONE if i == j else ZERO) - sum((C[i][k] * DG[k][j] for k in range(4)), ZERO)
            acc += mm * (X[j] - xa[j])
        K.append(acc)
    ok = all(X[i].contains_interior(K[i]) for i in range(4))
    out = dict(ok=ok, ratio=[float(K[i].rad()) / rad[i] for i in range(4)])
    if not ok:
        return out
    g, Phi = S['g'], S['x']
    gT = coeff(g, unit(4, 5))
    A = [[coeff(Phi[i], unit(j, 5)) - coeff(Phi[i], unit(4, 5)) * coeff(g, unit(j, 5)) / gT for j in range(3)] for i in range(3)]
    J = jury(A)
    out['jury_min'] = min(float(x.lower()) for x in J)
    out['stable'] = all((x > 0) is True for x in J)
    out['strike'] = strike_ok(S, Gam)
    out['K'] = [k.str(20) for k in K]
    return out


def numeric_fix(x3, g):
    x, ier = cgn.fix(np.array(x3), g)
    r = cgn.flow(x, g)
    return np.array(list(x) + [r[1]])


if __name__ == '__main__':
    glo, ghi, outf = float(sys.argv[1]), float(sys.argv[2]), sys.argv[3]
    x3 = np.load('x1_start.npy') if len(sys.argv) < 5 else np.load(sys.argv[4])
    g = glo
    w = 1e-4 if len(sys.argv) < 6 else float(sys.argv[5])
    res = []
    xcur = numeric_fix(x3, glo)
    t0 = time.time()
    while g < ghi:
        g2 = min(g + w, ghi)
        gm = 0.5 * (g + g2)
        xm = numeric_fix(xcur[:3], gm)
        xl = numeric_fix(xm[:3], g)
        xh = numeric_fix(xm[:3], g2)
        spread = np.maximum(np.abs(xh - xm), np.abs(xl - xm))
        rad = list(2.0 * spread + 1e-12)
        r = verify(list(xm), rad, repr(g), repr(g2))
        good = r['ok'] and r.get('stable') and r.get('strike')
        if good:
            res.append(dict(glo=repr(g), ghi=repr(g2), xc=list(map(float, xm)), rad=rad, jury_min=r['jury_min'], K=r['K']))
            g = g2
            xcur = xh
            w *= 1.3
        else:
            w *= 0.5
            if w < 1e-12:
                print('FAILED at', g, r, flush=True)
                break
        print('%.10f w=%.2e ok=%s stable=%s strike=%s jury_min=%s t=%.0f' % (g, w, r['ok'], r.get('stable'), r.get('strike'), r.get('jury_min'), time.time() - t0), flush=True)
        json.dump(dict(glo=sys.argv[1], ghi=sys.argv[2], done=g, intervals=res), open(outf, 'w'))
