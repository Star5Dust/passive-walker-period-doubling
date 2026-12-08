# -*- coding: utf-8 -*-
"""Theorem A analogue by multiple shooting: for every gamma in an interval, existence and uniqueness of the
period-1 gait in a box (parametric Krawczyk), stability (spectral radius bound of the reduced monodromy via
a norm in an approximate real eigenbasis), and a valid first strike.
Usage: python3 sweep1m.py glo ghi out.json [w0]"""
import sys, json, time
import numpy as np
from flint import arb
import cgr, cgm, cgn, ms1
from tputil import coeff, unit, const

ONE, ZERO = arb(1), arb(0)
cgr.setprec(128)
K = 8
cgm.CFG['N'] = 16
cgm.CFG['H'] = arb(1) / 4


def numeric_u(x3, g, k=K):
    x, ier = cgn.fix(np.array(x3), g)
    r = cgn.flow(x, g, full=True)
    T = r[1]
    u = list(x) + [T]
    for j in range(1, k):
        u += list(r[2].sol(j * T / k))
    return np.array(u)


def inv3(B):
    a, b, c = B[0]; d, e, f = B[1]; g, h, i = B[2]
    A_ = e * i - f * h; B_ = -(d * i - f * g); C_ = d * h - e * g
    det = a * A_ + b * B_ + c * C_
    adj = [[A_, -(b * i - c * h), b * f - c * e],
           [B_, a * i - c * g, -(a * f - c * d)],
           [C_, -(a * h - b * g), a * e - b * d]]
    return [[adj[r][s] / det for s in range(3)] for r in range(3)]


def specrad_bound(A):
    """rho(A) <= sqrt(||B||_1 ||B||_inf), B = W^{-1} A W, W real eigenbasis (float), W^{-1} by arb."""
    An = np.array([[float(x.mid()) for x in r] for r in A])
    w, V = np.linalg.eig(An)
    cols, used = [], set()
    for i in range(3):
        if i in used:
            continue
        if abs(w[i].imag) > 1e-12:
            j = [l for l in range(3) if l != i and abs(w[l] - np.conj(w[i])) < 1e-9][0]
            used |= {i, j}
            cols += [V[:, i].real, V[:, i].imag]
        else:
            used.add(i)
            cols.append(V[:, i].real)
    W = [[arb(float(cols[c][r])) for c in range(3)] for r in range(3)]
    Wi = inv3(W)
    AW = [[sum((A[r][l] * W[l][c] for l in range(3)), ZERO) for c in range(3)] for r in range(3)]
    B = [[sum((Wi[r][l] * AW[l][c] for l in range(3)), ZERO) for c in range(3)] for r in range(3)]
    # upper bounds kept as arb (exact upper endpoints, no rounding to double)
    cs = [sum((abs(B[r][c]) for r in range(3)), ZERO).upper() for c in range(3)]
    rs = [sum((abs(B[r][c]) for c in range(3)), ZERO).upper() for r in range(3)]
    n1, ni = cs[0], rs[0]
    for x in cs[1:]:
        n1 = n1.union(x).upper()
    for x in rs[1:]:
        ni = ni.union(x).upper()
    bound = (n1 * ni).sqrt()
    return bound


def strike_ok(segs, gam, sub=4):
    N = cgm.CFG['N']
    for js, (_, _, P) in enumerate(segs):
        for ip, pc in enumerate(P):
            for j in range(sub):
                s = (pc.h * j / sub).union(pc.h * (j + 1) / sub)
                st = []
                for i in range(4):
                    Ci = [pc.C[k][i] for k in range(N + 1)]
                    st.append(const(cgr.tp_eval_s(Ci, pc.R[i], s, N)))
                ts, tn, ws, wn = st
                if js == len(segs) - 1 and ip == len(P) - 1 and j == sub - 1:
                    if not ((ws + wn > 0) is True and (tn < ts) is True):
                        return False
                elif not ((tn - ts > 0) is True or (ts + tn - 2 * gam < 0) is True):
                    return False
    return True


def verify(uc, rad, glo, ghi):
    k = K
    m = 4 * k
    Gam = arb(glo).union(arb(ghi))
    gm = arb(Gam.mid())
    ua = [arb(v) for v in uc]
    r0, _ = ms1.build(ua, gm, k, D=0)
    F0 = [const(r) for r in r0]
    U = [arb(uc[i], rad[i]) for i in range(m)]
    rB, segs = ms1.build(U, Gam, k, keep=True)
    J = ms1.jac(rB, m + 1)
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
    A = ms1.monodromy(segs, U, Gam, k)
    try:
        rho = specrad_bound(A)
        out['rho'] = float(rho.upper())
        st1 = (rho < 1) is True
    except Exception:
        out['rho'] = None
        st1 = False
    import sweep1
    Jq = sweep1.jury(A)
    out['jury_min'] = min(float(x.lower()) for x in Jq)
    st2 = all((x > 0) is True for x in Jq)
    out['stable'] = st1 or st2
    out['test'] = 'norm' if st1 else ('jury' if st2 else 'none')
    out['strike'] = strike_ok(segs, Gam)
    out['K'] = [x.str(15) for x in Kx[:4]]
    return out


if __name__ == '__main__':
    glo, ghi, outf = float(sys.argv[1]), float(sys.argv[2]), sys.argv[3]
    w = float(sys.argv[4]) if len(sys.argv) > 4 else 1e-4
    x3 = np.load('x1_start.npy')
    g = glo
    ucur = numeric_u(x3, glo)
    res = []
    t0 = time.time()
    while g < ghi:
        g2 = min(g + w, ghi)
        gmid = 0.5 * (g + g2)
        um = numeric_u(ucur[:3], gmid)
        ul = numeric_u(um[:3], g)
        uh = numeric_u(um[:3], g2)
        spread = np.maximum(np.abs(uh - um), np.abs(ul - um))
        rad = list(1.5 * spread + 0.05 * spread.max() + 1e-14)
        r = verify(list(um), rad, repr(g), repr(g2))
        good = r['ok'] and r.get('stable') and r.get('strike')
        if good:
            res.append(dict(glo=repr(g), ghi=repr(g2), uc=list(map(float, um)), rad=rad, rho=r['rho'], jury_min=r['jury_min'], test=r['test'], K=r['K']))
            g = g2
            ucur = uh
            w *= 1.15
        else:
            w *= 0.5
            if w < 1e-12:
                print('FAILED at', g, r, flush=True)
                break
        print('%.10f w=%.2e ok=%s ratio=%.3f stable=%s rho=%s jury=%s strike=%s t=%.0f' % (g, w, r['ok'], r['ratio'], r.get('stable'), r.get('rho'), r.get('jury_min'), r.get('strike'), time.time() - t0), flush=True)
        json.dump(dict(glo=sys.argv[1], ghi=sys.argv[2], done=g, intervals=res), open(outf, 'w'))
