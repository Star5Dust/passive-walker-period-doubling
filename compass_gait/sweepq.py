# -*- coding: utf-8 -*-
"""Tube sweep of the period-2 branch in desingularised coordinates (see sweepz.py for the set-up), with the
second-derivative enclosures of
      A(Z, a) = [Psi(m + a d) - Psi(m - a d)] / (2a) + E d = (1/2) int_{-1}^{1} D R1(m + s a d)[d] ds + 2 E d
computed from the integral form (no division by a): for every piece I_p of [-1, 1] (pieces do not straddle 0)
the native third-order jets of R1 are enclosed on the box H_p = m + I_p a d, composed with
      U = (m + dm) + s (a + da)(d + dd) + tau (d + dd)
as polynomials in s, the tau^1 part is taken and s^k is integrated exactly over I_p (weighted mean value).
S = [F0 + F1]/2 is composed directly from the native second-order jets at the two end boxes.
The centre (thin) evaluation uses the direct formulas (sweepz.build_z).
Certified for every a in each interval: unique zero in the tube cross-section; d gamma / d a > 0 on the curve;
the three Jury conditions other than p(1) > 0 on the native end boxes; strike conditions on the end boxes.
Usage: python3 sweepq.py a_hi a_lo out.json start.npy gamma_start w0 [p1] [resume=earlier.json]"""
import sys, json, time
import numpy as np
from flint import arb
import cgr, cgm, cgn, msn, sweep1, sweep1m, sweepn
import sweepz
from sweepz import zvars, start_point, link, pack, B, NZ, NV, K, build_z, jacz
from tputil import const, coeff, unit
from tpoly import TP

ONE, ZERO = arb(1), arb(0)
EFAC = 4.0
RPIECE = 0.016
NSUB = 6
TAU, SIG, AVAR = NZ + 1, NZ + 2, NZ


def mono_mul(a, b):
    d = dict(a)
    for v, p in b:
        d[v] = d.get(v, 0) + p
    return tuple(sorted(d.items()))


def keep_mono(m):
    za = 0
    for v, p in m:
        if v <= AVAR:
            za += p
        elif v == TAU and p > 1:
            return False
    return za <= 2


def pmul(P, Q):
    out = {}
    for ma, ca in P.items():
        for mb, cb in Q.items():
            m = mono_mul(ma, mb)
            if not keep_mono(m):
                continue
            c = ca * cb
            out[m] = out[m] + c if m in out else c
    return out


def S_quad(Zh, Apar):
    """Native n=2, D=2 box evaluation at the end boxes; returns S (B TPs in NV vars) and the segments."""
    cgm.CFG['N'] = sweepz.N_BOX
    D = 2
    M_, Dd, G, Aa = zvars(Zh, Apar, D)
    phi = [M_[j] + Aa * Dd[j] for j in range(B)] + [M_[j] - Aa * Dd[j] for j in range(B)] + [G]
    z0 = (0,) * NV
    base = [p.c[z0] for p in phi]
    res, segs = msn.build(base[:NZ], base[NZ], 2, K, keep=True, D=D)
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
    half = ONE / 2
    S = [(out[i] + out[B + i]) * half for i in range(B)]
    return S, segs, base


_CTX = {}


def _piece(args):
    s0, s1 = args
    cgr.setprec(128)
    cgm.CFG['N'] = sweepz.N_BOX
    m0, d0, g0, Apar = _CTX['v']
    Ip = arb(s0).union(arb(s1))
    H = [m0[l] + Ip * Apar * d0[l] for l in range(B)]
    res, _ = msn.build(H, g0, 1, K, keep=False, D=3)
    dev = []
    for l in range(B):
        P = {((l, 1),): ONE, ((AVAR, 1), (SIG, 1)): d0[l], ((TAU, 1),): d0[l]}
        if l >= 1:
            j = B - 1 + l
            P[((j, 1), (SIG, 1))] = Apar
            P[((j, 1), (AVAR, 1), (SIG, 1))] = ONE
            P[((j, 1), (TAU, 1))] = ONE
        dev.append(P)
    dev.append({((NZ - 1, 1),): ONE})
    cache = {}

    def prod(idx):
        if len(idx) == 1:
            return dev[idx[0]]
        if idx in cache:
            return cache[idx]
        r_ = pmul(prod(idx[:-1]), dev[idx[-1]])
        cache[idx] = r_
        return r_
    wk = [(arb(s1) ** (k + 1) - arb(s0) ** (k + 1)) / (k + 1) for k in range(4)]
    out = []
    for i in range(B):
        acc = {}
        for e, c in res[i].c.items():
            idx = []
            for j, p in enumerate(e):
                idx += [j] * p
            if not idx:
                continue
            for mno, cf in prod(tuple(idx)).items():
                tau = 0; sg = 0; za = []
                for v, p in mno:
                    if v == TAU:
                        tau = p
                    elif v == SIG:
                        sg = p
                    else:
                        za.append((v, p))
                if tau != 1 or sum(p for _, p in za) != 2:
                    continue
                key = tuple(za)
                val = c * cf * wk[sg] / 2
                acc[key] = acc[key] + val if key in acc else val
        # serialise: decimal midpoint + inflated radius (enclosure preserved)
        out.append([(key, v.mid().str(40, radius=False), float(v.rad()) * (1 + 1e-9) + abs(float(v.mid())) * 1e-36 + 1e-300)
                    for key, v in acc.items()])
    return out


def A_quad(Zh, Apar):
    """Degree-2 coefficients (in the NV variables (Z, a)) of A on the tube hull, from the integral form."""
    import multiprocessing as mp
    m0 = Zh[:B]
    d0 = [ONE] + Zh[B:NZ - 1]
    g0 = Zh[NZ - 1]
    dmax = max(float(abs(x).upper()) for x in d0)
    nside = max(1, int(np.ceil(float(Apar.upper()) * dmax / RPIECE)))
    cuts = [k / nside for k in range(nside + 1)]
    pieces = [(-cuts[k + 1], -cuts[k]) for k in range(nside)] + [(cuts[k], cuts[k + 1]) for k in range(nside)]
    _CTX['v'] = (m0, d0, g0, Apar)
    with mp.get_context('fork').Pool(min(4, len(pieces))) as pool:
        parts = pool.map(_piece, pieces)
    quad = [dict() for _ in range(B)]
    for part in parts:
        for i in range(B):
            acc = quad[i]
            for key, ms, rd in part[i]:
                ex = [0] * NV
                for v, p in key:
                    ex[v] = p
                ex = tuple(ex)
                val = arb(ms) + arb(0, rd)
                acc[ex] = acc[ex] + val if ex in acc else val
    return [TP(q, NV, 2) for q in quad]


EST = dict(c=0.0)


def centre(Zc, am, iters=3):
    Za = [x if isinstance(x, arb) else arb(x) for x in Zc]
    a = arb(am)
    for it in range(iters + 1):
        r0, segc = build_z(Za, a, D=1)
        J0 = jacz(r0)
        F0 = [const(r) for r in r0]
        Cf = np.linalg.inv(np.array([[float(J0[i][j].mid()) for j in range(NZ)] for i in range(NZ)]))
        if it < iters:
            C = [[arb(float(Cf[i][j])) for j in range(NZ)] for i in range(NZ)]
            Za = [arb((Za[i] - sum((C[i][j] * F0[j] for j in range(NZ)), ZERO)).mid()) for i in range(NZ)]
    return Za, J0, F0, Cf, segc


def verify(w, am, cen, retry=True):
    M = NZ
    Za, J0, F0, Cf = cen[:4]
    a0 = arb(am)
    Dl = arb(0, w / 2)
    Apar = a0 + Dl
    C = [[arb(float(Cf[i][j])) for j in range(M)] for i in range(M)]
    vf = -Cf.dot(np.array([float(J0[i][M].mid()) for i in range(M)]))
    v = [float(x) for x in vf]
    vmax = max(abs(x) for x in v)
    e0 = max(1e-1 * vmax * w, 6.0 * EST['c'] * w * w) + 1e-18
    U = [Za[j] + arb(0, abs(v[j]) * w / 2 + e0) for j in range(M)]
    t0 = time.time()
    Sq, segU, base = S_quad(U, Apar)
    t1 = time.time()
    Aq = A_quad(U, Apar)
    t2 = time.time()
    rU = Sq + Aq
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
    out = dict(ok=False, ratio=9.0, Za=Za, v=v, times=(t1 - t0, t2 - t1), cfm=cfm, e0=e0)
    if max(E) > e0:
        if retry:
            return verify(w, am, cen, retry=False)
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
    out.update(ok=ok, ratio=max(float(abs(Kx[i]).upper()) / E[i] for i in range(M)),
               Rn=max(float(sum((abs(R[i][j]) for j in range(M)), ZERO).upper()) for i in range(M)))
    if not ok:
        return out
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
    # Jury conditions on the solution curve: monodromy in the native variables, mean-value form about the
    # thin centre with first derivatives enclosed on the native hull (segU) and the native deviation of the
    # curve  U0 = m + a d,  U1 = m - a d,  (Z, a) = (Za + v delta + Kx, am + delta).
    Ac = msn.monodromy(cen[4], 2, K)
    AT = msn.monodromy_tp(segU, 2, K)
    Kc = Kx
    vm = vv[:B]
    vd = [ZERO] + vv[B:M - 1]
    dc = [ONE] + Za[B:M - 1]
    Km = Kc[:B]
    Kd = [ZERO] + Kc[B:M - 1]
    zn = []
    for j in range(B):
        zn.append((vm[j] + dc[j] + a0 * vd[j]) * Dl + vd[j] * Dl * Dl + Km[j] + Apar * Kd[j])
    for j in range(B):
        zn.append((vm[j] - dc[j] - a0 * vd[j]) * Dl - vd[j] * Dl * Dl + Km[j] - Apar * Kd[j])
    zn.append(vv[M - 1] * Dl + Kc[M - 1])
    nvn = 2 * B + 1
    Am = [[Ac[p][q] + sum((coeff(AT[p][q], unit(j, nvn)) * zn[j] for j in range(nvn)), ZERO) for q in range(3)] for p in range(3)]
    Jq = sweep1.jury(Am)
    jl = [float(x.lower()) for x in Jq]
    out['jury'] = jl
    out['others'] = all(jl[i] > 0 for i in (1, 2, 3))
    out['p1'] = jl[0] > 0
    gam_tube = Za[M - 1] + vv[M - 1] * Dl + arb(0, E[M - 1])
    out['strike'] = sweepn.strike_all(segU, base[NZ])
    out['E'] = E
    out['Kx'] = Kx
    out['gam'] = gam_tube.str(20)
    out['gam_lo'] = gam_tube.lower().str(25, radius=False)
    return out


if __name__ == '__main__':
    a_hi, a_lo, outf = float(sys.argv[1]), float(sys.argv[2]), sys.argv[3]
    x3 = np.load(sys.argv[4])[:3]
    g0 = float(sys.argv[5])
    w = float(sys.argv[6])
    need_p1 = len(sys.argv) > 7 and sys.argv[7] == 'p1'
    resume = [x for x in sys.argv if x.startswith('resume=')]
    wfail = None
    if resume:
        # continue below the last interval of an earlier sweep file (gapcheck.py verifies the link rigorously)
        last = json.load(open(resume[0][7:]))['intervals'][-1]
        a = float(last['a_lo'])
        Zprev = [arb(s) for s in last['Za']]
        vprev, aprev = last['v'], float(last['am'])
        prev = dict(Za=Zprev, v=vprev, E=last['E'],
                    Kx=[arb(q[0]) + arb(0, q[1] * (1 + 1e-9) + 1e-40) for q in last['Kx']], am=aprev)
        a_hi = a
        print('resume below a =', a, flush=True)
    else:
        Zs, a_num = start_point(x3, g0)
        print('start: numeric amplitude', a_num, flush=True)
        a = a_hi
        Zprev, vprev, aprev = Zs, None, a_num
        prev = None
    wnext = w
    if need_p1:
        w = 1e-9
    res = []
    t0 = time.time()
    while a > a_lo:
        w = min(w, 0.6 * a)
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
            if need_p1 and len(res) == 1:
                w = wnext
            else:
                w = w * 1.25
                if wfail is not None:
                    w = min(w, 0.9 * wfail)
        else:
            wfail = w
            w *= 0.72
            if w < 1e-13:
                print('FAILED at', a, {q: r[q] for q in r if q not in ('Za', 'v', 'E', 'Kx')}, flush=True)
                break
        Zprev, vprev, aprev = r['Za'], r['v'], am
        print('a=%.6e w=%.2e ok=%s ratio=%.3f Rn=%s gp=%s others=%s p1=%s strike=%s link=%s jury=%s gam=%s cfm=%.2e e0=%.2e times=%s t=%.0f' % (
            a, w, r['ok'], r['ratio'], r.get('Rn'), r.get('gp'), r.get('others'), r.get('p1'), r.get('strike'),
            (res[-1]['linked_to_prev'] if good else '-'), ['%.3g' % x for x in r.get('jury', [])], r.get('gam'),
            r['cfm'], r['e0'], ['%.0f' % x for x in r['times']], time.time() - t0), flush=True)
        json.dump(dict(a_hi=repr(a_hi), a_lo=sys.argv[2], done=a, intervals=res), open(outf, 'w'))
