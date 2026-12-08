# -*- coding: utf-8 -*-
"""Linking of the period-2 tubes of Theorem D into one continuous branch, and to the neighbouring pieces.
Each tube record (sweept.py) certifies, for every gamma in its interval, a unique zero z_i(gamma) of the
period-2 multiple-shooting system F(u, gamma) = 0 in the cross-section p_i(gamma) + prod[-E_ij, E_ij]; only
Emax_i = max_j E_ij is stored, so  z_i(gamma) in  B_i(gamma) = p_i(gamma) + [-Emax_i - SL, Emax_i + SL]^m
(SL absorbs the rounding of the stored centre to double precision).
  joint i|i+1 at the common slope g*:  H = hull(B_i(g*), B_{i+1}(g*)).  If  sum_j |(I - C D_uF(H, g*))_{ij}| r_j < r_i
  for all i (r = half-widths of H, C = approximate inverse), F(., g*) is injective on H, so z_i(g*) = z_{i+1}(g*).
  top of the amplitude branch (sweepq.py, a = a_top):  its point (U0, U1, gamma_E) lies in a small box; with
  G = enclosure of gamma_E and H = hull(B_i(G), point box) the same test on (H, G) gives z_i(gamma_E) = the point.
  last tube | endpiece (endpiece.py, single shooting box W for gamma in [ga, gamma2*]):  the (x, T) coordinates of
  B_last(ga) lie inside W, so the tube's gait at ga is the unique one in W.
Within a tube / the box W the Jacobian is nonsingular, so each piece is a continuous curve; the links make
gamma -> gait continuous on the whole range.
Theorem A (period 1): run with CG_N=1 (tubes T1a, T1b and endpiece_n1).
Usage: python3 linkd.py out.json [nproc [end|top|joints]]"""
import sys, json, time, os
from fractions import Fraction
import numpy as np
from multiprocessing import Pool
from flint import arb
import cgr, cgm, msn

ONE, ZERO = arb(1), arb(0)
cgr.setprec(128)
K = 8
NP = int(os.environ.get('CG_N', '2'))   # period of the gaits (1: Theorem A, 2: Theorem D)
M = 32 * NP
SL = 1e-13
cgm.CFG['H'] = arb(1) / 4
# default: working-directory layout (runsA/, runsG/); with CG_RES=<results dir> the archived layout is used
RES = os.environ.get('CG_RES')
if RES:
    FILES = [os.path.join(RES, 'T%d%s.json' % (NP, c)) for c in ('abcd' if NP == 2 else 'ab')]
    QTOP = os.path.join(RES, 'gap', 'q1.json')
    ENDP = os.path.join(RES, 'endpiece_n%d.json' % NP)
else:
    FILES = ['runsA/T%d%s.json' % (NP, c) for c in ('abcd' if NP == 2 else 'ab')]
    QTOP = 'runsG/q1_final.json'
    ENDP = 'endpiece_n%d.json' % NP


def load():
    iv = []
    for f in FILES:
        iv += json.load(open(f))['intervals']
    iv.sort(key=lambda r: float(r['glo']))
    return iv


def tube_box(r, g):
    """B_i(g): list of arb balls (g arb, thin or not)."""
    d = g - arb(float(r['gm']))
    return [arb(r['uc'][j]) + arb(r['v'][j]) * d + arb(0, r['E'] + SL) for j in range(M)]


def hull(A, Bx):
    return [A[j].union(Bx[j]) for j in range(M)]


def injective(H, g, D=1):
    """Injectivity of F(., gamma) on the box H for every gamma in g: with R = I - C D_uF(H, g) (interval matrix)
    a positive weight vector wt with |R| wt < wt (componentwise) gives ||R||_wt < 1 in the weighted max norm,
    so I - R~ is invertible for every R~ in R and, by the row-wise mean value theorem on the convex set H,
    F(u1) = F(u2) implies u1 = u2.  D = 2: D_uF(H) is enclosed by the mean-value form J(c) + D2F(H)(H - c)."""
    cgm.CFG['N'] = 16
    if D == 1:
        res, _ = msn.build(H, g, NP, K, D=1)
        J = msn.jac(res, M + 1)
    else:
        c = [arb(x.mid()) for x in H]
        gc = arb(g.mid())
        r0, _ = msn.build(c, gc, NP, K, D=1)
        J = msn.jac(r0, M + 1)
        rU, _ = msn.build(H, g, NP, K, D=2)
        z = [H[j] - c[j] for j in range(M)] + [g - gc]
        for i in range(M):
            row = J[i]
            for e, cf in rU[i].c.items():
                if sum(e) != 2:
                    continue
                idx = [j for j, p in enumerate(e) if p]
                if len(idx) == 1:
                    l = idx[0]
                    if l < M:
                        row[l] = row[l] + 2 * cf * z[l]
                else:
                    a_, b_ = idx
                    if a_ < M:
                        row[a_] = row[a_] + cf * z[b_]
                    if b_ < M:
                        row[b_] = row[b_] + cf * z[a_]
    Jm = np.array([[float(J[i][j].mid()) for j in range(M)] for i in range(M)])
    Cf = np.linalg.inv(Jm)
    C = [[arb(float(Cf[i][j])) for j in range(M)] for i in range(M)]
    R = [[abs((ONE if i == j else ZERO) - sum((C[i][l] * J[l][j] for l in range(M)), ZERO)) for j in range(M)] for i in range(M)]
    Rf = np.array([[float(R[i][j].upper()) for j in range(M)] for i in range(M)]) + 1e-12
    wt = np.ones(M)
    for _ in range(200):
        wt = Rf.dot(wt)
        wt /= wt.max()
    wt = np.maximum(wt, 1e-6)
    wa = [arb(float(x)) for x in wt]
    worst = 0.0
    for i in range(M):
        s = sum((R[i][j] * wa[j] for j in range(M)), ZERO)
        if not (s < wa[i]):
            return False, float((s / wa[i]).upper())
        worst = max(worst, float((s / wa[i]).upper()))
    return True, worst


def joint(args):
    i, ri, rn = args
    t0 = time.time()
    g = arb(ri['ghi'])
    assert Fraction(ri['ghi']) == Fraction(rn['glo'])   # exact decimal equality of the common endpoint
    H = hull(tube_box(ri, g), tube_box(rn, g))
    try:
        ok, ratio = injective(H, g)
        if not ok:
            ok, ratio = injective(H, g, D=2)
            ratio = 'D2:%s' % ratio
    except Exception as e:
        ok, ratio = False, repr(e)
    return dict(i=i, g=ri['ghi'], ok=ok, ratio=ratio, rmax=max(float(x.rad()) for x in H), t=time.time() - t0)


def top_link(iv, qfile):
    top = json.load(open(qfile))['intervals'][0]
    a = arb(top['a_hi'])
    da = a - arb(float(top['am']))
    Z = [arb(top['Za'][j]) + arb(top['v'][j]) * da + arb(top['Kx'][j][0]) + arb(0, top['Kx'][j][1] * (1 + 1e-9) + 1e-27)
         for j in range(M)]
    m, d, gE = Z[:32], [ONE] + Z[32:63], Z[63]
    U0 = [m[j] + a * d[j] for j in range(32)]
    U1 = [m[j] - a * d[j] for j in range(32)]
    cand = [r for r in iv if arb(r['glo']) < gE and gE < arb(r['ghi'])]
    if len(cand) != 1:
        return dict(ok=False, why='gamma_E not strictly inside one tube interval')
    r = cand[0]
    Bx = tube_box(r, gE)
    out = dict(gamma_E=gE.str(20), tube=[r['glo'], r['ghi']], a=top['a_hi'])
    for name, P in (('U0U1', U0 + U1), ('U1U0', U1 + U0)):
        if abs(float(P[0].mid()) - float(Bx[0].mid())) > 1e-3:
            continue
        ok, ratio = injective(hull(Bx, P), gE)
        out.update(ok=ok, ratio=ratio, phase=name, dist=max(float(abs(P[j] - Bx[j].mid()).upper()) for j in range(M)))
        return out
    out.update(ok=False, why='no phase matches')
    return out


def end_link(iv):
    e = json.load(open(ENDP))
    ga = arb(e['ga'])
    r = iv[-1]
    S = arb(float(r['gm'])) + arb(0, float(r['w']) / 2)
    cover = S.contains(ga)
    Bx = tube_box(r, ga)
    idx = [32 * s_ + q for s_ in range(NP) for q in range(4)]
    W = [arb(float(e['W_mid'][q])) + arb(0, float(e['W_rad'][q])) for q in range(4 * NP)]
    inside = all(W[q].contains(Bx[idx[q]]) for q in range(4 * NP))
    flags = e['krawczyk'] and e['others'] and e['strike']
    return dict(ok=bool(cover and inside and flags), cover=cover, inside=inside, endpiece_flags=flags, ga=e['ga'],
                margin=min(float(e['W_rad'][q]) - float(abs(Bx[idx[q]] - arb(float(e['W_mid'][q]))).upper()) for q in range(4 * NP)))


if __name__ == '__main__':
    outf = sys.argv[1]
    nproc = int(sys.argv[2]) if len(sys.argv) > 2 else 4
    only = sys.argv[3] if len(sys.argv) > 3 else None
    iv = load()
    print('tubes:', len(iv), iv[0]['glo'], iv[-1]['ghi'], flush=True)
    out = {}
    if only is None or only == 'end':
        out['end'] = end_link(iv); print('end link:', out['end'], flush=True)
    if NP == 2 and (only is None or only == 'top'):
        out['top'] = top_link(iv, QTOP); print('top link:', out['top'], flush=True)
    if only is None or only == 'joints' or (only or '').startswith('test'):
        jobs = [(i, iv[i], iv[i + 1]) for i in range(len(iv) - 1)]
        if (only or '').startswith('test'):
            jobs = [jobs[int(q)] for q in only[4:].split(',')]
        res = []
        with Pool(nproc) as p:
            for rj in p.imap_unordered(joint, jobs, chunksize=1):
                res.append(rj)
                print('joint %3d g=%s ok=%s ratio=%s rmax=%.2e t=%.0f' % (rj['i'], rj['g'], rj['ok'], rj['ratio'], rj['rmax'], rj['t']), flush=True)
        res.sort(key=lambda q: q['i'])
        out['joints'] = res
        out['joints_ok'] = all(q['ok'] for q in res)
        print('joints ok: %d of %d' % (sum(q['ok'] for q in res), len(res)), flush=True)
    json.dump(out, open(outf, 'w'), indent=1)
