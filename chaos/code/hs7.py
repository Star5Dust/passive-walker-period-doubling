# -*- coding: utf-8 -*-
"""Rigorous P^K images of boundaries and middle curves of the curved-edge h-sets, for slopes [g0-rg, g0+rg]
(dyadic, so that halving is exact), and the covering checks N_i => N_j.
usage: python hs7.py des.json g0 rg smax smaxg outprefix"""
import json, math, os, subprocess, sys, time, pickle
import numpy as np
from concurrent.futures import ThreadPoolExecutor
from flint import arb, ctx
from geom import Poly, HSet, validity, disjoint, ball
ctx.prec = 128
WALKCAP = "/home/user/chaos/v2/capd/walkcap"; NPROC = 4
from fractions import Fraction as Fr
INSCALE = [0.0]   # max over every job input of max_k (|c_k| + sum_i |g_{i,k}|)
SPLITCHK = [0, 0.0]  # number of split children certified, worst residual / pad ratio

def fl(x): return float(x.mid())
def up(x): return float(abs(x).upper()) * (1 + 1e-12) + 1e-300

def run_jobs(lines):
    if not lines: return []
    chunks = [lines[k::NPROC] for k in range(NPROC)]
    def work(ch):
        p = subprocess.run([WALKCAP], input="\n".join(ch) + "\n", capture_output=True, text=True)
        return p.stdout.strip().split("\n") if p.stdout.strip() else []
    with ThreadPoolExecutor(NPROC) as ex: outs = list(ex.map(work, chunks))
    res = {}
    for o in outs:
        for l in o: res[l.split()[0]] = l
    return [res.get(l.split()[0], l.split()[0] + " FAIL missing") for l in lines]

def job_line(pid, p):
    for k in range(2):
        INSCALE[0] = max(INSCALE[0], abs(p['c'][k]) + sum(abs(v[k]) for v in p['gens']))
    h = float.hex
    s = "%s %s %s %d" % (pid, h(p['c'][0]), h(p['c'][1]), len(p['gens']))
    for v in p['gens']: s += " %s %s" % (h(v[0]), h(v[1]))
    return s + " %s %s" % (h(p['glo']), h(p['ghi']))

def parse(line, p):
    f = line.split()
    if f[1] != "OK": return None, " ".join(f[1:])
    m = int(f[4]); gens = [[float.fromhex(f[5+2*i]), float.fromhex(f[6+2*i])] for i in range(m)]
    e = list(map(float.fromhex, f[5+2*m:9+2*m]))
    # error box e0 in [e[0],e[1]], e1 in [e[2],e[3]]: recentre into the centre (exactly representable shift is not
    # needed: keep symmetric radius about 0)
    ex = max(abs(e[0]), abs(e[1])) * (1 + 1e-12); ey = max(abs(e[2]), abs(e[3])) * (1 + 1e-12)
    return dict(c=[float.fromhex(f[2]), float.fromhex(f[3])], gens=gens, ex=ex, ey=ey, glo=p['glo'], ghi=p['ghi'], tag=p['tag']), None

def normalize(p):
    """gens -> [slope gen, main gen (enlarged), normal gen]; all other vectors (incl. axis error box) are decomposed
    rigorously on (main, normal) and absorbed.  Tiny axis pads cover float rounding of the rescaled generators."""
    gens = p['gens']; g0, rest = gens[0], gens[1:]
    ex, ey = p.get('ex', 0.0), p.get('ey', 0.0)
    others = []
    if ex > 0: others.append([ex, 0.0])
    if ey > 0: others.append([0.0, ey])
    if not rest: rest = [[0.0, 0.0]]
    k = max(range(len(rest)), key=lambda i: math.hypot(*rest[i]))
    gm = rest[k]; others += [v for i, v in enumerate(rest) if i != k]
    Lm = math.hypot(*gm)
    if Lm == 0.0:
        sx = sum(abs(v[0]) for v in others) * (1 + 1e-12); sy = sum(abs(v[1]) for v in others) * (1 + 1e-12)
        return dict(c=p['c'], gens=[g0, [sx, 0.0], [0.0, sy]], ex=0.0, ey=0.0, glo=p['glo'], ghi=p['ghi'], tag=p['tag'])
    nv = [-gm[1] / Lm, gm[0] / Lm]
    a00, a01, a10, a11 = arb(gm[0]), arb(nv[0]), arb(gm[1]), arb(nv[1])
    det = a00 * a11 - a01 * a10
    A = arb(0); B = arb(0)
    for v in others:
        if v[0] == 0.0 and v[1] == 0.0: continue
        al = (arb(v[0]) * a11 - a01 * arb(v[1])) / det
        be = (a00 * arb(v[1]) - a10 * arb(v[0])) / det
        A += abs(al); B += abs(be)
    lam = float(A.upper()) * (1 + 1e-12) + 1.0
    Bu = float(B.upper()) * (1 + 1e-12)
    m2 = [gm[0] * lam, gm[1] * lam]; n2 = [nv[0] * Bu, nv[1] * Bu]
    pad = 4.5e-16 * (abs(m2[0]) + abs(m2[1]) + abs(n2[0]) + abs(n2[1])) + 1e-300
    out = [g0, m2]
    if Bu > 0: out.append(n2)
    out += [[pad, 0.0], [0.0, pad]]
    return dict(c=p['c'], gens=out, ex=0.0, ey=0.0, glo=p['glo'], ghi=p['ghi'], tag=p['tag'])

def split_main(p, smax):
    gm = p['gens'][1]; L = math.hypot(*gm)
    if L <= smax: return [p]
    k = int(math.ceil(L / smax)); out = []
    for j in range(k):
        t = (2 * j + 1) / k - 1
        c = [p['c'][0] + t * gm[0], p['c'][1] + t * gm[1]]
        gens = [p['gens'][0], [gm[0] / k * (1 + 1e-13), gm[1] / k * (1 + 1e-13)]] + p['gens'][2:] + [[1e-15, 0.0], [0.0, 1e-15]]
        # exact certificate: parent points with main coefficient r = t_j + s/k (s in [-1,1]) are
        # c + t_j gm + s gm/k + rest = c_j + s' gnew + rest + residual, with s' = s/(1+1e-13) and
        # |residual_x| <= |c + t_j gm - c_j|_x + |gnew/(1+1e-13) - gm/k|_x  <= 1e-15 (axis pad)
        F = Fr(1 + 1e-13); tj = Fr(2 * j + 1, k) - 1
        for a in range(2):
            r = abs(Fr(p['c'][a]) + tj * Fr(gm[a]) - Fr(c[a])) + abs(Fr(gens[1][a]) / F - Fr(gm[a]) / k)
            SPLITCHK[1] = max(SPLITCHK[1], float(r / Fr(1e-15)))
            assert r <= Fr(1e-15), "split_main certificate failed"
        SPLITCHK[0] += 1
        out.append(normalize(dict(c=c, gens=gens, glo=p['glo'], ghi=p['ghi'], tag=p['tag'])))
    return out

def split_slope(p, smaxg, depth=0):
    """halve the slope interval while the slope generator is longer than smaxg (exact dyadic halving)"""
    v0 = p['gens'][0]
    if math.hypot(*v0) <= smaxg or depth > 30: return [p]
    gm = (p['glo'] + p['ghi']) / 2
    assert gm - p['glo'] == p['ghi'] - gm
    out = []
    for sgn, (lo, hi) in ((-1, (p['glo'], gm)), (1, (gm, p['ghi']))):
        c = [p['c'][0] + sgn * v0[0] / 2, p['c'][1] + sgn * v0[1] / 2]
        gens = [[v0[0] / 2, v0[1] / 2]] + p['gens'][1:] + [[1e-15, 0.0], [0.0, 1e-15]]
        for a in range(2):   # exact certificate: child centre and half slope generator vs ideal values
            r = abs(Fr(p['c'][a]) + sgn * Fr(v0[a]) / 2 - Fr(c[a])) + abs(Fr(gens[0][a]) - Fr(v0[a]) / 2)
            SPLITCHK[1] = max(SPLITCHK[1], float(r / Fr(1e-15)))
            assert r <= Fr(1e-15), "split_slope certificate failed"
        SPLITCHK[0] += 1
        q = normalize(dict(c=c, gens=gens, glo=lo, ghi=hi, tag=p['tag']))
        out += split_slope(q, smaxg, depth + 1)
    return out

def graph_pieces(f, t0, t1, h, tag, glo, ghi):
    """pieces covering {(t, f(t)): t in [t0,t1]}"""
    n = max(1, int(math.ceil((t1 - t0) / (2 * h)))); out = []
    for j in range(n):
        u0 = t0 + (t1 - t0) * j / n if j else t0
        u1 = t0 + (t1 - t0) * (j + 1) / n if j < n - 1 else t1
        tm = (u0 + u1) / 2
        dt = float(max(arb(u1) - tm, arb(tm) - u0).upper()) * (1 + 1e-15)
        Tm = arb(tm); Dt = arb(dt); T = Tm + arb(0, dt)
        y0 = f.v(Tm); y1 = f.d1(Tm); y2 = f.d2(T)
        c = [tm, fl(y0)]; gy = fl(y1 * Dt)
        ey = up(y0 - c[1]) + up(y1 * Dt - gy) + up(y2 * Dt * Dt / 2)
        out.append(dict(c=c, gens=[[0.0, 0.0], [dt, gy], [0.0, ey]], glo=glo, ghi=ghi, tag=tag))
    return out

def hull(p):
    x = arb(p['c'][0]); y = arb(p['c'][1])
    for v in p['gens']: x += arb(v[0]) * arb(0, 1); y += arb(v[1]) * arb(0, 1)
    return x + arb(0, p.get('ex', 0.0)), y + arb(0, p.get('ey', 0.0))

def mv_y_minus(p, F, sgn=1):
    """enclosure of sgn*y - F(x) over the piece (mean value)"""
    X, Y = hull(p); d = -F.d1(X)
    v = sgn * arb(p['c'][1]) - F.v(arb(p['c'][0]))
    for w in p['gens']: v += (d * w[0] + sgn * arb(w[1])) * arb(0, 1)
    v += (abs(d) * p.get('ex', 0.0) + p.get('ey', 0.0)) * arb(0, 1)
    return v

def load_G(d):
    """centre curve: either the attractor fit file (coefficients in t, re-centred at 0.25) or an inline polynomial
    d['gpoly'] = {p, shift} in (t - shift)"""
    if 'gpoly' in d: return Poly(d['gpoly']['p'], d['gpoly']['shift'])
    if 'gfit_p' in d: return Poly(list(d['gfit_p']), 0.0, 0.25)
    return Poly(list(np.load(d.get('gfit', '../gfit_0.019.npy'))), 0.0, 0.25)

def main():
    des, g0, rg, smax, smaxg, pref = sys.argv[1], float(sys.argv[2]), float(sys.argv[3]), float(sys.argv[4]), float(sys.argv[5]), sys.argv[6]
    glo, ghi = g0 - rg, g0 + rg
    assert (arb(ghi) - arb(glo)) / 2 == arb(rg) and (arb(glo) + arb(ghi)) / 2 == arb(g0)
    d = json.load(open(des)); K = d['K']
    G = load_G(d)
    Hs = [HSet(G, s) for s in d['sets']]
    log = open(pref + '.log', 'w')
    def say(*a):
        s = " ".join(str(x) for x in a); print(s, flush=True); log.write(s + "\n"); log.flush()
    say("slopes [%r, %r]  K=%d smax=%g smaxg=%g" % (glo, ghi, K, smax, smaxg))
    ok_all = True
    for i, H in enumerate(Hs):
        for r in validity(H):
            say("set", i, *r); ok_all &= r[1]
    for i0 in range(len(Hs)):
        for i1 in range(i0 + 1, len(Hs)):
            r = disjoint(Hs[i0], Hs[i1]); say("disjoint", i0, i1, *r); ok_all &= r[0]
    pieces = []
    for i, H in enumerate(Hs):
        for nm, (f, t0, t1) in H.curves().items():
            pieces += graph_pieces(f, t0, t1, smax * 0.9, (i, nm), glo, ghi)
    pieces = [normalize(p) for p in pieces]
    steps = {0: pieces}
    t0 = time.time()
    for step in range(1, K + 1):
        todo = []
        for p in pieces:
            for q in split_slope(p, smaxg): todo += split_main(q, smax)
        out = []; tries = 0
        while todo:
            lines = [job_line("p%d" % k, p) for k, p in enumerate(todo)]
            res = run_jobs(lines); retry = []
            for p, l in zip(todo, res):
                q, err = parse(l, p)
                if q is None:
                    L = math.hypot(*p['gens'][1]); Lg = math.hypot(*p['gens'][0])
                    if L > 1e-8 and tries < 6:
                        qs = split_slope(p, Lg / 2) if Lg > 0.3 * L else [p]
                        for q in qs: retry += split_main(q, L / 2)
                    else:
                        say("FAIL step", step, p['tag'], p['c'], err); ok_all = False
                else:
                    out.append(normalize(q))
            todo = retry; tries += 1
            if retry: say("  step %d: %d retries" % (step, len(retry)))
        pieces = out
        steps[step] = pieces
        ex = max((math.hypot(*p['gens'][2]) if len(p['gens']) > 2 else 0) for p in pieces) if pieces else 0
        say("step %d: %d pieces, max normal width %.2e, %.0fs" % (step, len(pieces), ex, time.time() - t0))
    pickle.dump(dict(steps=steps, glo=glo, ghi=ghi, des=d), open(pref + '.pkl', 'wb'))
    ok_all &= cover_checks(Hs, pieces, say)
    say("v2 protocol: hex transfer; max input scale max_k(|c_k|+sum|g_k|) = %r; split children certified %d, worst residual/pad %.3e" % (INSCALE[0], SPLITCHK[0], SPLITCHK[1]))
    say("RESULT", "ALL COVERINGS VERIFIED" if ok_all else "NOT VERIFIED", "(D-containment of intermediate boundaries checked separately)")

def cover_checks(Hs, pieces, say):
    ok_all = True
    # ---- covering checks ----
    tBLmin = min(H.tBL for H in Hs); tTRmax = max(H.tTR for H in Hs)
    side = {}
    worst = dict(A=1e9, U=1e9, L=1e9)
    for p in pieces:
        i, nm = p['tag']; X, Y = hull(p)
        if nm in ('Ea', 'Eb'):
            if X < tBLmin: s = 'l'; worst['A'] = min(worst['A'], float((tBLmin - X).lower()))
            elif X > tTRmax: s = 'r'; worst['A'] = min(worst['A'], float((X - tTRmax).lower()))
            else: s = '?'
            side.setdefault((i, nm), set()).add(s)
        for j, M in enumerate(Hs):
            if not (X.upper() < M.tBL or X.lower() > M.tBR):
                v = mv_y_minus(p, M.U, M.sgn)
                if not v < 0: say("U-check fails", p['tag'], 'target', j, X, Y, v); ok_all = False
                else: worst['U'] = min(worst['U'], float(-v.upper()))
            if not (X.upper() < M.tTL or X.lower() > M.tTR):
                v = mv_y_minus(p, M.L, M.sgn)
                if not v > 0: say("L-check fails", p['tag'], 'target', j, X, Y, v); ok_all = False
                else: worst['L'] = min(worst['L'], float(v.lower()))
    for i in range(len(Hs)):
        sa, sb = side.get((i, 'Ea'), {'?'}), side.get((i, 'Eb'), {'?'})
        good = len(sa) == 1 and len(sb) == 1 and '?' not in sa | sb and sa != sb
        say("exit edges of set", i, "Ea ->", sa, "Eb ->", sb, "OK" if good else "BAD"); ok_all &= good
    say("margins", worst)
    return ok_all

if __name__ == '__main__':
    main()
