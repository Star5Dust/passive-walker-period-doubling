# -*- coding: utf-8 -*-
"""Unstable parent orbits of the period-doubling tree.
For consecutive closed slope intervals [a, b]: parametric Krawczyk test for the period-n shooting equations
(n = 1: pw2.verify_fast in (theta0, thetadot0, T); n = 2: orbit.verify_interval in 6 unknowns), and the Jury
enclosures along the branch: q_minus < 0 (a real multiplier < -1, flip instability), q_plus > 0, q_det > 0
(the other multiplier lies in (-1, 1)).  Records are written only if all four hold in arb.
Bracket mode: on one interval also a rigorous enclosure of d q_minus / d gamma along the branch
(derivative seed as in pd.py / branch2.deriv_seed).
Usage: python3 unst.py sweep n g_lo g_hi out.jsonl start.npy
       python3 unst.py bracket n g_lo g_hi start.npy"""
import sys, json, time
from fractions import Fraction
import numpy as np
from flint import arb
import pw2, orbit, branch2

ONE, ZERO = arb(1), arb(0)


def arbq(q):
    return arb(q.numerator) / arb(q.denominator)


def verify(n, x, rad, ga, gb):
    if n == 1:
        R = pw2.verify_fast(x, rad, ga, gb)
        if R['ok']:
            R['box'] = R['K']
        return R
    R = orbit.verify_interval(x, rad, ga, gb)
    if R['ok']:
        R['box'] = [R['K'][i].intersection(R['Z'][i]) for i in range(len(x))]
    return R


def dq_dgamma(n, R, name="q_minus"):
    B = R['B']
    if n == 1:
        cols = (0, 1, 3); gi = 2
        DF = [[B['G'][i].d[c] for c in cols] for i in range(3)]
        Fg = [B['G'][i].d[gi] for i in range(3)]
    else:
        m = 3 * n; cols = tuple(range(m)); gi = m
        DF = [[B['F'][i].d[c] for c in cols] for i in range(m)]
        Fg = [B['F'][i].d[gi] for i in range(m)]
    m = len(cols)
    Cf = np.linalg.inv(np.array([[float(x.mid()) for x in r] for r in DF]))
    C = [[arb(float(Cf[i][j])) for j in range(m)] for i in range(m)]
    M = [[(ONE if i == j else ZERO) - sum((C[i][k] * DF[k][j] for k in range(m)), ZERO) for j in range(m)] for i in range(m)]
    b = [-sum((C[i][j] * Fg[j] for j in range(m)), ZERO) for i in range(m)]
    beta, rho = branch2.deriv_seed(M, b, m)
    if beta is None:
        return None
    Vb = arb(0, beta)
    v = [b[i] + sum((M[i][j] * Vb for j in range(m)), ZERO) for i in range(m)]
    q = B['q'][name]
    return q.d[gi] + sum((q.d[cols[i]] * v[i] for i in range(m)), ZERO)


def newton(n, x, g, it=3):
    if n == 1:
        return pw2.newton_point(x, g, it)[:2]
    z, dz, res, A = orbit.newton(x, g, it)
    return z, dz


def good(R):
    q = R['q']
    return R['ok'] and (q['q_minus'] < 0) is True and (q['q_plus'] > 0) is True and (q['q_det'] > 0) is True


def run(n, glo, ghi, out, x0, dfrac=1e-3):
    g, end = Fraction(glo), Fraction(ghi)
    x, dx = newton(n, x0, float(g), 6)
    dg = Fraction(int(dfrac * float(g) * 10 ** 18), 10 ** 18)
    f = open(out, "a"); nfail = 0
    while g < end:
        b = min(g + dg, end)
        gm = float((g + b) / 2)
        xp = list(np.array(x) + np.array(dx) * (gm - float(g)))
        xp, dxp = newton(n, xp, gm, 2)
        t0 = time.time()
        h = float(b - g) / 2
        rad = [1.3 * abs(dxp[i]) * h + 1e-13 for i in range(len(xp))]
        R = None; ok = False
        for attempt in range(3):
            R = verify(n, xp, rad, arbq(g), arbq(b))
            if R['ok'] or attempt == 2:
                break
            rad = [2 * r for r in rad]
        ok = R['ok'] and good(R)
        if ok:
            box = [[float(k.lower()), float(k.upper())] for k in R['box']]
            rec = dict(a=str(g), b=str(b), K=box, q={k: [float(v.lower()), float(v.upper())] for k, v in R['q'].items()},
                       sec=round(time.time() - t0, 2))
            if n == 2:
                rec['W'] = box + [[float(arbq(g).lower()), float(arbq(b).upper())]]
            f.write(json.dumps(rec) + "\n"); f.flush()
            g = b; x, dx = xp, dxp
            dg = Fraction(int(dg * Fraction(5, 4) * 10 ** 18), 10 ** 18); nfail = 0
        else:
            print("fail at %.10f width %.2e ok=%s" % (float(g), float(b - g), R['ok']), flush=True)
            dg = Fraction(int(dg * Fraction(1, 2) * 10 ** 18) + 1, 10 ** 18); nfail += 1
            if nfail > 40:
                f.write(json.dumps(dict(stop_at=str(g))) + "\n"); f.close(); return
    f.write(json.dumps(dict(done=str(end))) + "\n"); f.close()


if __name__ == "__main__":
    mode, n = sys.argv[1], int(sys.argv[2])
    if mode == "sweep":
        run(n, sys.argv[3], sys.argv[4], sys.argv[5], list(np.load(sys.argv[6])))
    else:
        ga, gb = Fraction(sys.argv[3]), Fraction(sys.argv[4])
        x0 = list(np.load(sys.argv[5]))
        gm = float((ga + gb) / 2)
        x, dx = newton(n, x0, gm, 6)
        rad = [1.3 * abs(dx[i]) * float(gb - ga) / 2 + 1e-13 for i in range(len(x))]
        R = verify(n, x, rad, arbq(ga), arbq(gb))
        print("bracket", sys.argv[3], sys.argv[4], "Krawczyk", R['ok'])
        if R['ok']:
            print(" q_minus over bracket", R['q']['q_minus'].str(6), " q_plus", R['q']['q_plus'].str(6), " q_det", R['q']['q_det'].str(6))
            print(" d q_minus / d gamma along the branch", dq_dgamma(n, R).str(8))
            print(" box", [k.str(12) for k in R['box']])
            print(" Z (uniqueness box)", [k.str(12) for k in R.get('Z', R.get('X'))])
