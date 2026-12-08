# -*- coding: utf-8 -*-
"""Post-hoc rigorous check of the tube domains (review item 6 / 13).
In sweept.py (slope tubes) and sweepq.py (amplitude tubes) the Krawczyk test is carried out for parameter values
p = pm + delta, |delta| <= w/2 (pm = binary64 centre, w binary64), inside the axis-aligned box
    U_j = c_j + arb(0, fl(|v_j| w/2 + e0)),
and the tube cross-sections c + v delta + [-E_j, E_j] must lie in U.  The generator compared E <= e0 in floating
point only.  This script verifies from the stored data, with exact (Arb) arithmetic:
  (i)  the declared decimal interval [lo, hi] lies in pm + [-w/2, w/2]  (pm, w read as binary64);
  (ii) for every coordinate j and d = max(|lo - pm|, |hi - pm|):   |v_j| d + E_j  <=  fl(|v_j| w/2 + e_low),
       where e_low = max(Emax, fl(fl(k vmax w) + 1e-18)) <= e0 (k = 0.01 for sweept, 0.1 for sweepq; the generator
       accepts only if Emax <= e0, an exact comparison of doubles; floating-point operations are monotone), so the
       right side is <= the radius actually used for U_j.
For the slope tubes only Emax is stored; it is used in place of E_j (conservative).
Usage: python3 tubecheck.py slope T1a.json ... | python3 tubecheck.py amp q1.json q2.json"""
import sys, json
from flint import arb, ctx

ctx.prec = 128


def check(kind, r):
    if kind == 'slope':
        pm, lo, hi, k = float(r['gm']), arb(r['glo']), arb(r['ghi']), 0.01
        E = [r['E']] * len(r['v'])
    else:
        pm, lo, hi, k = float(r['am']), arb(r['a_lo']), arb(r['a_hi']), 0.1
        E = r['E']
    w = float(r['w'])
    v = [float(x) for x in r['v']]
    P = arb(pm)
    half = arb(w) / 2
    d = abs(lo - P)
    d2 = abs(hi - P)
    d = d.union(d2).upper()          # upper bound of max(|lo - pm|, |hi - pm|)
    cover = bool(d <= half)
    vmax = max(abs(x) for x in v)
    # success in the generator requires max(E) <= e0 (exact comparison of two doubles), and
    # e0 = max(k vmax w, ...) + 1e-18 >= fl(k vmax w) + 1e-18 (monotone rounding); hence e0 >= el:
    el = max(max(E), k * vmax * w + 1e-18)
    worst = 0.0
    ok = cover
    for j in range(len(v)):
        rhs = arb(abs(v[j]) * w / 2 + el)
        lhs = arb(abs(v[j])) * d + arb(E[j])
        if not (lhs <= rhs):
            ok = False
        worst = max(worst, float((lhs / rhs).upper()))
    return ok, cover, worst


if __name__ == '__main__':
    kind = sys.argv[1]
    n = bad = 0
    worst = 0.0
    for f in sys.argv[2:]:
        for r in json.load(open(f))['intervals']:
            ok, cover, wr = check(kind, r)
            n += 1
            worst = max(worst, wr)
            if not ok:
                bad += 1
                print('FAILED', f, r.get('glo', r.get('a_hi')), 'cover', cover, 'ratio', wr)
    print('%s tubes: %d checked, %d failed, largest (|v|d + E)/radius(U) = %.6f' % (kind, n, bad, worst))
    print('RESULT:', 'ALL TUBE DOMAINS OK' if bad == 0 else 'FAILED')
