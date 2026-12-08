# -*- coding: utf-8 -*-
"""Final consistency check for the period-2 branch between the first period-doubling point and Theorem D.
Reads the Z-tube sweep(s) (sweepq.py output, amplitude a from a_top down to a_end) and the local box at the
bifurcation point (desing.py output, 0 <= a <= a1) and verifies, from the stored data only:
  1. the amplitude intervals are contiguous and each tube domain am +- w/2 covers its interval;
  2. consecutive tubes are linked: at the common endpoint a*, the Krawczyk image of one tube lies strictly
     inside the uniqueness box of the other (so the two certified zeros coincide and the branch is one curve);
  3. the lowest tube is linked in the same way to the local box (a* = a_end <= a1);
  4. at the top interval all four Jury conditions hold, and gamma there exceeds the lower end of Theorem D;
  5. d gamma / d a > 0 was certified on every interval (stored enclosure), local box flags are all true.
A record exists in the sweep file only if, on that interval, the Krawczyk test, d gamma/d a > 0, the three
Jury conditions other than p(1) > 0 and the strike conditions were all certified (see sweepq.py main loop).
Stored centres are decimal strings (45 digits); SLACK absorbs the conversion error.  The predictor origin am is
read as the binary64 number the generator used; the interval endpoints a_hi, a_lo are the exact decimals.
Usage: python3 gapcheck.py local.json gamma_D_lower sweep1.json [sweep2.json ...]"""
import sys, json
from fractions import Fraction
from flint import arb, ctx

ctx.prec = 192
SLACK = arb('1e-27')   # absorbs the 45-digit storage of Za and the 25-digit storage of the Kx centres
NZ = 64


def tube_at(rec, astar):
    """Predictor point of a tube at a = astar (balls)."""
    # the generator used the binary64 value of am as the predictor origin (not the decimal string)
    da = arb(astar) - arb(float(rec['am']))
    return [arb(rec['Za'][i]) + arb(rec['v'][i]) * da for i in range(NZ)]


def kx(rec, i):
    return arb(rec['Kx'][i][0]) + arb(0, rec['Kx'][i][1])


def inside(pa, reca, pb, Eb):
    """True if (pa + Kx_a) is strictly inside (pb + [-Eb, Eb]) in every coordinate (rigorous upper bounds)."""
    worst = 0.0
    for i in range(NZ):
        dev = (pa[i] + kx(reca, i) - pb[i])
        up = abs(dev) + SLACK
        if not (up < arb(Eb[i])):
            return False, None
        worst = max(worst, float(up.upper()) / Eb[i])
    return True, worst


def main():
    loc = json.load(open(sys.argv[1]))
    gD = arb(sys.argv[2])
    recs = []
    for f in sys.argv[3:]:
        d = json.load(open(f))
        recs += d['intervals']
    ok = True
    n = len(recs)
    print('intervals:', n, ' a from', recs[0]['a_hi'], 'down to', recs[-1]['a_lo'])
    # 1. contiguity and coverage
    # exact decimal equality of the common endpoints (not equality after rounding to double)
    cont = all(Fraction(recs[i]['a_lo']) == Fraction(recs[i + 1]['a_hi']) for i in range(n - 1))
    cover = True
    for r in recs:
        am, w = arb(float(r['am'])), arb(float(r['w']))
        if not ((am - w / 2) < arb(r['a_lo']) and (am + w / 2) > arb(r['a_hi'])):
            cover = False
        if not float(r['a_lo']) > 0:
            cover = False
    print('1. contiguous:', cont, ' tube domains cover their intervals:', cover)
    ok &= cont and cover
    # 2. links between consecutive tubes
    worst = 0.0
    links = True
    for i in range(n - 1):
        astar = recs[i]['a_lo']
        pp, pn = tube_at(recs[i], astar), tube_at(recs[i + 1], astar)
        c1, w1 = inside(pn, recs[i + 1], pp, recs[i]['E'])
        c2, w2 = inside(pp, recs[i], pn, recs[i + 1]['E'])
        if not (c1 or c2):
            links = False
            print('   link FAILED at a =', astar)
        else:
            worst = max(worst, min(x for x in (w1, w2) if x is not None))
    print('2. all %d consecutive tubes linked: %s  (largest image/box ratio %.3f)' % (n - 1, links, worst))
    ok &= links
    # 3. link to the local box
    a_end = recs[-1]['a_lo']
    a1 = loc['a1']
    Zl = [arb(s) for s in loc['Z']]
    pl = tube_at(recs[-1], a_end)
    c1, w1 = inside(pl, recs[-1], Zl, loc['rZ'])
    locrec = dict(Kx=loc['Kx'])
    c2, w2 = None, None   # the reverse direction would use the 20-digit local Kx centres; not needed
    lk = c1 and float(a_end) < a1
    print('3. lowest tube linked to the local box at a = %s (local box valid for a <= %r): %s  (ratios %s, %s)' % (
        a_end, a1, lk, w1, w2))
    ok &= lk
    # 4. top interval
    top = recs[0]
    j = top['jury']
    t4 = top['p1'] and all(x > 0 for x in j) and arb(top['gam_lo']) > gD
    print('4. top interval a in [%s, %s]: all four Jury conditions: %s (lower bounds %s); gamma >= %s > %s: %s' % (
        top['a_lo'], top['a_hi'], top['p1'], ['%.3g' % x for x in j], top['gam_lo'], sys.argv[2],
        arb(top['gam_lo']) > gD))
    ok &= bool(t4)
    # 5. monotonicity data and local flags
    gmin = min(float(r['gp'].split('+/-')[0]) - float(r['gp'].split('+/-')[1]) for r in recs)
    jmin = [min(r['jury'][q] for r in recs) for q in (1, 2, 3)]
    print('5. smallest stored lower bound of d gamma/d a over the tubes: %.4g ; smallest lower bounds of the other'
          ' three Jury quantities: %s' % (gmin, ['%.3g' % x for x in jmin]))
    t5 = gmin > 0 and all(x > 0 for x in jmin)
    flags = {q: loc[q] for q in ('ok', 'gamma_b_pos', 'others', 'strike', 'point_ok', 'same_as_pdcert')}
    print('   local box flags:', flags, ' gamma_b =', loc['gamma_b'], ' gamma(0) in', loc['gamma0'])
    ok &= t5 and all(flags.values())
    print('RESULT:', 'ALL CHECKS PASSED' if ok else 'FAILED')
    if ok:
        print('=> for every a in (0, %s] there is a period-2 gait on one continuous branch through the period-doubling'
              ' point, gamma(a) is strictly increasing from gamma1* to at least %s, and every gait on it is'
              ' asymptotically stable and satisfies the strike conditions.' % (recs[0]['a_hi'], top['gam_lo']))


if __name__ == '__main__':
    main()
