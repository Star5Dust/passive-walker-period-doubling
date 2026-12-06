# -*- coding: utf-8 -*-
"""Final consistency check of the amplitude sweep (Part 2 of the period-4 theorem): contiguity of all
intervals, gluing of consecutive intervals (also across chunk boundaries), positivity of the Jury quantities."""
import json, sys, glob
from fractions import Fraction
import numpy as np
from flint import arb
import branch4 as B2

M = 13
files = sorted(glob.glob(sys.argv[1] + "/c*.jsonl"))
recs = []
for f in files:
    L = [json.loads(l) for l in open(f)]
    assert 'done' in L[-1], (f, "not finished")
    body = L[:-1]
    assert Fraction(body[-1]['b']) == Fraction(L[-1]['done'])
    for r in body:
        r['file'] = f
    recs += body
print("chunks:", len(files), " intervals:", len(recs))
a_first, a_last = Fraction(recs[0]['a']), Fraction(recs[-1]['b'])
print("amplitude range: [%s, %s] = [%.10g, %.14g]" % (recs[0]['a'], recs[-1]['b'], float(a_first), float(a_last)))
nbridge = 0
qmin = dict(q_plus=1e9, q_minus=1e9, q_det=1e9)
gmin, gmax = 1e9, -1e9
ndg = 0
for k, r in enumerate(recs):
    for nm in qmin:
        assert r['q'][nm][0] > 0
        qmin[nm] = min(qmin[nm], r['q'][nm][0])
    gmin = min(gmin, r['gamma'][0]); gmax = max(gmax, r['gamma'][1])
    if r['dgamma_da'] is not None and r['dgamma_da'][0] > 0:
        ndg += 1
    if k == 0:
        continue
    p = recs[k - 1]
    assert Fraction(p['b']) == Fraction(r['a']), ("gap", p['b'], r['a'])
    prev_end = [B2.unexact(t) for t in p['end_hi']]
    base = [B2.unexact(t) for t in r['base_lo']]
    U = r['U']          # raw JSON radii: inside() shrinks them by 1e-12 (second review, item 9)
    if B2.inside(prev_end, base, U):
        continue
    # bridge: tight zero at the junction, inside both uniqueness regions
    assert p['file'] != r['file'], "gluing failed inside a chunk"
    aj = Fraction(r['a'])
    w0 = [float(x.mid()) for x in prev_end]
    wt, vt, res = B2.newton(w0, float(aj), 4)
    Rt = B2.verify(wt, vt, B2.arbq(aj), B2.arbq(aj))
    assert Rt['ok']
    pbase = [B2.unexact(t) for t in p['base_hi']]
    pU = p['U']
    in1 = B2.inside(Rt['end_lo'], pbase, pU); in2 = B2.inside(Rt['end_lo'], base, U)
    print("junction at a = %.10g (%s | %s): bridged by a tight zero: in previous tube %s, in next tube %s" % (float(aj), p['file'], r['file'], in1, in2))
    assert in1 and in2
    nbridge += 1
print("all consecutive intervals are glued (", nbridge, "chunk junctions needed a tight bridging zero )")
print("smallest lower ends over all intervals (each checked > 0 in arb before writing): q_plus %.9e, q_minus %.9e, q_det %.9e" % (qmin['q_plus'], qmin['q_minus'], qmin['q_det']))
print("hull of all gamma boxes (display values, not a coverage claim; coverage follows from continuity + IVT): [%.12f, %.12f]" % (gmin, gmax))
print("intervals whose archived record shows d gamma / d a > 0 (supplementary, recorded before the rigorous seed check of review item 8; not used by the theorem):", ndg, "of", len(recs))
wmin = min(r['w'] for r in recs); wmax = max(r['w'] for r in recs)
print("interval widths between %.2e and %.2e; total cpu seconds %.0f" % (wmin, wmax, sum(r['sec'] for r in recs)))
print("PART 2 VERIFIED")
