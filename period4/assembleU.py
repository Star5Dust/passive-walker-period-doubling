# -*- coding: utf-8 -*-
"""Check of the unstable-parent sweeps: contiguity of the slope intervals (exact rationals) over the given files,
first and last end points, and the archived Jury enclosures: q_minus < 0, q_plus > 0, q_det > 0 on every
interval (each was decided in arb before the record was written).  Usage: python3 assembleU.py f1.jsonl f2.jsonl ..."""
import json, sys
from fractions import Fraction
recs = []
for f in sys.argv[1:]:
    recs += [json.loads(l) for l in open(f) if '"a"' in l]
for k in range(1, len(recs)):
    assert Fraction(recs[k - 1]['b']) == Fraction(recs[k]['a']), ("gap", recs[k - 1]['b'], recs[k]['a'])
qm = max(r['q']['q_minus'][1] for r in recs)
qp = min(r['q']['q_plus'][0] for r in recs)
qd = min(r['q']['q_det'][0] for r in recs)
ws = [float(Fraction(r['b']) - Fraction(r['a'])) for r in recs]
print("intervals", len(recs), " slope range [%s, %s] = [%.12f, %.12f]" % (recs[0]['a'], recs[-1]['b'], float(Fraction(recs[0]['a'])), float(Fraction(recs[-1]['b']))))
print("max upper bound of q_minus %.6e   min lower bound of q_plus %.6f   min lower bound of q_det %.6f" % (qm, qp, qd))
print("interval widths between %.3e and %.3e; total seconds of successful intervals %.0f" % (min(ws), max(ws), sum(r['sec'] for r in recs)))
th = [min(r['K'][0][0] for r in recs), max(r['K'][0][1] for r in recs)]
print("theta0 range of the boxes [%.6f, %.6f]" % tuple(th))
assert qm < 0 and qp > 0 and qd > 0
print("UNSTABLE SWEEP VERIFIED")
