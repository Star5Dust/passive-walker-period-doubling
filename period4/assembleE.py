# -*- coding: utf-8 -*-
"""Final check of the Theorem E sweep: contiguity of the slope intervals over all chunks, and for every interval
(written only after Krawczyk + q_plus < 0 + convention (b) passed in arb) whether a convention-(a) early zero
was proved.  Usage: python3 assembleE.py dir"""
import json, sys, glob
from fractions import Fraction
recs = []
files = sorted(glob.glob(sys.argv[1] + "/e*.jsonl"))
for f in files:
    L = [json.loads(l) for l in open(f)]
    assert 'done' in L[-1], (f, "not finished")
    body = L[:-1]
    assert Fraction(body[-1]['b']) == Fraction(L[-1]['done'])
    recs += body
for k in range(1, len(recs)):
    assert Fraction(recs[k - 1]['b']) == Fraction(recs[k]['a']), ("gap", recs[k - 1]['b'], recs[k]['a'])
noviol = [r for r in recs if r['a_violation'] is None]
qp = max(r['q_plus'][1] for r in recs)
print("chunks", len(files), " intervals", len(recs), " slope range [%s, %s]" % (recs[0]['a'], recs[-1]['b']))
print("max upper bound of q_plus = 1 - tr + det over all intervals: %.4f (< 0: one real multiplier > 1)" % qp)
print("intervals without a proved convention-(a) early zero:", len(noviol))
for r in noviol[:20]:
    print("   ", float(Fraction(r['a'])), float(Fraction(r['b'])))
ws = [float(Fraction(r['b']) - Fraction(r['a'])) for r in recs]
print("interval widths between %.2e and %.2e; total seconds of successful intervals %.0f" % (min(ws), max(ws), sum(r['sec'] for r in recs)))
assert qp < 0
print("THEOREM E SWEEP VERIFIED" + ("" if not noviol else " (convention (a) part only on the intervals listed above excluded)"))
