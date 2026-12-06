# -*- coding: utf-8 -*-
"""Heelstrike-convention check (strong form, Lemma 2 of the paper) for the period-one sweep of Theorem A.
Boxes: hulls of the Krawczyk boxes K of groups of consecutive slope intervals; the float end points stored
in the JSONL records are widened outward (strike_d.widen), the slope range uses the exact rational end points.
A failing group is split into groups of 1/8 its size and then into single intervals.
Usage: python3 strike_a.py records.jsonl [group]"""
import json, sys
from fractions import Fraction
from flint import arb
import strike_d as S


def arbq(q):
    return arb(q.numerator) / arb(q.denominator)


def check(recs):
    lo = [min(r['K'][i][0] for r in recs) for i in range(3)]
    hi = [max(r['K'][i][1] for r in recs) for i in range(3)]
    X = [S.widen(lo[i], hi[i]) for i in range(3)]
    g = arbq(Fraction(recs[0]['a'])).union(arbq(Fraction(recs[-1]['b'])))
    y0 = S.SC.pw_rig.init_state(X[0], X[1], False)
    _, steps = S.SC.pw_rig.integrate(y0, g, X[2], False, keep=True, hstep=arb(1) / 8)
    return S.steps_ok(steps, X[2])


if __name__ == "__main__":
    recs = [json.loads(l) for l in open(sys.argv[1])]
    recs = [r for r in recs if 'K' in r]
    gs = int(sys.argv[2]) if len(sys.argv) > 2 else 40
    nbad = ngroups = nsplit = 0
    for i in range(0, len(recs), gs):
        grp = recs[i:i + gs]
        ok, tb = check(grp); ngroups += 1
        if ok:
            continue
        nsplit += 1
        sub = max(1, len(grp) // 8)
        for j in range(0, len(grp), sub):
            part = grp[j:j + sub]
            ok2, _ = check(part)
            if ok2:
                continue
            for r in part:
                ok3, tb3 = check([r])
                if not ok3:
                    nbad += 1
                    print("FAIL", r['a'], r['b'], tb3, flush=True)
    print(sys.argv[1], "checked", len(recs), "intervals in", ngroups, "groups of", gs, "(", nsplit, "groups split ); failures", nbad, flush=True)
    if nbad:
        raise SystemExit(1)
