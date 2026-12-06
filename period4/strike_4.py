# -*- coding: utf-8 -*-
"""Strong heelstrike check (conventions (a) and (b) select the same strike) for the period-4 amplitude sweep:
hulls of the W boxes (outward rounded) of groups of consecutive intervals, all four strides (as strike_d.py).
Usage: python3 strike_4.py records.jsonl [group]"""
import json, sys
from flint import arb
import strike_d as SD

M = 13


def check_boxes(Wlo, Whi):
    g = SD.widen(Wlo[12], Whi[12])
    for k in range(4):
        X = [SD.widen(Wlo[3 * k + i], Whi[3 * k + i]) for i in range(3)]
        y0 = SD.SC.pw_rig.init_state(X[0], X[1], False)
        _, steps = SD.SC.pw_rig.integrate(y0, g, X[2], False, keep=True, hstep=arb(1) / 8)
        ok, tb = SD.steps_ok(steps, X[2])
        if not ok:
            return False, (k, tb)
    return True, None


def group_hull(recs):
    return [min(r['W'][i][0] for r in recs) for i in range(M)], [max(r['W'][i][1] for r in recs) for i in range(M)]


if __name__ == "__main__":
    recs = [json.loads(l) for l in open(sys.argv[1])]
    recs = [r for r in recs if 'a' in r]
    gs = int(sys.argv[2]) if len(sys.argv) > 2 else 20
    i, nbad, ng = 0, 0, 0
    while i < len(recs):
        grp = recs[i:i + gs]
        ok, tb = check_boxes(*group_hull(grp)); ng += 1
        if not ok:
            for r in grp:
                ok3, tb3 = check_boxes(*group_hull([r]))
                if not ok3:
                    nbad += 1
                    print("FAIL", r['a'], r['b'], tb3, flush=True)
        i += gs
    print(sys.argv[1], "checked", len(recs), "intervals in", ng, "groups; failures", nbad, flush=True)
    if nbad:
        raise SystemExit(1)
