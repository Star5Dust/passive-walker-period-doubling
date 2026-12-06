# -*- coding: utf-8 -*-
"""Heelstrike-convention check for the period-two branch of Theorem D (both steps), in the strong form of
strike_check.py: on [0, T_lo - 0.25] every time piece has h != 0, or (theta > 0 and h' < 0), or (first piece and
h' > 0); on the final window theta < 0 and h' > 0.  Then every zero of h before the strike is a downward
mid-stance crossing with theta > 0, so conventions (a) and (b) select the same strike time.
Boxes: hulls of the W boxes (outward rounded) of groups of consecutive amplitude intervals.
Usage: python3 strike_d.py records.jsonl [group] [start] [stop]"""
import json, sys
from flint import arb
import strike_check as SC


def widen(lo, hi):
    e = 1e-15 * max(abs(lo), abs(hi)) + 1e-300
    return arb(lo - e).union(arb(hi + e))


def check_boxes(Wlo, Whi):
    """Wlo/Whi: 7-vectors (floats) of a hull; checks both steps."""
    g = widen(Wlo[6], Whi[6])
    for k in range(2):
        X = [widen(Wlo[3 * k + i], Whi[3 * k + i]) for i in range(3)]
        y0 = SC.pw_rig.init_state(X[0], X[1], False)
        _, steps = SC.pw_rig.integrate(y0, g, X[2], False, keep=True, hstep=arb(1) / 8)
        ok, tb = steps_ok(steps, X[2])
        if not ok:
            return False, (k, tb)
    return True, None


def steps_ok(steps, T, pieces=16, tail=arb("0.25")):
    Tlo = arb(T.lower()); cut = Tlo - tail
    for st in steps:
        hh = st.h if st.h.rad() == 0 else arb(st.h.upper())
        for p in range(pieces):
            s = (hh * p / pieces).union(hh * (p + 1) / pieces)
            tp = st.t0 + s
            th = st.value(0, s); thd = st.value(1, s); ph = st.value(2, s); phd = st.value(3, s)
            h = ph - 2 * th; hp = phd - 2 * thd
            if (arb(tp.upper()) < cut) is True:
                at0 = (st.t0 == 0) is True and p == 0
                good = ((h < 0) is True or (h > 0) is True or
                        ((th > 0) is True and (hp < 0) is True) or (at0 and (hp > 0) is True))
            else:
                good = (th < 0) is True and (hp > 0) is True
            if not good:
                return False, float(tp.mid())
    return True, None


def group_hull(recs):
    lo = [min(r['W'][i][0] for r in recs) for i in range(7)]
    hi = [max(r['W'][i][1] for r in recs) for i in range(7)]
    return lo, hi


def run(recs, gs):
    i, nbad, ngroups = 0, 0, 0
    while i < len(recs):
        grp = recs[i:i + gs]
        ok, tb = check_boxes(*group_hull(grp)); ngroups += 1
        if not ok:
            sub = max(1, len(grp) // 8)
            for j in range(0, len(grp), sub):
                part = grp[j:j + sub]
                ok2, tb2 = check_boxes(*group_hull(part))
                if not ok2:
                    for r in part:
                        ok3, tb3 = check_boxes(*group_hull([r]))
                        if not ok3:
                            nbad += 1
                            print("FAIL", r['a'], r['b'], tb3, flush=True)
        i += gs
    return nbad, ngroups


if __name__ == "__main__":
    recs = [json.loads(l) for l in open(sys.argv[1])]
    recs = [r for r in recs if 'a' in r]
    gs = int(sys.argv[2]) if len(sys.argv) > 2 else 20
    nbad, ng = run(recs, gs)
    print(sys.argv[1], "checked", len(recs), "intervals in", ng, "groups; failures", nbad, flush=True)
    if nbad:
        raise SystemExit(1)
