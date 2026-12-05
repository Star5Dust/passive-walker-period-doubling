# -*- coding: utf-8 -*-
"""Post-check of the heelstrike convention, independent of the Krawczyk runs.
For groups of consecutive verified gamma-intervals, take the hull H of their Krawczyk boxes K and of
their gamma-ranges, and integrate all trajectories starting in H (state only, ball arithmetic).
Verified property on (0, T) for every trajectory in the group (h = phi - 2 theta):
  every zero of h in (0, T) occurs where theta > 0 and h' < 0  (a downward, mid-stance crossing),
and on the final window [T_lo - tail, T_hi]:  theta < 0 and h' > 0.
Hence the strike time T is the same under both conventions used in the literature:
  (a) first t > 0 with h = 0 and theta < 0 (Garcia et al. 1998, 'stance leg past vertical'),
  (b) first t > 0 with h = 0 and h' > 0 (Li, Tang, Yang 2013, oriented section),
and the foot-scuffing crossing is never counted as a heelstrike.
Usage: python3 strike_check.py file.jsonl [group_size]"""
import sys, json
from fractions import Fraction
from flint import arb, ctx
import pw_rig

ctx.prec = 64
pw_rig.N = 12
pw_rig.HSTEP = arb(1) / 8


def check_group(recs, pieces=16, tail=arb("0.25")):
    lo = [min(r["K"][i][0] for r in recs) for i in range(3)]
    hi = [max(r["K"][i][1] for r in recs) for i in range(3)]
    X = [arb(lo[i]).union(arb(hi[i])) for i in range(3)]
    ga = Fraction(recs[0]["a"]); gb = Fraction(recs[-1]["b"])
    G = (arb(ga.numerator) / ga.denominator).union(arb(gb.numerator) / gb.denominator)
    y0 = pw_rig.init_state(X[0], X[1], False)
    _, steps = pw_rig.integrate(y0, G, X[2], False, keep=True, hstep=arb(1) / 8)
    Tlo = arb(X[2].lower()); cut = Tlo - tail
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


if __name__ == "__main__":
    f = sys.argv[1]
    gs = int(sys.argv[2]) if len(sys.argv) > 2 else 40
    recs = [json.loads(l) for l in open(f)]
    recs = [r for r in recs if "a" in r]
    i, nbad = 0, 0
    while i < len(recs):
        grp = recs[i:i + gs]
        ok, tb = check_group(grp)
        if not ok:
            # split the group
            if len(grp) > 1:
                gs2 = max(1, len(grp) // 4)
                for j in range(0, len(grp), gs2):
                    ok2, tb2 = check_group(grp[j:j + gs2])
                    if not ok2:
                        nbad += 1
                        print("FAIL", grp[j]["a"], grp[min(j + gs2, len(grp)) - 1]["b"], tb2, flush=True)
            else:
                nbad += 1
                print("FAIL", grp[0]["a"], grp[0]["b"], tb, flush=True)
        i += gs
    print("checked", len(recs), "intervals; failures", nbad)
