# -*- coding: utf-8 -*-
"""Adaptive sweep over gamma: for consecutive closed intervals [a,b] covering [g_start, g_end],
prove (i) unique zero of G in a box (Krawczyk, interval parameter), (ii) Jury conditions
(both Floquet multipliers in the open unit disc) or report their signs, (iii) no early heelstrike.
Usage: python3 sweep.py g_start g_end out.jsonl [mode]   mode = stable | any
Endpoints are decimal strings, so consecutive intervals share exact endpoints."""
import sys, json, time
from fractions import Fraction
from flint import arb
import numpy as np
import pw2
from t4help import numfp


def frac_str(q):
    # exact decimal-ish rational -> string for arb (arb parses "p/q"? use mid of division)
    return q


def arbq(q):
    return arb(q.numerator) / arb(q.denominator)


def run(g_start, g_end, out, mode="stable", x0=None, dg0=1e-7):
    a = Fraction(g_start)
    end = Fraction(g_end)
    if x0 is None:
        x0 = numfp(float(a), [0.963 * float(a) ** (1 / 3), -0.96 * float(a) ** (1 / 3)])
    x, dx, _ = pw2.newton_point(x0, float(a))
    xg = float(a)
    dg = Fraction(dg0).limit_denominator(10 ** 15)
    f = open(out, "a")
    nfail = 0
    while a < end:
        b = min(a + dg, end)
        gm = float((a + b) / 2)
        xp = list(np.array(x) + dx * (gm - xg))
        t0 = time.time()
        good = ok = stable = strike_ok = False
        try:
            w = float(b - a)
            r = [0.75 * abs(v) * w + 1e-12 for v in dx]
            R = pw2.verify_fast(xp, r, arbq(a), arbq(b))
            ok = R["ok"]
            if ok:
                stable = R["stable"]
                strike_ok, tbad, thd = pw2.check_no_early_strike(R["B"]["steps"], R["X"][2])
            good = ok and strike_ok and (stable or mode == "any")
        except Exception as e:
            print("exception", e, flush=True)
        if good:
            rec = dict(a=str(a), b=str(b), w=float(b - a),
                       K=[[float(k.lower()), float(k.upper())] for k in R["K"]],
                       q={k: [float(v.lower()), float(v.upper())] for k, v in R["q"].items()},
                       thetadot_max=float(thd.upper()),
                       stable=stable, strike_ok=strike_ok, sec=round(time.time() - t0, 2))
            f.write(json.dumps(rec) + "\n"); f.flush()
            a = b
            x, dx, xg = R["xnew"], R["dx"], gm
            dg = dg * Fraction(6, 5)
            nfail = 0
        else:
            dg = dg * Fraction(3, 5)
            nfail += 1
            if dg < Fraction(1, 10 ** 13) or nfail > 30:
                f.write(json.dumps(dict(stop_at=str(a), reason="step too small",
                                        ok=ok, stable=stable, strike_ok=strike_ok)) + "\n")
                f.close()
                return str(a)
    f.write(json.dumps(dict(done=str(end))) + "\n")
    f.close()
    return str(end)


if __name__ == "__main__":
    mode = sys.argv[4] if len(sys.argv) > 4 else "stable"
    run(sys.argv[1], sys.argv[2], sys.argv[3], mode)
