# -*- coding: utf-8 -*-
"""Adaptive gamma-sweep for the period-2 gait (two strides, multiple shooting).
Usage: python3 sweep2.py g_start g_end out.jsonl z0.npy"""
import sys, json, time
from fractions import Fraction
import numpy as np
from flint import arb
import orbit, pw2


def arbq(q):
    return arb(q.numerator) / arb(q.denominator)


def run(g_start, g_end, out, z0, dg0=1e-8):
    a, end = Fraction(g_start), Fraction(g_end)
    z, dz, res, _ = orbit.newton(z0, float(a), 5)
    xg = float(a)
    dg = Fraction(dg0).limit_denominator(10 ** 15)
    f = open(out, "a"); nfail = 0
    while a < end:
        b = min(a + dg, end); gm = float((a + b) / 2)
        t0 = time.time()
        good = ok = stable = strike_ok = False
        try:
            zp, dzp, _, _ = orbit.newton(list(np.array(z) + dz * (gm - xg)), gm, 1)
            w = float(b - a)
            r = [0.75 * abs(v) * w + 1e-12 for v in dzp]
            R = orbit.verify_interval(zp, r, arbq(a), arbq(b))
            ok = R["ok"]
            if ok:
                stable = R["stable"]
                n = len(zp) // 3
                strike_ok = all(pw2.check_no_early_strike(R["B"]["steps"][k], R["Z"][3 * k + 2])[0] for k in range(n))
            good = ok and stable and strike_ok
        except Exception as e:
            print("exception", e, flush=True)
        if good:
            rec = dict(a=str(a), b=str(b), w=float(b - a),
                       K=[[float(k.lower()), float(k.upper())] for k in R["K"]],
                       q={k: [float(v.lower()), float(v.upper())] for k, v in R["q"].items()},
                       sec=round(time.time() - t0, 2))
            f.write(json.dumps(rec) + "\n"); f.flush()
            a = b; z, dz, xg = zp, dzp, gm
            dg = dg * Fraction(6, 5); nfail = 0
        else:
            dg = dg * Fraction(3, 5); nfail += 1
            if dg < Fraction(1, 10 ** 13) or nfail > 30:
                f.write(json.dumps(dict(stop_at=str(a), ok=ok, stable=stable, strike_ok=strike_ok)) + "\n")
                f.close(); return
    f.write(json.dumps(dict(done=str(end))) + "\n"); f.close()


if __name__ == "__main__":
    run(sys.argv[1], sys.argv[2], sys.argv[3], list(np.load(sys.argv[4])))
