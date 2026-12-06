# -*- coding: utf-8 -*-
"""crit_n.py at higher working precision (for the period-8 flip, where the normal-form enclosure needs a
tighter critical point).  Usage: python3 crit_n_hp.py z.npy gamma_guess prec N"""
import sys
import numpy as np
from flint import arb
import crit, nf, orbit
import crit_n as CN

if __name__ == "__main__":
    prec, N = int(sys.argv[3]), int(sys.argv[4])
    crit.setprec(prec, N, 16)
    nf.integrate.__defaults__ = (N, arb(1) / 16)
    z = list(np.load(sys.argv[1]))
    w = [arb(float(v)) for v in z] + [arb(sys.argv[2])]
    w, res = CN.newton(w, 10)
    print("precision", prec, "bits, Taylor order", N, " newton residual", res, flush=True)
    ok = False
    for r in (1e-50, 1e-45, 1e-40, 1e-35, 1e-30):
        ok, K, W, A = CN.krawczyk(w, r)
        print("radius", r, "ok", ok, "max K rad %.1e" % max(float(k.rad()) for k in K), flush=True)
        if ok:
            break
    if not ok:
        raise SystemExit("FAILED: no trial radius passed the Krawczyk test")
    Kx = [K[i].intersection(W[i]) for i in range(len(K))]
    n = (len(Kx) - 1) // 3
    print("gamma* in", Kx[-1].str(40))
    for k in range(n):
        print("stride", k, "theta", Kx[3 * k].str(30), "thetadot", Kx[3 * k + 1].str(30), "T", Kx[3 * k + 2].str(30))
    E = orbit.evaluate_orbit(Kx[:-1], Kx[-1])
    print("det M", E['det'].v.str(25), "(other multiplier = -det)", flush=True)
    xs = [(Kx[3 * k], Kx[3 * k + 1]) for k in range(n)]
    Ts = [Kx[3 * k + 2] for k in range(n)]
    r = CN.coefficient_n(xs, Ts, Kx[-1])
    print("normal form coefficient c in", r['c'].str(15))
    print("tr", r['tr'].str(25), "det", r['det'].str(25))
