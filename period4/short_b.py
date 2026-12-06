# -*- coding: utf-8 -*-
"""Theorem E: the short-period shooting solution of the simplest walker under the two heelstrike conventions.

For every slope gamma in each verified interval:
  (i)  the shooting equations G = 0 (pw2.py: h(T) = 0, transition map, period one) have exactly one solution
       (theta0, thetadot0, T) in the Krawczyk box (parametric Krawczyk, pw2.verify_fast);
  (ii) q_plus = 1 - tr DP + det DP < 0 on the whole branch piece, so DP has a real multiplier > 1 (unstable);
  (iii) convention (b) (first t > 0 with h = 0 and h' > 0): on [0, T_lo - tail] every time piece has h != 0, or
       h' < 0, or (first piece and h' > 0); on [T_lo - tail, T_hi] h' > 0.  So every zero of h in (0, T) is a
       downward crossing and T is the convention-(b) strike time: the solution is a gait under convention (b);
  (iv) convention (a) (first t > 0 with h = 0 and theta < 0): some time piece before T_lo has theta < 0 on the
       whole piece and h of strictly opposite signs at its two ends, so h has a zero with theta < 0 before T:
       convention (a) strikes earlier and the solution is NOT a gait under convention (a).
Usage: python3 short_b.py gamma_lo gamma_hi out.jsonl x0.npy|gamma0.009   (sweeps upward from gamma_lo)"""
import sys, json, time
from fractions import Fraction
import numpy as np
from flint import arb
import pw2

ZERO = arb(0)


def piece_vals(st, s):
    th = st.val(0, s); thd = st.val(10, s); ph = st.val(20, s); phd = st.val(30, s)
    return th, thd, ph - 2 * th, phd - 2 * thd


def conv_b(steps, T, pieces=16, tail=arb("0.25")):
    Tlo = arb(T.lower()); cut = Tlo - tail
    for st in steps:
        hh = st.h if (st.h.rad() == 0) else arb(st.h.upper())
        for p in range(pieces):
            s = (hh * p / pieces).union(hh * (p + 1) / pieces)
            tp = st.t0 + s
            th, thd, h, hp = piece_vals(st, s)
            if (arb(tp.upper()) < cut) is True:
                at0 = (st.t0 == 0) is True and p == 0
                good = (h < 0) is True or (h > 0) is True or (hp < 0) is True or (at0 and (hp > 0) is True)
            else:
                good = (hp > 0) is True
            if not good:
                return False, float(tp.mid())
    return True, None


def conv_a_violation(steps, T, pieces=16):
    """Returns the time window [t1, t2] (t2 < T_lo) of a sign change of h with theta < 0 on the whole window, or None.
    Piece end points are exact times; inside a maximal run of consecutive pieces on which theta < 0 is proved, any
    two end points with strictly opposite signs of h give a zero of h with theta < 0 (intermediate value theorem)."""
    Tlo = arb(T.lower())
    run = []                       # list of (time, sign of h) at end points of the current theta < 0 run
    for st in steps:
        hh = st.h if (st.h.rad() == 0) else arb(st.h.upper())
        for p in range(pieces):
            s0, s1 = hh * p / pieces, hh * (p + 1) / pieces
            if not ((st.t0 + s1 < Tlo) is True):
                return None
            th = piece_vals(st, s0.union(s1))[0]
            if not ((th < 0) is True):
                run = []
                continue
            for s_ in (s0, s1):
                h = piece_vals(st, s_)[2]
                sg = 1 if (h > 0) is True else (-1 if (h < 0) is True else 0)
                if sg != 0:
                    for (t_, g_) in run:
                        if g_ == -sg:
                            return (t_, float((st.t0 + s_).mid()))
                    run.append((float((st.t0 + s_).mid()), sg))
    return None


def arbq(q):
    return arb(q.numerator) / arb(q.denominator)


def check_interval(x, ga, gb, rad):
    R = pw2.verify_fast(x, rad, arbq(ga), arbq(gb))
    if not R['ok']:
        return R, False
    qp = R['q']['q_plus']
    K = [R['K'][i].intersection(R['X'][i]) for i in range(3)]
    unstable = (qp < 0) is True
    # conventions on the Krawczyk box (all solutions of the interval lie there)
    E = pw2.evaluate(K[0], K[1], R['Gam'], K[2], keep=True)
    bok, tb = conv_b(E['steps'], K[2])
    av = conv_a_violation(E['steps'], K[2])
    R.update(K2=K, unstable=unstable, conv_b=bok, conv_a_violation=av)
    return R, (unstable and bok)


def run(glo, ghi, out, x0, dfrac=2e-3):
    g, end = Fraction(glo), Fraction(ghi)
    x, dx, res = pw2.newton_point(x0, float(g), 6)
    dg = Fraction(int(dfrac * float(g) * 10 ** 18), 10 ** 18)
    f = open(out, "a"); nfail = 0
    while g < end:
        b = min(g + dg, end)
        gm = float((g + b) / 2)
        xp = list(np.array(x) + dx * (gm - float(g)))
        xp, dxp, res = pw2.newton_point(xp, gm, 2)
        t0 = time.time()
        h = float(b - g) / 2
        rad = [1.3 * abs(dxp[i]) * h + 1e-13 for i in range(3)]
        good = False
        for attempt in range(3):
            R, good = check_interval(xp, g, b, rad)
            if R['ok'] or attempt == 2:
                break
            rad = [2 * r for r in rad]
        if good:
            K = R['K2']
            rec = dict(a=str(g), b=str(b), K=[[float(k.lower()), float(k.upper())] for k in K],
                       q_plus=[float(R['q']['q_plus'].lower()), float(R['q']['q_plus'].upper())],
                       q_minus=[float(R['q']['q_minus'].lower()), float(R['q']['q_minus'].upper())],
                       a_violation=R['conv_a_violation'], sec=round(time.time() - t0, 2))
            f.write(json.dumps(rec) + "\n"); f.flush()
            g = b; x, dx = xp, dxp
            dg = Fraction(int(dg * Fraction(5, 4) * 10 ** 18), 10 ** 18); nfail = 0
        else:
            print("fail at %.8f width %.2e ok=%s unstable=%s conv_b=%s a_violation=%s" % (float(g), float(b - g), R.get('ok'), R.get('unstable'), R.get('conv_b'), R.get('conv_a_violation')), flush=True)
            dg = Fraction(int(dg * Fraction(1, 2) * 10 ** 18) + 1, 10 ** 18); nfail += 1
            if nfail > 30:
                f.write(json.dumps(dict(stop_at=str(g))) + "\n"); f.close(); return
    f.write(json.dumps(dict(done=str(end))) + "\n"); f.close()


if __name__ == "__main__":
    x0 = [0.1939373698101818, -0.2038669274420069, 3.0961058680781637]
    if sys.argv[1] == "point":
        x, dx, res = pw2.newton_point(x0, 0.009, 6)
        R, good = check_interval(x, Fraction(9, 1000), Fraction(9, 1000), [1e-13] * 3)
        print("gamma = 0.009: Krawczyk", R['ok'], " q_plus in", R['q']['q_plus'].str(10), " unstable", R['unstable'],
              " convention (b) valid", R['conv_b'], " convention (a) violated in time window", R['conv_a_violation'])
        print(" theta0", R['K2'][0].str(16), " thetadot0", R['K2'][1].str(16), " T", R['K2'][2].str(16))
    else:
        start = np.load(sys.argv[4]) if sys.argv[4].endswith('.npy') else None
        xs = list(start) if start is not None else pw2.newton_point(x0, float(Fraction(sys.argv[1])), 12)[0]
        run(sys.argv[1], sys.argv[2], sys.argv[3], xs)
