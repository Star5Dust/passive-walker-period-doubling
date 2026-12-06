# -*- coding: utf-8 -*-
"""Part 3 of the period-4 theorem: the end of the branch at the third period-doubling point.
Bracket [a_end, a_end + NI * step] (a_end = end of the amplitude sweep): the branch exists, q_minus is strictly
decreasing along it, positive at the left end and negative at the right end; the period-doubling point of
Theorem C' (crit_n.py with n = 4, 192-bit run, runs/crit4_output.txt) lies on the branch inside the bracket.
Usage: python3 part3_4.py last_chunk.jsonl"""
import json, sys
from fractions import Fraction
import numpy as np
from flint import arb
import branch4 as B4
import strike_d

M = 13
recs = [json.loads(l) for l in open(sys.argv[1])]
last = [r for r in recs if 'a' in r][-1]
a0 = Fraction(last['b'])
assert a0 == Fraction(2484, 1000000)
step = Fraction(2, 10 ** 8); NI = 35
prev_end = [B4.unexact(t) for t in last['end_hi']]
w = [0.5 * (x[0] + x[1]) for x in last['W']]
out = []
print("left end of the bracket a_end =", float(a0), " q_minus on the last sweep interval in", last['q']['q_minus'])
for k in range(NI):
    a, b = a0 + k * step, a0 + (k + 1) * step
    w, v, res = B4.newton(w, float((a + b) / 2), 4)
    R = B4.verify(w, v, B4.arbq(a), B4.arbq(b), prev_end=prev_end)
    for _ in range(3):
        if R['ok']:
            break
        R = B4.verify(w, v, B4.arbq(a), B4.arbq(b), prev_end=prev_end, rvec=[2.5 * x for x in R['Kabs']])
    glued = B4.inside(prev_end, R['base_lo'], R['U'])
    dq = R['dq_q_minus']
    q = R['q']
    okk = (R['ok'] and R['strike_ok'] and glued and dq is not None and (dq < 0) is True and (q['q_plus'] > 0) is True and (q['q_det'] > 0) is True)
    print("[%.12f, %.12f] krawczyk %s ratio %.3f strike %s glued %s  dq_minus/da in [%.1f, %.1f]  q_plus >= %.4f  q_det >= %.4f  q_minus in [%.3e, %.3e]"
          % (float(a), float(b), R['ok'], R['ratio'], R['strike_ok'], glued, float(dq.lower()), float(dq.upper()),
             float(q['q_plus'].lower()), float(q['q_det'].lower()), float(q['q_minus'].lower()), float(q['q_minus'].upper())), flush=True)
    assert okk
    # strong heelstrike check (conventions (a) and (b) agree), all four strides, on the hull W
    for kk in range(4):
        X = R['W'][3 * kk:3 * kk + 3]
        y0 = strike_d.SC.pw_rig.init_state(X[0], X[1], False)
        _, stp = strike_d.SC.pw_rig.integrate(y0, R['W'][12], X[2], False, keep=True, hstep=arb(1) / 8)
        sok, _ = strike_d.steps_ok(stp, X[2])
        assert sok, ("strong strike check failed", kk)
    out.append(dict(a=str(a), b=str(b), R=R))
    prev_end = R['end_hi']
ahi = a0 + NI * step
for nm, aa, rec in (("left", a0, out[0]), ("right", ahi, out[-1])):
    wt, vt, res = B4.newton([0.5 * (x[0] + x[1]) for x in last['W']] if nm == "left" else w, float(aa), 5)
    Rt = B4.verify(wt, vt, B4.arbq(aa), B4.arbq(aa))
    assert Rt['ok']
    ins = B4.inside(Rt['end_lo'], rec['R']['base_lo'] if nm == "left" else rec['R']['base_hi'], rec['R']['U'])
    qm = Rt['q']['q_minus']
    print(nm, "end a = %.12f: tight zero inside the tube: %s   q_minus in [%.6e, %.6e]   gamma = %s" % (float(aa), ins, float(qm.lower()), float(qm.upper()), Rt['end_lo'][12].str(20)))
    assert ins
    assert ((qm > 0) is True) if nm == "left" else ((qm < 0) is True)
C = ["[0.2441269479950563347073803 +/- 3.33e-26]", "[-0.2386521257203876258016714 +/- 3.42e-26]", "[3.765055622056237911606632 +/- 4.95e-25]",
     "[0.2595064271528232147664187 +/- 2.81e-26]", "[-0.2497281562948016031570661 +/- 2.57e-26]", "[4.070358625866808428243410 +/- 1.40e-25]",
     "[0.2391578107491812842084172 +/- 7.36e-28]", "[-0.2352950844699002854044598 +/- 3.70e-26]", "[3.657239341562532752435374 +/- 3.88e-26]",
     "[0.2606389941130513602284321 +/- 4.38e-26]", "[-0.2512573643451069251441756 +/- 4.87e-26]", "[4.045556558528654222955964 +/- 1.17e-25]",
     "[0.01816011956356921901315659688 +/- 7.59e-30]"]
wC = [arb(c) for c in C]
aC = (wC[0] - wC[6]) / 2
print("amplitude of the Theorem C' point a3* =", aC.str(25))
found = False
for rec in out:
    alo, bhi = B4.arbq(Fraction(rec['a'])), B4.arbq(Fraction(rec['b']))
    if (aC > alo) is True and (aC < bhi) is True:
        R = rec['R']
        t = (aC - alo) / (bhi - alo)
        base = [R['base_lo'][i] + (R['base_hi'][i] - R['base_lo'][i]) * t for i in range(M)]
        ins = B4.inside(wC, base, R['U'])
        print("Theorem C' point lies in [%s, %s] and inside the uniqueness tube of the branch there: %s" % (float(Fraction(rec['a'])), float(Fraction(rec['b'])), ins))
        print("   |w_C - base| / U:", ["%.3f" % (float(abs(wC[i] - base[i]).upper()) / float(R['U'][i].rad())) for i in range(M)])
        assert ins
        found = True
assert found
print("PART 3 VERIFIED: q_minus > 0 on [a_end, a3*), q_minus(a3*) = 0, gamma(a3*) = gamma_3*")
