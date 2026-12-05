# -*- coding: utf-8 -*-
"""Part 3 of the period-2 theorem: the end of the branch at the second period-doubling point.
Bracket [a_end, a_end + 3*8e-9] (a_end = end of the amplitude sweep): the branch exists, q_minus is strictly
decreasing along it, positive at the left end and negative at the right end; the period-doubling point of
Theorem C lies on the branch inside the bracket."""
import json, sys
from fractions import Fraction
import numpy as np
from flint import arb
import branch2 as B2

M = 7
recs = [json.loads(l) for l in open(sys.argv[1])]
last = [r for r in recs if 'a' in r][-1]
a0 = Fraction(last['b'])
assert a0 == Fraction(182796923, 20000000000)
step = Fraction(8, 10 ** 9); NI = 3
prev_end = [B2.unexact(t) for t in last['end_hi']]
w = [0.5 * (x[0] + x[1]) for x in last['W']]
out = []
print("left end of the bracket a_end =", float(a0), " q_minus on the last sweep interval in", last['q']['q_minus'])
R = None
for k in range(NI):
    a, b = a0 + k * step, a0 + (k + 1) * step
    w, v, res = B2.newton(w, float((a + b) / 2), 4)
    R = B2.verify(w, v, B2.arbq(a), B2.arbq(b), prev_end=prev_end)
    for _ in range(3):
        if R['ok']:
            break
        R = B2.verify(w, v, B2.arbq(a), B2.arbq(b), prev_end=prev_end, rvec=[2.5 * x for x in R['Kabs']])
    glued = B2.inside(prev_end, R['base_lo'], R['U'])
    dq = R['dq_q_minus']
    q = R['q']
    okk = (R['ok'] and R['strike_ok'] and glued and (dq < 0) is True and (q['q_plus'] > 0) is True and (q['q_det'] > 0) is True)
    print("[%.12f, %.12f] krawczyk %s ratio %.3f strike %s glued %s  dq_minus/da in [%.1f, %.1f]  q_plus >= %.4f  q_det >= %.4f  q_minus in [%.3e, %.3e]"
          % (float(a), float(b), R['ok'], R['ratio'], R['strike_ok'], glued, float(dq.lower()), float(dq.upper()),
             float(q['q_plus'].lower()), float(q['q_det'].lower()), float(q['q_minus'].lower()), float(q['q_minus'].upper())))
    assert okk
    # strong heelstrike check (conventions (a) and (b) agree), both steps, on the hull W
    import strike_d
    for kk in range(2):
        X = R['W'][3 * kk:3 * kk + 3]
        y0 = strike_d.SC.pw_rig.init_state(X[0], X[1], False)
        _, stp = strike_d.SC.pw_rig.integrate(y0, R['W'][6], X[2], False, keep=True, hstep=arb(1) / 8)
        sok, _ = strike_d.steps_ok(stp, X[2])
        print("   step %d: conventions (a) and (b) agree on W: %s" % (kk, sok))
        assert sok
    out.append(dict(a=str(a), b=str(b), R=R))
    prev_end = R['end_hi']
ahi = a0 + NI * step
# tight enclosures at both ends of the bracket
for nm, aa, rec in (("left", a0, out[0]), ("right", ahi, out[-1])):
    wt, vt, res = B2.newton(w if nm == "right" else [0.5 * (x[0] + x[1]) for x in last['W']], float(aa), 5)
    Rt = B2.verify(wt, vt, B2.arbq(aa), B2.arbq(aa))
    assert Rt['ok']
    if nm == "left":
        ins = B2.inside(Rt['end_lo'], rec['R']['base_lo'], rec['R']['U'])
    else:
        ins = B2.inside(Rt['end_lo'], rec['R']['base_hi'], rec['R']['U'])
    qm = Rt['q']['q_minus']
    print(nm, "end a = %.12f: tight zero inside the tube: %s   q_minus in [%.6e, %.6e]   gamma = %s" % (float(aa), ins, float(qm.lower()), float(qm.upper()), Rt['end_lo'][6].str(20)))
    assert ins
    if nm == "left":
        assert (qm > 0) is True
    else:
        assert (qm < 0) is True
# the period-doubling point of Theorem C (crit_n.py, 192-bit run)
C = dict(th0="[0.2578215053485591295774795 +/- 1.26e-26]", thd0="[-0.2486652543009207355647891 +/- 2.25e-26]", T0="[4.056476279401866890645312 +/- 4.43e-25]",
         th1="[0.2395417930446719381289841 +/- 1.97e-26]", thd1="[-0.2351768582897744906318340 +/- 4.89e-26]", T1="[3.713778665382671306476376 +/- 2.03e-25]",
         g="[0.0176693748624630153755456628688 +/- 6.93e-32]")
wC = [arb(C[k]) for k in ("th0", "thd0", "T0", "th1", "thd1", "T1", "g")]
aC = (wC[0] - wC[3]) / 2
print("amplitude of the Theorem C point a2* =", aC.str(25))
found = False
for rec in out:
    alo, bhi = B2.arbq(Fraction(rec['a'])), B2.arbq(Fraction(rec['b']))
    if (aC > alo) is True and (aC < bhi) is True:
        R = rec['R']
        t = (aC - alo) / (bhi - alo)
        base = [R['base_lo'][i] + (R['base_hi'][i] - R['base_lo'][i]) * t for i in range(M)]
        ins = B2.inside(wC, base, R['U'])
        print("Theorem C point lies in the interval [%s, %s] and inside the uniqueness tube of the branch there: %s" % (float(Fraction(rec['a'])), float(Fraction(rec['b'])), ins))
        print("   |w_C - base| / U:", ["%.3f" % (float(abs(wC[i] - base[i]).upper()) / float(R['U'][i].rad())) for i in range(M)])
        assert ins
        found = True
assert found
print("PART 3 VERIFIED: q_minus > 0 on [a_end, a2*), q_minus(a2*) = 0, gamma(a2*) = gamma_2*")
