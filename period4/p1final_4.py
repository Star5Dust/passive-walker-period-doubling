# -*- coding: utf-8 -*-
"""Part 1 of the period-4 theorem: the branch for amplitude a in (0, a1], a1 = 1e-4 (b = a^2 in [0, 1e-8]).
Usage: python3 p1final_4.py [n_strike_pieces] [n_det_pieces] [out.json] [sweep_dir]"""
import json, sys
from fractions import Fraction
import numpy as np
from flint import arb, ctx
import part1_4 as P, branch4 as B4, pw2, orbit
import strike_d

NZ = 24
tms = [P.TM4(0, 'p4/pc6_0.json', 'p4/pb6_0.json'), P.TM4(1, 'p4/pc6_1.json', 'p4/pb6_1.json')]
a1q = Fraction(1, 10000)
a1 = arb(1) / 10000
b1 = a1 * a1
print("=== main tube, b in [0, b1], b1 = a1^2, a1 = 1e-4")
R = P.run(tms, arb(0), b1, name="main")
assert R['ok']
Bint = R['B']
Zb = [arb(R['Zc'][i]) + arb(R['Zp1'][i]) * R['S'] + R['K'][i] for i in range(NZ)]
names = ["m0_1", "m0_2", "m0_3", "m1_1", "m1_2", "m1_3", "d0_2", "d0_3", "d1_1", "d1_2", "d1_3", "gamma",
         "eps0_2", "eps0_3", "eps1_1", "eps1_2", "eps1_3", "f0_1", "f0_2", "f0_3", "f1_1", "f1_2", "f1_3", "ell"]
for i in range(NZ):
    print("  %-7s centre % .16e slope % .6e U %.2e  range over [0,b1]: %s" % (names[i], R['Zc'][i], R['Zp1'][i], R['U'][i], Zb[i].str(12)))
ell = Zb[23]
print("ell in", ell.str(15), " positive:", (ell > 0) is True)
print("lambda = -1 + b ell: at b1 lambda in", (-1 + b1 * ell).str(15))
mu1_min = (1 - b1 * arb(ell.upper())) ** 2
print("mu1 = lambda^2 >= ", mu1_min.str(15))
assert (ell > 0) is True and (b1 * ell < 1) is True

print("=== tight zero at b = 0 and at b = b1")
R0 = P.run(tms, arb(0), arb(0), name="b=0 ")
R1 = P.run(tms, b1, b1, name="b=b1")
assert R0['ok'] and R1['ok']
for RR, bb, nm in ((R0, arb(0), "b=0"), (R1, b1, "b=b1")):
    base, reg, enc = P.tube(RR, bb)
    baseM, regM, encM = P.tube(R, bb)
    inside = all((abs(enc[i] - baseM[i]) < arb(R['U'][i])) is True for i in range(NZ))
    print(nm, "tight zero inside the main tube:", inside, " max radius of tight enclosure (orbit part) %.2e" % max(float(x.rad()) for x in enc[:12]))
    assert inside
    RR['enc'] = enc
z0 = R0['enc']
print("b=0: m0 =", [x.str(20) for x in z0[0:3]], " m1 =", [x.str(20) for x in z0[3:6]], " gamma =", z0[11].str(20))
print("     ell(0) =", z0[23].str(15))

print("=== identification of the b = 0 point with the period-doubling point of Theorem C")
# At b = 0 the (S, A) equations say: (m1, m0) is a period-2 gait at gamma(0) and the lifted vector d is mapped to
# minus itself by the two-stride map, i.e. q_minus = 1 + tr + det of the period-2 monodromy vanishes there.  So
# (m1, m0, gamma(0)) is a zero of the augmented system of crit_n.py (period-2 numbering: stride 0 = m1).  That
# system has exactly one zero in the box W below (Krawczyk test at 192 bits), which contains the Theorem C point.
import crit, crit_n
saved = (ctx.prec, pw2.N, pw2.HSTEP)
crit.setprec(192, 26, 16)
C = dict(th0="[0.2578215053485591295774795 +/- 1.26e-26]", thd0="[-0.2486652543009207355647891 +/- 2.25e-26]", T0="[4.056476279401866890645312 +/- 4.43e-25]",
         th1="[0.2395417930446719381289841 +/- 1.97e-26]", thd1="[-0.2351768582897744906318340 +/- 4.89e-26]", T1="[3.713778665382671306476376 +/- 2.03e-25]",
         g="[0.0176693748624630153755456628688 +/- 6.93e-32]")
wC = [arb(C[k]) for k in ("th0", "thd0", "T0", "th1", "thd1", "T1", "g")]
wc = [arb(x.mid()) for x in wC]
RADC = 1e-9
okC, KC, WC, _ = crit_n.krawczyk(wc, RADC)
print("augmented period-2 system: Krawczyk on the box of radius %.0e around the Theorem C point: %s" % (RADC, okC))
assert okC
zz = [z0[3], z0[4], z0[5], z0[0], z0[1], z0[2], z0[11]]
inC = all((WC[i].contains_interior(zz[i])) for i in range(7))
print("b=0 point inside that uniqueness box:", inC, "  (|b=0 point - Theorem C point| max %.2e)" % max(float(abs(zz[i] - wC[i]).upper()) for i in range(7)))
assert inC
ctx.prec, pw2.N, pw2.HSTEP = saved

print("=== junction with the amplitude sweep at a = a1")
sweep = sys.argv[4] if len(sys.argv) > 4 else 'runs4'
rec = json.loads(open(sweep + '/c01.jsonl').readline())
assert Fraction(rec['a']) == a1q
z1 = R1['enc']
V = P.unpack(z1, arb(1), arb(0))


def orbit_from(Vd, A):
    m0, m1, d0, d1 = Vd['m0'], Vd['m1'], Vd['d0'], Vd['d1']
    return ([m0[i] + A * d0[i] for i in range(3)] + [m1[i] + A * d1[i] for i in range(3)] +
            [m0[i] - A * d0[i] for i in range(3)] + [m1[i] - A * d1[i] for i in range(3)])


w = orbit_from(V, a1) + [V['g']]
base = [B4.unexact(t) for t in rec['base_lo']]
ins = B4.inside(w, base, rec['U'])
print("Part-1 orbit at a1 inside the uniqueness region of the first sweep interval:", ins)
print("   margins (|w - base| upper / U):", ["%.3f" % (float(abs(w[i] - base[i]).upper()) / rec['U'][i]) for i in range(13)])
if not ins:
    # bridge: a point Krawczyk test of the period-4 system at a = a1 with a wider uniqueness region U' that contains
    # both the Part-1 enclosure and the whole uniqueness region of the first sweep interval at a1 (which contains
    # the sweep's zero).  Uniqueness in U' identifies the two zeros.
    wf = [float(x.mid()) for x in w]
    wt, vt, res = B4.newton(wf, float(a1q), 4)
    tub = [base[i] + arb(0, B4.tube_radius(rec['U'][i])) for i in range(13)]
    need = [max(float(abs(w[i] - B4.arb(wt[i])).upper()), float(abs(tub[i] - B4.arb(wt[i])).upper())) for i in range(13)]
    Rt = B4.verify(wt, vt, B4.arbq(a1q), B4.arbq(a1q), rvec=[2.0 * x for x in need])
    assert Rt['ok']
    ctr = Rt['base_lo']
    in1 = B4.inside(w, ctr, Rt['U']); in2 = B4.inside(tub, ctr, Rt['U'])
    # review (Codex, item 5): also check directly that the archived zero enclosure of the first sweep record lies in the bridge
    endlo = [B4.unexact(t) for t in rec['end_lo']]
    in3 = B4.inside(endlo, ctr, Rt['U'])
    print("   archived end_lo of the first sweep interval inside the bridge region:", in3)
    in2 = in2 and in3
    print("bridge at a1: point Krawczyk ok %s (ratio %.3f); Part-1 enclosure inside its region %s; sweep uniqueness box inside its region %s"
          % (Rt['ok'], Rt['ratio'], in1, in2))
    ins = in1 and in2
assert ins
print("gamma(a1) in", V['g'].str(25))


def boxes(alo, ahi):
    Aint = alo.union(ahi); Bb = Aint * Aint
    Zk = [arb(R['Zc'][i]) + arb(R['Zp1'][i]) * (Bb - R['bm']) + R['K'][i] for i in range(NZ)]
    Vk = P.unpack(Zk, arb(1), arb(0))
    return orbit_from(Vk, Aint), Vk['g']


print("=== heelstrike conventions on a in [0, a1] (direct integration on boxes, four strides)")
NP = int(sys.argv[1]) if len(sys.argv) > 1 else 8
strike_all = True
for k in range(NP):
    alo, ahi = a1 * k / NP, a1 * (k + 1) / NP
    z, gk = boxes(alo, ahi)
    E = orbit.evaluate_orbit(z, gk, keep=True)
    st_a = all(pw2.check_no_early_strike(E['steps'][kk], z[3 * kk + 2])[0] for kk in range(4))
    st_b = True
    for kk in range(4):
        X = z[3 * kk:3 * kk + 3]
        y0 = strike_d.SC.pw_rig.init_state(X[0], X[1], False)
        _, stp = strike_d.SC.pw_rig.integrate(y0, gk, X[2], False, keep=True, hstep=arb(1) / 8)
        st_b = st_b and strike_d.steps_ok(stp, X[2])[0]
    strike_all = strike_all and st_a and st_b
    print("  a in [%.3e, %.3e]: convention (a) check %s, strong check (conventions agree) %s" % (float(alo.mid()), float(ahi.mid()), st_a, st_b))

print("=== determinant of the four-stride monodromy on a in [0, a1]")
ND = int(sys.argv[2]) if len(sys.argv) > 2 else 200
dets = None
for k in range(ND):
    alo, ahi = a1 * k / ND, a1 * (k + 1) / ND
    z, gk = boxes(alo, ahi)
    dt = arb(1)
    for kk in range(4):
        D = tms[kk % 2].tensors(z[3 * kk:3 * kk + 3], gk, 1).form([], free=1)
        det3 = (D[0][0] * (D[1][1] * D[2][2] - D[1][2] * D[2][1]) - D[0][1] * (D[1][0] * D[2][2] - D[1][2] * D[2][0])
                + D[0][2] * (D[1][0] * D[2][1] - D[1][1] * D[2][0]))
        assert (abs(D[2][2]) > 0) is True
        dt = dt * det3 / D[2][2]
    dets = dt if dets is None else dets.union(dt)
print("  det M in [%.6f, %.6f] for all a in [0, a1] (%d pieces)" % (float(dets.lower()), float(dets.upper()), ND))
detmax = abs(dets)
ok_det = (detmax < mu1_min) is True
print("|det M| <= %.6f < mu1_min: %s   (so the second multiplier det/mu1 lies inside the unit disc)" % (float(detmax.upper()), ok_det))
assert ok_det and strike_all
json.dump(dict(a1="1/10000", Zc=R['Zc'], Zp1=R['Zp1'], U=R['U'], bm=float(R['bm'].mid()),
               ell=[float(ell.lower()), float(ell.upper())],
               gamma0=z0[11].str(30), gamma_a1=V['g'].str(30),
               gamma_range=[float(Zb[11].lower()), float(Zb[11].upper())],
               detmax=float(detmax.upper()), mu1_min=float(mu1_min.lower())),
          open(sys.argv[3] if len(sys.argv) > 3 else 'p4/part1_result.json', 'w'), indent=1)
print("PART 1 VERIFIED")
