# -*- coding: utf-8 -*-
"""Part 1 of the period-2 theorem: the branch for amplitude a in (0, a1], a1 = 1e-4 (b = a^2 in [0, 1e-8])."""
import json, sys
from fractions import Fraction
import numpy as np
from flint import arb
import part1c as Q, branch2 as B2, pd, pw2, orbit

NZ = 12
tm = Q.TM('p1/pc6.json', 'p1/pb6_1e-4.json')
a1q = Fraction(1, 10000)
a1 = arb(1) / 10000
b1 = a1 * a1
print("=== main tube, b in [0, b1], b1 = a1^2, a1 = 1e-4")
R = Q.run(tm, arb(0), b1, name="main")
assert R['ok']
B = R['B']
Zb = [arb(R['Zc'][i]) + arb(R['Zp1'][i]) * R['S'] + R['K'][i] for i in range(NZ)]
names = ["m1", "m2", "m3", "d2", "d3", "gamma", "eps2", "eps3", "f1", "f2", "f3", "ell"]
for i in range(NZ):
    print("  %-6s centre % .16e slope % .6e U %.2e  range over [0,b1]: %s" % (names[i], R['Zc'][i], R['Zp1'][i], R['U'][i], Zb[i].str(12)))
ell = Zb[11]
print("ell in", ell.str(15), " positive:", (ell > 0) is True)
lam = -1 + B * ell
print("lambda = -1 + b ell: at b1 lambda in", (-1 + b1 * ell).str(15))
mu1_min = (1 - b1 * arb(ell.upper())) ** 2
print("mu1 = lambda^2 >= ", mu1_min.str(15))
assert (ell > 0) is True and (b1 * ell < 1) is True

print("=== tight zero at b = 0 and at b = b1")
R0 = Q.run(tm, arb(0), arb(0), name="b=0 ")
R1 = Q.run(tm, b1, b1, name="b=b1")
assert R0['ok'] and R1['ok']
for RR, bb, nm in ((R0, arb(0), "b=0"), (R1, b1, "b=b1")):
    base, reg, enc = Q.tube(RR, bb)
    baseM, regM, encM = Q.tube(R, bb)
    RR_U = R['U']
    # review item 6: strict comparison with the exact tube radius around the (enclosed) base point
    inside = all((abs(enc[i] - baseM[i]) < arb(RR_U[i])) is True for i in range(NZ))
    print(nm, "tight zero inside the main tube:", inside, " max radius of tight enclosure %.2e" % max(float(x.rad()) for x in enc[:6]))
    assert inside
    RR['enc'] = enc
z0 = R0['enc']
print("b=0: theta0 =", z0[0].str(25), " thetadot0 =", z0[1].str(25), " T =", z0[2].str(25), " gamma =", z0[5].str(25))
print("     d =", z0[3].str(20), z0[4].str(20), " ell(0) =", z0[11].str(15))

print("=== identification of the b = 0 point with the period-doubling point of Theorem B")
ga, gb = "0.0150884379", "0.0150884381"
x = [0.23716586359160488, -0.23192707642403593, 3.9124092124805214]
Rb, dq, det, _ = pd.check(ga, gb, x)
X = Rb['X']
inb = (z0[5] > arb(ga)) is True and (z0[5] < arb(gb)) is True
inx = all(X[i].contains(z0[i]) for i in range(3))
print("gamma(0) inside the bracket:", inb, "  fixed point inside the uniqueness box of the bracket:", inx,
      "  dq_minus/dgamma on bracket in [%.3f, %.3f]" % (float(dq.lower()), float(dq.upper())))
assert inb and inx and (dq < 0) is True

print("=== junction with the amplitude sweep at a = a1")
rec = json.loads(open((sys.argv[4] if len(sys.argv) > 4 else 'runs5') + '/c01.jsonl').readline())   # 4th argument: directory of the sweep records
assert Fraction(rec['a']) == a1q
z1 = R1['enc']
m, d = z1[0:3], [arb(1), z1[3], z1[4]]
w = [m[i] + a1 * d[i] for i in range(3)] + [m[i] - a1 * d[i] for i in range(3)] + [z1[5]]
base = [B2.unexact(t) for t in rec['base_lo']]
ins = B2.inside(w, base, rec['U'])     # strict, radii read from JSON shrunk by 1e-12 (review items 6, 9)
print("Part-1 orbit at a1 inside the uniqueness region of the first sweep interval:", ins)
print("   margins (|w - base| upper / U):", ["%.3f" % (float(abs(w[i] - base[i]).upper()) / rec['U'][i]) for i in range(7)])
assert ins
print("gamma(a1) in", z1[5].str(25))

print("=== heelstrike convention on a in [0, a1] (direct integration on boxes)")
def boxes(alo, ahi):
    Aint = alo.union(ahi); Bint = Aint * Aint
    Zk = [arb(R['Zc'][i]) + arb(R['Zp1'][i]) * (Bint - R['bm']) + R['K'][i] for i in range(NZ)]
    mk, dk = Zk[0:3], [arb(1), Zk[3], Zk[4]]
    return [mk[i] + Aint * dk[i] for i in range(3)] + [mk[i] - Aint * dk[i] for i in range(3)], Zk[5]
NP = int(sys.argv[1]) if len(sys.argv) > 1 else 4
strike_all = True
for k in range(NP):
    alo, ahi = a1 * k / NP, a1 * (k + 1) / NP
    z, gk = boxes(alo, ahi)
    E = orbit.evaluate_orbit(z, gk, keep=True)
    st = all(pw2.check_no_early_strike(E['steps'][kk], z[3 * kk + 2])[0] for kk in range(2))
    strike_all = strike_all and st
    print("  a in [%.2e, %.2e]: no early strike: %s" % (float(alo.mid()), float(ahi.mid()), st))
print("=== determinant of the two-stride monodromy on a in [0, a1]")
# det M = det DP(x1) det DP(x0),  det DP = det(DPsi) / (dh/dT)   (Schur complement of the heelstrike row);
# DPsi is enclosed on the boxes of w0 and w1 from the Taylor model
ND = int(sys.argv[2]) if len(sys.argv) > 2 else 1000
detmax = None; dets = None
for k in range(ND):
    alo, ahi = a1 * k / ND, a1 * (k + 1) / ND
    z, gk = boxes(alo, ahi)
    dt = arb(1)
    for kk in range(2):
        D = tm.tensors(z[3 * kk:3 * kk + 3], gk, 1).form([], free=1)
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
               gamma0=z0[5].str(30), gamma_a1=z1[5].str(30),
               gamma_range=[float(Zb[5].lower()), float(Zb[5].upper())],
               detmax=float(detmax.upper()), mu1_min=float(mu1_min.lower())), open(sys.argv[3] if len(sys.argv) > 3 else 'p1/part1_result.json', 'w'), indent=1)
print("PART 1 VERIFIED")
