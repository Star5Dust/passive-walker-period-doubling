# -*- coding: utf-8 -*-
"""Strong heelstrike check (Lemma 2) for part (1) of Theorem D: 16 amplitude pieces of [0, 1e-4], both steps."""
from flint import arb
import strike_d as S, part1c as Q
tm = Q.TM('p1/pc6.json', 'p1/pb6_1e-4.json')
a1 = arb(1) / 10000; b1 = a1 * a1
R = Q.run(tm, arb(0), b1, verbose=False)
assert R['ok']
NZ = 12; nb = 0
for k in range(16):
    alo, ahi = a1 * k / 16, a1 * (k + 1) / 16
    A = alo.union(ahi); Bb = A * A
    Z = [arb(R['Zc'][i]) + arb(R['Zp1'][i]) * (Bb - R['bm']) + R['K'][i] for i in range(NZ)]
    m, d = Z[0:3], [arb(1), Z[3], Z[4]]
    z = [m[i] + A * d[i] for i in range(3)] + [m[i] - A * d[i] for i in range(3)]
    for kk in range(2):
        X = z[3 * kk:3 * kk + 3]
        y0 = S.SC.pw_rig.init_state(X[0], X[1], False)
        _, steps = S.SC.pw_rig.integrate(y0, Z[5], X[2], False, keep=True, hstep=arb(1) / 8)
        ok, tb = S.steps_ok(steps, X[2])
        print("piece %2d step %d: %s" % (k, kk, ok))
        if not ok:
            nb += 1
print("part 1: 16 amplitude pieces x 2 steps checked; failures", nb)
if nb:
    raise SystemExit(1)
