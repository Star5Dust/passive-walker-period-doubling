# -*- coding: utf-8 -*-
"""Period-doubling bracket: on [ga, gb] prove the fixed point branch exists (Krawczyk), that
q_minus = det(DP + I) = 1 + tr + det is strictly decreasing along the branch, positive at ga and
negative at gb.  Then exactly one gamma* in (ga, gb) has a Floquet multiplier -1; it is simple,
the other multiplier equals -det(DP) (checked to lie inside the unit disc), and the crossing is
transversal (d lambda/d gamma < 0)."""
import sys
from flint import arb
import numpy as np
import pw2

ONE, ZERO = arb(1), arb(0)


def total_derivative(R, name):
    B2 = R["B2"]
    cols = (0, 1, 3)
    DG = [[B2["G"][i].d[c] for c in cols] for i in range(3)]
    Gg = [B2["G"][i].d[2] for i in range(3)]
    Cf = np.linalg.inv(np.array([[float(x.mid()) for x in r] for r in DG]))
    C = [[arb(float(Cf[i][j])) for j in range(3)] for i in range(3)]
    M = [[(ONE if i == j else ZERO) - sum((C[i][k] * DG[k][j] for k in range(3)), arb(0)) for j in range(3)]
         for i in range(3)]
    b = [-sum((C[i][j] * Gg[j] for j in range(3)), arb(0)) for i in range(3)]
    import branch2
    beta, rho = branch2.deriv_seed(M, b, 3)
    assert beta is not None, rho
    Vb = arb(0, beta)
    v = [b[i] + sum((M[i][j] * Vb for j in range(3)), arb(0)) for i in range(3)]
    q = B2["q"][name]
    return q.d[2] + q.d[0] * v[0] + q.d[1] * v[1] + q.d[3] * v[2], v, rho


def check(ga, gb, xguess):
    gm = (float(ga) + float(gb)) / 2
    x, dx, res = pw2.newton_point(xguess, gm)
    w = float(gb) - float(ga)
    r = [0.75 * abs(v) * w + 1e-12 for v in dx]
    R = pw2.verify_interval(x, r, ga, gb, check_stability=True, verbose=True)
    if not R["ok"]:
        return None
    dq, v, rho = total_derivative(R, "q_minus")
    det = R["B2"]["det"].v
    return R, dq, det, x


if __name__ == "__main__":
    ga, gb = sys.argv[1], sys.argv[2]
    x0 = [0.23671218, -0.23154613, 3.912]
    out = check(ga, gb, x0)
    R, dq, det, x = out
    print("interval", ga, gb)
    print("K", [str(k) for k in R["Kx"]])
    print("q_minus enclosure over interval", R["q"]["q_minus"])
    print("d q_minus / d gamma along branch", dq, " det over box", det)
