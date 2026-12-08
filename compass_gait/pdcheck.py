# -*- coding: utf-8 -*-
"""Supplementary checks at a certified period-doubling point (reads pd_n{n}.json):
 (1) remaining two multipliers of P^n strictly inside the unit circle (exact eigenvalue -1 factored out);
 (2) sign of d q_minus / d gamma along the branch of period-n points (interval linear solve);
 (3) every stride: no s in (0,1) with h = ts+tn-2 gamma = 0 and swing leg ahead (tn<ts) except s=1;
     checked as: on every sub-interval tn>ts or h<0; on the last one h'>0 and tn<ts (transversal strike).
     Convention (standard for the compass gait): swing-foot scuffing while tn>ts is ignored."""
import sys, json
import numpy as np
from flint import arb, ctx
import cgr, pdcert
from pdcert import Faug, monodromy, det3
from tputil import coeff, unit, const

ONE, ZERO = arb(1), arb(0)


def eig_check(A):
    tr = A[0][0] + A[1][1] + A[2][2]
    s = tr + 1               # lambda2 + lambda3
    p = -det3(A)             # lambda2 * lambda3   (det = -lambda2 lambda3)
    q1 = 1 - s + p           # chi2(1)
    q2 = 1 + s + p           # chi2(-1)
    q3 = 1 - p
    q4 = 1 + p
    return dict(s=s, p=p, ok=all((x > 0) is True for x in (q1, q2, q3, q4)), q=(q1, q2, q3, q4))


def direction(Kx, n):
    m = 4 * n + 1
    F, M = Faug(Kx, n, 2)
    J = [[coeff(Fi, unit(j, m)) for j in range(m)] for Fi in F]
    Fz = [[J[i][j] for j in range(m - 1)] for i in range(m - 1)]
    Fg = [J[i][m - 1] for i in range(m - 1)]
    qz = [J[m - 1][j] for j in range(m - 1)]
    qg = J[m - 1][m - 1]
    k = m - 1
    Cf = np.linalg.inv(np.array([[float(x.mid()) for x in r] for r in Fz]))
    C = [[arb(float(Cf[i][j])) for j in range(k)] for i in range(k)]
    v0 = [-sum((C[i][j] * Fg[j] for j in range(k)), ZERO) for i in range(k)]
    R = [[(ONE if i == j else ZERO) - sum((C[i][l] * Fz[l][j] for l in range(k)), ZERO) for j in range(k)] for i in range(k)]
    rad = max(float(abs(x).upper()) for x in v0) * 1e-6 + 1e-20
    for _ in range(30):
        V = [arb(v0[i].mid(), float(v0[i].rad()) + rad) for i in range(k)]
        K = [v0[i] + sum((R[i][j] * V[j] for j in range(k)), ZERO) for i in range(k)]
        if all(V[i].contains_interior(K[i]) for i in range(k)):
            dq = qg + sum((qz[i] * K[i] for i in range(k)), ZERO)
            return dq, K
        rad *= 4
    raise RuntimeError('direction solve failed')


def strike_check(z, sub=16):
    """z = (ts0, ws0, wn0, gamma, T) balls. Uses degree-0 flow (all variables fixed)."""
    Y, pieces, V = cgr.flow(z, D=0, keep=True, fixed=(0, 1, 2, 3, 4))
    gam, T = z[3], z[4]
    N = cgr.CFG['N']
    zero5 = (0,) * 5
    nP = len(pieces)
    report = dict(ok=True)
    for ip, pc in enumerate(pieces):
        for j in range(sub):
            s = (pc.h * j / sub).union(pc.h * (j + 1) / sub)
            st = []
            for i in range(4):
                Ci = [pc.C[k][i] for k in range(N + 1)]
                st.append(const(cgr.tp_eval_s(Ci, pc.R[i], s, N)))
            ts, tn, ws, wn = st
            h = ts + tn - 2 * gam
            hd = ws + wn
            first = (ip == 0 and j == 0)
            last = (ip == nP - 1 and j == sub - 1)
            if last:
                good = (hd > 0) is True and (tn < ts) is True
            else:
                good = (tn - ts > 0) is True or (h < 0) is True
            if not good:
                report['ok'] = False
                report.setdefault('fail', []).append((ip, j, h.str(5), hd.str(5)))
    return report


if __name__ == '__main__':
    n = int(sys.argv[1])
    cgr.setprec(128); cgr.CFG['N'] = 30; cgr.CFG['H'] = arb(1) / 32
    d = json.load(open('pd_n%d.json' % n))
    Kx = [arb(s) for s in d['w']]
    _, M = Faug(Kx, n, 1)
    A = [[const(M[i][j]) for j in range(3)] for i in range(3)]
    e = eig_check(A)
    print('other multipliers: lambda2+lambda3', e['s'].str(10), 'lambda2*lambda3', e['p'].str(10), 'inside unit circle:', e['ok'])
    dq, _ = direction(Kx, n)
    print('d q_minus/d gamma along branch', dq.str(10))
    for k in range(n):
        z = [Kx[4 * k], Kx[4 * k + 1], Kx[4 * k + 2], Kx[4 * n], Kx[4 * k + 3]]
        r = strike_check(z)
        print('stride', k, 'strike check', r['ok'], r.get('fail', '')[:3] if not r['ok'] else '')
