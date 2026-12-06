# -*- coding: utf-8 -*-
"""Period-n multiple shooting (as orbit.py) with a better-conditioned enclosure of the monodromy invariants.

The monodromy M = DP_{n-1} ... DP_0 of a period-4 gait has entries of size ~1e3 while tr M = O(1), so the plain
interval product (orbit.py) wraps badly on wide boxes.  Here every stride matrix is conjugated by fixed
floating-point bases S_k (columns = the Floquet directions transported along the orbit, computed at a centre
point; any invertible real matrices would do):
      M' = (S_0^-1 DP_{n-1} S_{n-1}) (S_{n-1}^-1 DP_{n-2} S_{n-2}) ... (S_1^-1 DP_0 S_0) = S_0^-1 M S_0,
so tr M' = tr M and det M' = det M exactly (S_k^-1 is enclosed in interval arithmetic), while the factors are
nearly diagonal and the product has no cancellation.  The Jury quantities q_plus, q_minus, q_det are computed
from M' as Jet1 objects in the global variables (z, gamma)."""
import os
import numpy as np
from flint import arb
import pw2, orbit
from orbit import to_global, _unit
from jets import Jet1

ONE, ZERO = arb(1), arb(0)


def bases(DPf):
    """DPf: list of n float 2x2 stride derivatives at a centre point.  Returns float bases S_0..S_{n-1}."""
    n = len(DPf)
    M = np.eye(2)
    for k in range(n):
        M = DPf[k] @ M
    lam, V = np.linalg.eig(M)
    if np.iscomplexobj(lam) and abs(lam[0].imag) > 0:
        V = np.column_stack([V[:, 0].real, V[:, 0].imag])
    else:
        V = V.real
    S = [V / np.abs(V).max(axis=0)]
    for k in range(n - 1):
        W = DPf[k] @ S[-1]
        S.append(W / np.abs(W).max(axis=0))
    return S


def inv2(S):
    a, b, c, d = [arb(float(x)) for x in (S[0][0], S[0][1], S[1][0], S[1][1])]
    det = a * d - b * c
    assert not det.contains(0), "basis matrix not invertible"
    return [[d / det, -b / det], [-c / det, a / det]], [[a, b], [c, d]]


def evaluate_orbit(z, g, keep=False, S=None):
    n = len(z) // 3
    F, DPs, steps, Hs = [], [], [], []
    for k in range(n):
        E = pw2.evaluate(z[3 * k], z[3 * k + 1], g, z[3 * k + 2], keep=keep)
        steps.append(E['steps'])
        nk = (k + 1) % n
        G = [to_global(Gi, k, n) for Gi in E['G']]
        G[0] = G[0] + Jet1(z[3 * k], _unit(3 * k, n)) - Jet1(z[3 * nk], _unit(3 * nk, n))
        G[1] = G[1] + Jet1(z[3 * k + 1], _unit(3 * k + 1, n)) - Jet1(z[3 * nk + 1], _unit(3 * nk + 1, n))
        F += G
        Hs.append(E['DGj'])
        DPs.append([[to_global(E['DP'][i][j], k, n) for j in range(2)] for i in range(2)])
    if S is None:
        S = (bases_qr if os.environ.get("BASES", "eig") == "qr" else bases)([np.array([[float(DPs[k][i][j].v.mid()) for j in range(2)] for i in range(2)]) for k in range(n)])
    Sinv, Sa = zip(*[inv2(s) for s in S])
    mul = lambda A, B: [[A[i][0] * B[0][j] + A[i][1] * B[1][j] for j in range(2)] for i in range(2)]
    M = None
    for k in range(n):
        Pk = mul(Sinv[(k + 1) % n], mul(DPs[k], Sa[k]))
        M = Pk if M is None else mul(Pk, M)
    tr = M[0][0] + M[1][1]
    det = M[0][0] * M[1][1] - M[0][1] * M[1][0]
    q = dict(q_plus=1 - tr + det, q_minus=1 + tr + det, q_det=1 - det)
    return dict(F=F, q=q, tr=tr, det=det, steps=steps, H=Hs, S=S, M=M)


def bases_qr(DPf):
    """Alternative bases robust to multiplier collisions: S_0 = orthogonal factor of the real Schur form of the
    monodromy at the centre, S_{k+1} = orthogonal factor of the QR decomposition of DP_k S_k."""
    import scipy.linalg as sl
    n = len(DPf)
    M = np.eye(2)
    for k in range(n):
        M = DPf[k] @ M
    T, Z = sl.schur(M, output='real')
    S = [Z]
    for k in range(n - 1):
        Q, R = np.linalg.qr(DPf[k] @ S[-1])
        S.append(Q)
    return S
