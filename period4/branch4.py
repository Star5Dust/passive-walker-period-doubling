# -*- coding: utf-8 -*-
"""Period-4 gait branch parametrised by the amplitude a = (theta_0 - theta_2)/2 (generalisation of branch2.py to NS strides; the pairing is k <-> k + NS/2).

Unknown w = (theta_0, thetadot_0, T_0, ..., theta_{NS-1}, thetadot_{NS-1}, T_{NS-1}, gamma) in R^(3NS+1), parameter a.
  Faug(w; a) = ( F(z, gamma) [3NS shooting equations, see orbit.py],  theta_0 - theta_{NS/2} - 2a ).

Second-order parametric Krawczyk test on a in [a_lo, a_hi]  (s = a - a_mid, |s| <= h):
  curve coordinates   w = w^ + v s + u,   u in U (small box),
  for every fixed s the map  u -> u - C(s) Faug(w^ + v s + u; a^ + s),  C(s) = C0 + C1 s,
  is enclosed by
     K_s(U) = -C(s) [F0 + F1 s + (s^2/2) D2F(W)[v, v]] + [I - C(s) D(u, s)] U,
     D(u, s) in D0 + D1 s + (D2F(W)[v] - D1) s + D2F(W)[U],     D1 = D2F(w^)[v],
  where W is the interval hull of w^ + v S + U and D2F(W) is the enclosure of the second derivatives
  of F on W (Lagrange / mean-value remainders).  K_s(U) inside int U for all s  ==>  for every
  a in [a_lo, a_hi] there is exactly one zero with u in U, depending continuously on a.
Only the remainders see the wide hull W, so the admissible step is second order in the hull width.
"""
import json, sys, time
from fractions import Fraction
import numpy as np
from flint import arb, ctx
import pw2, orbit4 as orbit

ONE, ZERO = arb(1), arb(0)
NS = 4
PI = 3 * (NS // 2)    # theta index of the partner stride (k + NS/2)
M = 3 * NS + 1


def loc(vec, k):
    """global M-vector (M = 3 NS + 1) -> local (theta_k, thetadot_k, gamma, T_k)"""
    return [vec[3 * k], vec[3 * k + 1], vec[3 * NS], vec[3 * k + 2]]


GCOL = lambda k: [3 * k, 3 * k + 1, 3 * NS, 3 * k + 2]   # local index p -> global column


def contract(Hs, vec):
    """(D^2 F)[vec] as a (3 NS + 1) x M matrix (last row = constraint, zero)."""
    out = [[ZERO] * M for _ in range(M)]
    for k in range(NS):
        vl = loc(vec, k)
        gc = GCOL(k)
        for i in range(3):
            for p in range(4):
                hd = Hs[k][i][p].d
                out[3 * k + i][gc[p]] = hd[0] * vl[0] + hd[1] * vl[1] + hd[2] * vl[2] + hd[3] * vl[3]
    return out


def jac(E):
    D = [[E['F'][i].d[j] for j in range(M)] for i in range(3 * NS)]
    row = [ZERO] * M
    row[0] = ONE; row[PI] = -ONE
    D.append(row)
    return D


def mm(A, B):
    return [[sum((A[i][k] * B[k][j] for k in range(M)), ZERO) for j in range(M)] for i in range(M)]


def mv(A, x):
    return [sum((A[i][k] * x[k] for k in range(M)), ZERO) for i in range(M)]


def fl(A):
    return np.array([[float(x.mid()) for x in r] for r in A])


def ar(A):
    return [[arb(float(x)) for x in r] for r in A]


def newton(w, a, iters=4):
    """Floating Newton for Faug(w; a) = 0. Returns w, v = dw/da, residual, evaluation at last iterate."""
    w = [float(x) for x in w]
    for _ in range(iters):
        E = orbit.evaluate_orbit([arb(x) for x in w[:3 * NS]], arb(w[3 * NS]))
        Fv = np.array([float(f.v.mid()) for f in E['F']] + [w[0] - w[PI] - 2 * a])
        D = fl(jac(E))
        w = list(np.array(w) - np.linalg.solve(D, Fv))
    eM = np.zeros(M); eM[M - 1] = 2.0      # -d(F_aug)/da: last component (amplitude-constraint row)
    return w, np.linalg.solve(D, eM), float(np.abs(Fv).max())


def verify(wh, v, alo, ahi, rfloor=0.0, rscale=2.0, rvec=None, prev_end=None):
    """alo, ahi: arb (exact). wh, v: floats. Returns dict."""
    A_ = alo.union(ahi)
    ah = arb(A_.mid())
    S = A_ - ah
    habs = arb(S.abs_upper())
    S2 = ZERO.union(habs * habs)
    vb = [arb(float(x)) for x in v]
    hf = float(habs.mid())
    vf = np.array([float(x) for x in v])
    wh = [float(x) for x in wh]
    for attempt in range(3):
        whb = [arb(x) for x in wh]
        EA = orbit.evaluate_orbit(whb[:3 * NS], whb[3 * NS])
        F0 = [f.v for f in EA['F']] + [whb[0] - whb[PI] - 2 * ah]
        D0 = jac(EA)
        D1 = contract(EA['H'], vb)
        C0f = np.linalg.inv(fl(D0))
        D1f = fl(D1)
        curv = 0.5 * hf * hf * np.abs(C0f @ (D1f @ vf))
        delta = -C0f @ np.array([float(x.mid()) for x in F0])
        if attempt == 2 or np.all(np.abs(delta) <= 0.05 * curv + 1e-15):
            break
        wh = list(np.array(wh) + delta)       # Newton re-centring (floating point, not part of the proof)
    F1 = mv(D0, vb); F1[M - 1] = F1[M - 1] - 2
    C1f = -C0f @ D1f @ C0f
    C0, C1 = ar(C0f), ar(C1f)
    r = rscale * curv + 0.1 * curv.max() + rfloor + 1e-16
    if rvec is not None:
        r = np.maximum(r, np.array(rvec))
    # rounding-noise floor: |C0| (|mid F0| + rad F0)
    noise = np.abs(C0f) @ np.array([float(abs(x).upper()) for x in F0])
    r = np.maximum(r, 4 * noise)
    if prev_end is not None:
        # the uniqueness region at the left end must contain the zero enclosure handed over by the previous interval
        s_lo0 = alo - ah
        need = np.array([float(abs(prev_end[i] - (whb[i] + vb[i] * s_lo0)).upper()) for i in range(M)])
        r = np.maximum(r, 1.1 * need + 1e-17)
    U = [arb(0, float(ri)) for ri in r]
    W = [whb[i] + vb[i] * S + U[i] for i in range(M)]
    EB = orbit.evaluate_orbit(W[:3 * NS], W[3 * NS], keep=True, S=EA['S'])
    D1W = contract(EB['H'], vb)
    D2U = contract(EB['H'], U)
    E = [[(D1W[i][j] - D1[i][j]) * S + D2U[i][j] for j in range(M)] for i in range(M)]
    CS = [[C0[i][j] + C1[i][j] * S for j in range(M)] for i in range(M)]
    C0D0 = mm(C0, D0)
    T1 = mm(C0, D1); T1b = mm(C1, D0)
    T2 = mm(C1, D1)
    T3 = mm(CS, E)
    Mtot = [[(ONE if i == j else ZERO) - C0D0[i][j] - (T1[i][j] + T1b[i][j]) * S - T2[i][j] * S2 - T3[i][j]
             for j in range(M)] for i in range(M)]
    g2 = mv(D1W, vb)
    MU = mv(Mtot, U)

    def Kat(s, s2, tighten=0):
        res = [F0[i] + F1[i] * s + g2[i] * s2 / 2 for i in range(M)]
        Cs = [[C0[i][j] + C1[i][j] * s for j in range(M)] for i in range(M)]
        cr = mv(Cs, res)
        Kc = [-cr[i] + MU[i] for i in range(M)]
        # the zero u* satisfies u* in -C(s) F(w^ + v s) + Mtot X for every box X with u* in X subset U
        for _ in range(tighten):
            MX = mv(Mtot, Kc)
            Kn = [-cr[i] + MX[i] for i in range(M)]
            Kc = [Kn[i].intersection(Kc[i]) for i in range(M)]
        return Kc

    K = Kat(S, S2)
    ok = all(U[i].contains_interior(K[i]) for i in range(M))
    if ok:
        K = Kat(S, S2, tighten=3)
    res = dict(ok=ok, K=K, U=U, W=W, EA=EA, EB=EB, h=hf, Kabs=[float(K[i].abs_upper()) for i in range(M)], ratio=max(float(K[i].abs_upper()) / float(r[i]) for i in range(M)))
    if not ok:
        return res
    # Jury quantities along the branch (mean value form)
    qs = {}
    for name in ("q_plus", "q_minus", "q_det"):
        grad = EB['q'][name].d
        lin = sum((grad[i] * vb[i] for i in range(M)), ZERO)
        qs[name] = EA['q'][name].v + lin * S + sum((grad[i] * K[i] for i in range(M)), ZERO)
        res['dq_' + name] = None
    res['q'] = qs
    res['stable'] = all((qs[k] > 0) is True for k in qs)
    # derivative of the branch: w'(a) = D^{-1} 2 e_13  in  C(S) 2 e_13 + Mtot [-beta, beta]
    c2 = [2 * CS[i][M - 1] for i in range(M)]
    beta, rho = deriv_seed(Mtot, c2, M)
    res['rho'] = rho
    if beta is not None:
        Vb = arb(0, beta)
        dw = [c2[i] + sum((Mtot[i][j] * Vb for j in range(M)), ZERO) for i in range(M)]
        for _ in range(4):      # x in X and x = c + Mtot x  ==>  x in c + Mtot X
            dw = [c2[i] + sum((Mtot[i][j] * dw[j] for j in range(M)), ZERO) for i in range(M)]
        res['dw'] = dw
        # total derivative of the Jury quantities along the branch
        for name in ("q_plus", "q_minus"):
            grad = EB['q'][name].d
            res['dq_' + name] = sum((grad[i] * dw[i] for i in range(M)), ZERO)
    # enclosures of the zero at the two end points, and uniqueness regions there
    s_lo, s_hi = alo - ah, ahi - ah
    Klo, Khi = Kat(s_lo, s_lo * s_lo, tighten=6), Kat(s_hi, s_hi * s_hi, tighten=6)
    res['end_lo'] = [whb[i] + vb[i] * s_lo + Klo[i] for i in range(M)]
    res['end_hi'] = [whb[i] + vb[i] * s_hi + Khi[i] for i in range(M)]
    res['base_lo'] = [whb[i] + vb[i] * s_lo for i in range(M)]
    res['base_hi'] = [whb[i] + vb[i] * s_hi for i in range(M)]
    res['strike_ok'] = all(pw2.check_no_early_strike(EB['steps'][k], W[3 * k + 2])[0] for k in range(NS))
    # predictor for the next interval
    Fv = np.array([float(x.mid()) for x in F0])
    res['wnew'] = list(np.array([float(x) for x in wh]) - C0f @ Fv)
    res['v'] = 2 * C0f[:, M - 1]
    res['a_mid'] = float(ah.mid())
    return res


def tube_radius(u):
    """Exact lower bound (arb) of a tube radius: from a live arb box take its exact radius; from a float read
    back from JSON shrink by a relative 1e-12 (the float may have been rounded up when it was stored)."""
    if isinstance(u, arb):
        return arb(u.rad())
    return arb(u) * (1 - arb(10) ** -12)


def inside(pt, base, U):
    """Every point of pt lies in the open tube {exact base point + u : |u_i| < r_i}.  base is an arb enclosure of
    the exact base point, so we require sup |pt_i - base_i| < r_i (review item 9)."""
    return all((abs(pt[i] - base[i]) < tube_radius(U[i])) is True for i in range(len(pt)))


def deriv_seed(Mtot, c, n):
    """Rigorous seed for x = c + Mtot x (review item 8).  Floating candidates rho, cmax, beta are only proposals;
    every inequality is decided in arb:  row_i := sum_j |Mtot_ij| < rho  for all i,  rho < 1,
    |c_i| < cmax  for all i,  (1 - rho) beta > cmax.   Then the box [-beta, beta]^n is mapped into itself."""
    rows = [sum((abs(Mtot[i][j]) for j in range(n)), ZERO) for i in range(n)]
    rho_f = max(float(r.upper()) for r in rows) * (1 + 1e-9) + 1e-300
    rho = arb(rho_f)
    if not all((r < rho) is True for r in rows) or not ((rho < 1) is True):
        return None, rho_f
    cmax_f = max(float(abs(x).upper()) for x in c) * (1 + 1e-9) + 1e-300
    cmax = arb(cmax_f)
    if not all((abs(x) < cmax) is True for x in c):
        return None, rho_f
    beta = cmax_f / (1 - rho_f) * (1 + 1e-6)
    if not (((1 - rho) * arb(beta) > cmax) is True):
        return None, rho_f
    return beta, rho_f


def exact(x):
    m, e = x.mid().man_exp()
    return [str(m), str(e), float(x.rad()) * (1 + 1e-9)]


def unexact(t):
    return arb(int(t[0])) * (arb(2) ** int(t[1])) + arb(0, t[2])


def arbq(q):
    return arb(q.numerator) / arb(q.denominator)


def run(a_start, a_end, out, w0, dfrac=5e-4, rfloor0=0.0):
    a, end = Fraction(a_start), Fraction(a_end)
    w, v, res = newton(w0, float(a), 6)
    acur = float(a)
    da = Fraction(int(dfrac * float(a) * 10 ** 18), 10 ** 18)
    f = open(out, "a"); nfail = 0; prev_end = None; first = True; k3 = None; vprev = None; aprev = None
    while a < end:
        b = min(a + da, end)
        am = float((a + b) / 2)
        dl = am - acur
        wp = np.array(w) + v * dl
        if vprev is not None:
            wp = wp + 0.5 * (v - vprev) / (acur - aprev) * dl * dl
        wp = list(wp)
        t0 = time.time()
        good = False; R = {}
        try:
            # the midpoint is the float arb picks; recentre the predictor consistently
            hnow = float(b - a) / 2
            rv = None if k3 is None else list(2.5 * k3 * hnow ** 3)
            R = verify(wp, v, arbq(a), arbq(b), rfloor=(rfloor0 if first else 0.0), rvec=rv, prev_end=prev_end)
            if (not R["ok"]) and R["ratio"] < 50:
                R = verify(wp, v, arbq(a), arbq(b), rfloor=(rfloor0 if first else 0.0), rvec=[2.5 * x for x in R["Kabs"]], prev_end=prev_end)
            good = R["ok"] and R["stable"] and R["strike_ok"]
            if good and prev_end is not None and not inside(prev_end, R['base_lo'], R['U']):
                good = False; R['glue_fail'] = True
            if not good:
                print("fail a=%.6e da=%.3e ok=%s ratio=%.3g stable=%s strike=%s glue_fail=%s" % (float(a), float(b - a), R.get('ok'), R.get('ratio', -1), R.get('stable'), R.get('strike_ok'), R.get('glue_fail')), flush=True)
        except Exception as e:
            print("exception", repr(e), flush=True)
        if good:
            dg = R['dw'][M - 1] if 'dw' in R else None
            rec = dict(a=str(a), b=str(b), w=float(b - a),
                       W=[[float(x.lower()), float(x.upper())] for x in R['W']],
                       gamma=[float((R['W'][M - 1]).lower()), float((R['W'][M - 1]).upper())],
                       q={k: [float(x.lower()), float(x.upper())] for k, x in R["q"].items()},
                       dgamma_da=[float(dg.lower()), float(dg.upper())] if dg is not None else None,
                       dq={k: ([float(R['dq_' + k].lower()), float(R['dq_' + k].upper())] if R.get('dq_' + k) is not None else None)
                           for k in ("q_plus", "q_minus")},
                       ratio=R['ratio'], rho=R['rho'],
                       end_lo=[exact(x) for x in R['end_lo']], end_hi=[exact(x) for x in R['end_hi']],
                       base_lo=[exact(x) for x in R['base_lo']], base_hi=[exact(x) for x in R['base_hi']],
                       U=[float(x.rad()) for x in R['U']],
                       endw=max(float(x.rad()) for x in R['end_hi']),
                       sec=round(time.time() - t0, 2))
            f.write(json.dumps(rec) + "\n"); f.flush()
            prev_end = R['end_hi']
            k3 = np.array(R['Kabs']) / R['h'] ** 3
            a = b; first = False
            # Newton-corrected centre and slope at the midpoint just used
            vprev, aprev = v, acur
            w, v, acur = R['wnew'], R['v'], R['a_mid']
            da = Fraction(int(da * Fraction(28, 25) * 10 ** 18), 10 ** 18); nfail = 0
        else:
            da = Fraction(int(da * Fraction(3, 4) * 10 ** 18) + 1, 10 ** 18); nfail += 1
            if nfail > 40:
                f.write(json.dumps(dict(stop_at=str(a), info={k: str(R.get(k)) for k in ('ok', 'stable', 'strike_ok', 'ratio', 'glue_fail')})) + "\n")
                f.close(); return
    f.write(json.dumps(dict(done=str(end))) + "\n"); f.close()


if __name__ == "__main__":
    prec = int(sys.argv[5]) if len(sys.argv) > 5 else 64
    if prec > 64:
        ctx.prec = prec; pw2.N = 20; pw2.HSTEP = arb(1) / 16
    run(sys.argv[1], sys.argv[2], sys.argv[3], list(np.load(sys.argv[4])),
        rfloor0=float(sys.argv[6]) if len(sys.argv) > 6 else 0.0)
