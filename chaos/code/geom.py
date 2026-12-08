# -*- coding: utf-8 -*-
"""Exact (arb-enclosed) geometry of the curved-edge h-sets.
All defining functions are exact real functions given by formulas with double coefficients; arb only encloses them.
Set N (one h-set): leaves Ea(t)=pa(t-a) on [tBL,tTL]=[a-s,a+s], Eb(t)=pb(t-b) on [tBR,tTR]=[b-s,b+s] (s = sig),
faces U = G + oBL + (t-tBL)(oBR-oBL)/(tBR-tBL) on [tBL,tBR], L = G + oTL + (t-tTL)(oTR-oTL)/(tTR-tTL) on [tTL,tTR],
o.. = (leaf - G) at the corner.  Middle curve Mid = G + kA + (t-a)(kB-kA)/(b-a) on [a,b], kA = Ea(a)-G(a), kB = Eb(b)-G(b).
N = {tBL<=t<=tTR, lo(t)<=y<=hi(t)}, lo = Ea (t<=tTL) / L (t>=tTL), hi = U (t<=tBR) / Eb (t>=tBR).
"""
from flint import arb, ctx
ctx.prec = 128

class Poly:
    """p(t) = sum_k coef[k] (t - shift)^(n-k)  (doubles, exact).  Stored re-centred at t0 (Taylor coefficients as
    balls, by exact synthetic division) so that interval evaluation near t0 does not blow up."""
    def __init__(self, coef, shift=0.0, t0=None):
        c = [arb(x) for x in coef]                   # highest degree first, in u = t - shift
        if t0 is None: t0 = shift
        h = arb(t0) - arb(shift)                     # re-centre: u = (t - t0) + h
        n = len(c) - 1; d = []
        cur = c[:]
        for k in range(n + 1):                       # repeated synthetic division by (u - h)
            acc = []; v = arb(0)
            for a in cur:
                v = v * h + a; acc.append(v)
            d.append(acc[-1]); cur = acc[:-1]
        # d[k] = k-th Taylor coefficient at u = h, lowest first
        self.t0 = arb(t0)
        self.c = list(reversed(d))
        self.c1 = [self.c[i] * (n - i) for i in range(n)] or [arb(0)]
        self.c2 = [self.c1[i] * (n - 1 - i) for i in range(n - 1)] or [arb(0)]
    @staticmethod
    def _h(c, x):
        v = arb(0)
        for a in c: v = v * x + a
        return v
    def v(self, t): return self._h(self.c, t - self.t0)
    def d1(self, t): return self._h(self.c1, t - self.t0)
    def d2(self, t): return self._h(self.c2, t - self.t0)

class GPlusLin:
    """G(t) + o0 + (t - t0) k"""
    def __init__(self, G, o0, t0, k): self.G, self.o0, self.t0, self.k = G, o0, arb(t0), k
    def v(self, t): return self.G.v(t) + self.o0 + (t - self.t0) * self.k
    def d1(self, t): return self.G.d1(t) + self.k
    def d2(self, t): return self.G.d2(t)

class Scaled:
    """s * f  (s = +1 or -1)"""
    def __init__(self, f, s): self.f, self.s = f, s
    def v(self, t): return self.f.v(t) * self.s
    def d1(self, t): return self.f.d1(t) * self.s
    def d2(self, t): return self.f.d2(t) * self.s

class HSet:
    """All internal functions (G, Ea, Eb, U, L, Mid) are in the chart y' = sgn * y, in which the set has the standard
    orientation (leaf slope < slope of G).  sgn = -1 ('flip') is used where the stable leaves are steeper than G.
    Leaf half-widths may differ: sa (leaf through a), sb (leaf through b); default both = sig.
    real(name) gives the curve in the true coordinates."""
    def __init__(self, G, spec):
        a, b = spec['lo'], spec['hi']
        sa = spec.get('sa', spec.get('sig')); sb = spec.get('sb', spec.get('sig'))
        self.sgn = -1 if spec.get('flip') else 1
        self.a, self.b, self.sa, self.sb = a, b, sa, sb
        self.tBL, self.tTL, self.tBR, self.tTR = a - sa, a + sa, b - sb, b + sb
        for x, y in ((self.tBL, arb(a) - sa), (self.tTL, arb(a) + sa), (self.tBR, arb(b) - sb), (self.tTR, arb(b) + sb)):
            assert (arb(x) - y) == 0, "corner not exact"
        G = Scaled(G, self.sgn) if self.sgn < 0 else G
        self.G = G
        self.Ea = Poly(spec['ea']['p'], a); self.Eb = Poly(spec['eb']['p'], b)
        if self.sgn < 0: self.Ea = Scaled(self.Ea, -1); self.Eb = Scaled(self.Eb, -1)
        A = lambda x: arb(x)
        oBL = self.Ea.v(A(self.tBL)) - G.v(A(self.tBL)); oBR = self.Eb.v(A(self.tBR)) - G.v(A(self.tBR))
        oTL = self.Ea.v(A(self.tTL)) - G.v(A(self.tTL)); oTR = self.Eb.v(A(self.tTR)) - G.v(A(self.tTR))
        self.U = GPlusLin(G, oBL, self.tBL, (oBR - oBL) / (A(self.tBR) - A(self.tBL)))
        self.L = GPlusLin(G, oTL, self.tTL, (oTR - oTL) / (A(self.tTR) - A(self.tTL)))
        kA = self.Ea.v(A(a)) - G.v(A(a)); kB = self.Eb.v(A(b)) - G.v(A(b))
        self.Mid = GPlusLin(G, kA, a, (kB - kA) / (A(b) - A(a)))
        self.oc = dict(BL=oBL, BR=oBR, TL=oTL, TR=oTR)
    def curves(self):
        """curves in the true coordinates"""
        R = (lambda f: Scaled(f, -1)) if self.sgn < 0 else (lambda f: f)
        return dict(Ea=(R(self.Ea), self.tBL, self.tTL), Eb=(R(self.Eb), self.tBR, self.tTR),
                    U=(R(self.U), self.tBL, self.tBR), L=(R(self.L), self.tTL, self.tTR), Mid=(R(self.Mid), self.a, self.b))

def ball(t0, t1):
    return arb(t0).union(arb(t1))

def positive_on(f, t0, t1, n=64):
    """f(t) > 0 for all t in [t0,t1] (subdivision + mean value); f returns (value(T), deriv(T))"""
    worst = None
    for j in range(n):
        u0 = t0 + (t1 - t0) * j / n; u1 = t0 + (t1 - t0) * (j + 1) / n
        if j == 0: u0 = t0
        if j == n - 1: u1 = t1
        T = ball(u0, u1); m = arb((u0 + u1) / 2)
        v = f(m)[0] + f(T)[1] * (T - m)
        lo = v.lower()
        worst = lo if worst is None or lo < worst else worst
        if not v > 0: return False, float(lo)
    return True, float(worst)

def positive_box(g, t0, t1, n=64):
    """g(T) > 0 for every closed subinterval T of a uniform n-split of [t0,t1] (direct interval evaluation;
    used for derivative sign checks, audit fix 2026-12-08: the old code only sampled g at midpoints)"""
    worst = None
    for j in range(n):
        u0 = t0 + (t1 - t0) * j / n; u1 = t0 + (t1 - t0) * (j + 1) / n
        if j == 0: u0 = t0
        if j == n - 1: u1 = t1
        v = g(ball(u0, u1)); lo = v.lower()
        worst = lo if worst is None or lo < worst else worst
        if not v > 0: return False, float(lo)
    return True, float(worst)

def pos_zero_end(fv, fd, t0, t1, zero_at):
    """f > 0 on [t0,t1] except f = 0 at the endpoint zero_at ('lo' or 'hi'): f' of the right sign on a short end
    segment [.. delta], value check on the rest.  fv, fd: callables of an arb ball."""
    L = t1 - t0
    for k in range(0, 12):
        dl = L / 2 ** k
        if zero_at == 'lo':
            okd, md = positive_box(fd, t0, t0 + dl, n=256)
            if not okd: continue
            if k == 0: return True, md
            okv, mv = positive_on(lambda T: (fv(T), fd(T)), t0 + dl, t1, n=256)
        else:
            okd, md = positive_box(lambda T: -fd(T), t1 - dl, t1, n=256)
            if not okd: continue
            if k == 0: return True, md
            okv, mv = positive_on(lambda T: (fv(T), fd(T)), t0, t1 - dl, n=256)
        if okv: return True, min(md, mv)
    return False, -1.0

def validity(H):
    """Jordan/chart validity of one h-set (in its chart y' = sgn*y). Returns list of (name, ok, margin).
    N = {tBL<=t<=tTR, lo<=y'<=hi}, lo = Ea (t<=tTL) / L (t>=tTL), hi = U (t<=tBR) / Eb (t>=tBR)."""
    r = []
    assert H.tBL < H.a < H.tTL and H.tBR < H.b < H.tTR and H.a < H.b and H.tBL < H.tBR and H.tTL < H.tTR, "design ordering assumed"
    D = lambda f, g: (lambda T: f.v(T) - g.v(T), lambda T: f.d1(T) - g.d1(T))
    def pos(name, f, g, t0, t1):
        fv, fd = D(f, g); r.append((name,) + positive_on(lambda T: (fv(T), fd(T)), t0, t1))
    def pz(name, f, g, t0, t1, end):
        fv, fd = D(f, g); r.append((name,) + pos_zero_end(fv, fd, t0, t1, end))
    # hi - lo > 0 on (tBL, tTR)
    if H.tBR <= H.tTL:
        pz('U-Ea>0 on (tBL,tBR]', H.U, H.Ea, H.tBL, H.tBR, 'lo')
        pos('Eb-Ea>0 on [tBR,tTL]', H.Eb, H.Ea, H.tBR, H.tTL)
        pz('Eb-L>0 on [tTL,tTR)', H.Eb, H.L, H.tTL, H.tTR, 'hi')
    else:
        pz('U-Ea>0 on (tBL,tTL]', H.U, H.Ea, H.tBL, H.tTL, 'lo')
        pos('U-L>0 on [tTL,tBR]', H.U, H.L, H.tTL, H.tBR)
        pz('Eb-L>0 on [tBR,tTR)', H.Eb, H.L, H.tBR, H.tTR, 'hi')
    # middle curve inside N, from Ea (at a) to Eb (at b); Mid(a)=Ea(a), Mid(b)=Eb(b) by construction
    if H.b <= H.tTL:
        pz('Mid-Ea>0 on (a,b]', H.Mid, H.Ea, H.a, H.b, 'lo')
    else:
        pz('Mid-Ea>0 on (a,tTL]', H.Mid, H.Ea, H.a, H.tTL, 'lo')
        pos('Mid-L>0 on [tTL,b]', H.Mid, H.L, H.tTL, H.b)
    if H.a >= H.tBR:
        pz('Eb-Mid>0 on [a,b)', H.Eb, H.Mid, H.a, H.b, 'hi')
    else:
        pos('U-Mid>0 on [a,tBR]', H.U, H.Mid, H.a, H.tBR)
        pz('Eb-Mid>0 on [tBR,b)', H.Eb, H.Mid, H.tBR, H.b, 'hi')
    return r

def disjoint(H0, H1):
    """N0 lies strictly below Ea of N1 on the theta-overlap, and N1 starts right of N0's start: N0 subset S_l(N1)."""
    if H0.tTR < H1.tBL: return True, 0.0           # disjoint theta-ranges
    if H0.sgn != 1 or H1.sgn != 1: return False, -1.0
    assert H0.tBL < H1.tBL and H0.tTR < H1.tTL and H0.tBR < H1.tBL
    # on [tBL1, tTR0]: hi0 = Eb0 (since tBR0 < tBL1), lo1 = Ea1 (tTR0 < tTL1); need Ea1 - Eb0 > 0
    # (audit fix: equality tBL1 == tTR0 is no longer accepted without comparing the two curves at that point)
    return positive_on(lambda T: (H1.Ea.v(T) - H0.Eb.v(T), H1.Ea.d1(T) - H0.Eb.d1(T)), H1.tBL, H0.tTR)
