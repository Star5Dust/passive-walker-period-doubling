# Bracket at gamma_2* for the unstable period-2 branch: Krawczyk on [1766937486e-11, 176693749e-10], rigorous
# d q_minus / d gamma < 0 along the branch, containment of the Theorem C point (first paper) in the uniqueness box Z,
# and the strong heelstrike check on Z for both steps.
import numpy as np
from fractions import Fraction
from flint import arb
import unst, strike_d as S
ga, gb = Fraction(1766937486, 10 ** 11), Fraction(176693749, 10 ** 10)
x, dx = unst.newton(2, list(np.load('u2_start_0.0176693749.npy')), float((ga + gb) / 2), 6)
rad = [1.3 * abs(dx[i]) * float(gb - ga) / 2 + 1e-13 for i in range(6)]
R = unst.verify(2, x, rad, unst.arbq(ga), unst.arbq(gb))
print('Krawczyk', R['ok'])
dq = unst.dq_dgamma(2, R)
print('d q_minus / d gamma along the branch on the bracket:', dq.str(8), ' negative:', (dq < 0) is True)
print('q_plus > 0:', (R['q']['q_plus'] > 0) is True, ' q_det > 0:', (R['q']['q_det'] > 0) is True)
Z = R['Z']
C = [('0.2578215053485591295774795', '-0.2486652543009207355647891', '4.056476279401866890645312'),
     ('0.2395417930446719381289841', '-0.2351768582897744906318340', '3.713778665382671306476376')]
pt = [arb(v, 5e-25) for s in C for v in s]
g2 = arb('0.0176693748624630153755456628688', 7e-32)
print('Theorem C point inside Z:', all(Z[i].contains(pt[i]) for i in range(6)),
      ' gamma_2* inside the bracket:', (g2 > unst.arbq(ga)) is True and (g2 < unst.arbq(gb)) is True)
G = unst.arbq(ga).union(unst.arbq(gb))
for k in range(2):
    X = [Z[3 * k + i] for i in range(3)]
    y0 = S.SC.pw_rig.init_state(X[0], X[1], False)
    _, steps = S.SC.pw_rig.integrate(y0, G, X[2], False, keep=True, hstep=arb(1) / 8)
    print('step', k, 'strong heelstrike check', S.steps_ok(steps, X[2])[0], flush=True)
