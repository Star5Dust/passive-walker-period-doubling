# Local period-8 branch around gamma_4*: Krawczyk on a slope bracket at 192 bits, Jury enclosures and a rigorous
# enclosure of d q_minus / d gamma along the branch (direction of the crossing at gamma_4*).
import numpy as np
from fractions import Fraction
from flint import arb
import crit, unst, orbit
crit.setprec(192, 26, 8)
g4 = Fraction(18264811850481625817, 10 ** 21)
ga, gb = g4 - Fraction(1, 10 ** 12), g4 + Fraction(1, 10 ** 12)
z = list(np.load('p8_crit.npy'))
x, dx = unst.newton(8, z, float(g4), 3)
rad = [1.3 * abs(dx[i]) * 1e-12 + 1e-20 for i in range(24)]
R = unst.verify(8, x, rad, unst.arbq(ga), unst.arbq(gb))
print('bracket [g4* - 1e-12, g4* + 1e-12] Krawczyk', R['ok'], flush=True)
if R['ok']:
    print('q_minus', R['q']['q_minus'].str(6), ' q_plus', R['q']['q_plus'].str(6), ' q_det', R['q']['q_det'].str(6))
    dq = unst.dq_dgamma(8, R)
    print('d q_minus / d gamma along the branch', dq.str(8) if dq is not None else None)
