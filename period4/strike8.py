# Strong heelstrike check (Lemma 2) for the eight critical strides at gamma_4* (boxes of radius 1e-25 around the
# printed 30-digit centres, which contain the certified enclosures of radius < 1e-30).
import json, numpy as np
from fractions import Fraction
from flint import arb
import strike_d as S
def chk(X, g):
    y0 = S.SC.pw_rig.init_state(X[0], X[1], False)
    _, steps = S.SC.pw_rig.integrate(y0, g, X[2], False, keep=True, hstep=arb(1) / 8)
    return S.steps_ok(steps, X[2])
# gamma_4* strides (centres and radii from crit8_hp_output.txt, widened to 1e-25)
st = [l for l in open('runs/crit8_hp_output.txt') if l.startswith('stride')]
g4 = arb('0.01826481185048162581741305785228502086766') + arb(0, 1e-40)
for l in st:
    p = l.split()
    def ball(tok): return arb(tok.strip('['), 1e-25)
    th = ball(p[3]); thd = ball(p[7]); T = ball(p[11])
    print('gamma_4* stride', p[1], 'strong heelstrike check', chk([th, thd, T], g4)[0], flush=True)
