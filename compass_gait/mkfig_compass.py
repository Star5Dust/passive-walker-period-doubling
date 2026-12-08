# Figure 1: certified branches (centres of the certified tubes) and the two period-doubling points.
import sys, json
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
sys.path.insert(0, '.')
import cgn
R = sys.argv[2] if len(sys.argv) > 2 else './'
def load(fs):
    iv = []
    for f in fs: iv += json.load(open(R + f))['intervals']
    return sorted(iv, key=lambda r: float(r['glo']))
A = load(['results/T1a.json', 'results/T1b.json']); D = load(['results/T2%s.json' % c for c in 'abcd'])
Q = json.load(open(R + 'results/gap/q1.json'))['intervals'] + json.load(open(R + 'results/gap/q2.json'))['intervals']
deg = 180 / np.pi
fig, ax = plt.subplots(figsize=(6.4, 4.0))
gA = [float(r['gm']) for r in A]; tA = [r['uc'][0] for r in A]
ax.plot(np.array(gA) * deg, tA, '-', color='#1f5fa8', lw=1.4, label='stable period one (Thm. A)')
gD = [float(r['gm']) for r in D]
ax.plot(np.array(gD) * deg, [r['uc'][0] for r in D], '-', color='#c0392b', lw=1.4, label='stable period two (Thms. D, E)')
ax.plot(np.array(gD) * deg, [r['uc'][32] for r in D], '-', color='#c0392b', lw=1.4)
gE = [float(r['Za'][63]) for r in Q]; aE = [float(r['am']) for r in Q]; mE = [float(r['Za'][0]) for r in Q]
gE += [0.076635631575613444]; mE += [-0.23193756929364333]; aE += [0.0]
o = np.argsort(gE); gE = np.array(gE)[o]; mE = np.array(mE)[o]; aE = np.array(aE)[o]
ax.plot(gE * deg, mE + aE, '-', color='#c0392b', lw=1.4); ax.plot(gE * deg, mE - aE, '-', color='#c0392b', lw=1.4)
# unstable period one beyond gamma1* (floating point, orientation only)
x = np.array([-0.23193756929364333, 0.36812298500020263, 0.04824035304277217]); gu, tu = [], []
for g in np.linspace(0.07663563157561344, 0.0857, 25):
    x, ier = cgn.fix(x, g)
    if ier == 1: gu.append(g); tu.append(x[0])
ax.plot(np.array(gu) * deg, tu, '--', color='0.45', lw=1.0, label='unstable period one (numerical)')
ax.plot([0.07663563157561344 * deg, 0.08576647013228774 * deg], [-0.23193756929364333, -0.2128004448683086], 'ko', ms=4)
ax.plot([0.08576647013228774 * deg], [-0.2532838122249425], 'ko', ms=4, label='period doublings (Thms. B, C)')
ax.set_xlabel(r'slope $\gamma$ (degrees)'); ax.set_ylabel(r'post-impact stance angle $\theta_s$ (rad)')
ax.legend(fontsize=8, loc='lower left', frameon=False)
ax.set_xlim(1.0, 5.05)
fig.tight_layout(); fig.savefig(sys.argv[1] if len(sys.argv) > 1 else 'fig_diagram.pdf')
# inset-free zoom figure
ax.set_xlim(4.3, 5.0); ax.set_ylim(-0.27, -0.20); fig.savefig('fig_zoom.pdf')
