import json, glob, os, sys
# usage: python mkfig.py [outdir]   (run from the code directory with runs/ and runs5/ present)
OUT = sys.argv[1] if len(sys.argv) > 1 else '.'
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pw2
G1 = 0.015088437941119463; G2 = 0.017669374862463015
# Theorem A: verified period-one branch (subsample)
gA, tA = [], []
for f in sorted(glob.glob('runs/stable_*.jsonl')):
    for k, l in enumerate(open(f)):
        r = json.loads(l)
        if 'K' not in r or k % 40: continue
        from fractions import Fraction
        gA.append(float(Fraction(r['a']))); tA.append(0.5 * (r['K'][0][0] + r['K'][0][1]))
o = np.argsort(gA); gA = np.array(gA)[o]; tA = np.array(tA)[o]
# Theorem D: verified period-two branch
gD, t0, t1 = [], [], []
for f in sorted(glob.glob('runs5/c*.jsonl')):
    for k, l in enumerate(open(f)):
        r = json.loads(l)
        if 'W' not in r or k % 4: continue
        W = r['W']
        gD.append(0.5 * (W[6][0] + W[6][1])); t0.append(0.5 * (W[0][0] + W[0][1])); t1.append(0.5 * (W[3][0] + W[3][1]))
gD = np.array(gD); o = np.argsort(np.array(t0) - np.array(t1)); gD = gD[o]; t0 = np.array(t0)[o]; t1 = np.array(t1)[o]
gD = np.concatenate([[G1], gD]); t0 = np.concatenate([[0.2371658635915791], t0]); t1 = np.concatenate([[0.2371658635915791], t1])
# unstable period-one continuation (numerical only)
x = [0.2371658635915791, -0.2319270764240143, 3.9124092124804983]
gU, tU = [G1], [x[0]]
for g in np.linspace(G1, 0.0185, 26)[1:]:
    x, _, _ = pw2.newton_point(x, g, 4); gU.append(g); tU.append(x[0])
plt.rcParams.update({"font.size": 10})
fig, ax = plt.subplots(figsize=(6.0, 3.8))
ax.plot(gA, tA, ls="none", marker="o", ms=1.6, color="#1f4e79", label="period one, stable (Thm. A, sampled boxes)")
ax.plot(gU, tU, color="#1f4e79", lw=1.0, ls="--", label="period one, unstable (numerical)")
ax.plot(gD, t0, color="#b5462f", lw=1.6, label="period two, stable (Thm. D)")
ax.plot(gD, t1, color="#b5462f", lw=1.6)
ax.plot([G1], [0.2371658635915791], "ko", ms=4)
ax.plot([G2, G2], [0.2578215053485591, 0.2395417930446719], "ko", ms=4)
ax.annotate(r"$\gamma_1^*$ (Thm. B)", (G1, 0.2371658635915791), xytext=(-75, 12), textcoords="offset points", fontsize=9)
ax.annotate(r"$\gamma_2^*$ (Thm. C)", (G2, 0.2578215053485591), xytext=(-70, 6), textcoords="offset points", fontsize=9)
ax.set_xlabel(r"slope $\gamma$"); ax.set_ylabel(r"initial stance angle (rad)")
ax.set_xlim(0.0, 0.0185)
ax.legend(loc="lower right", fontsize=8, frameon=False)
fig.tight_layout(); fig.savefig(os.path.join(OUT, "fig_diagram.pdf")); fig.savefig(os.path.join(OUT, "fig_diagram.png"), dpi=150)
print(len(gA), len(gD), min(gA), max(gA))
