# -*- coding: utf-8 -*-
"""Taylor polynomials (degree D) of the stride map Psi at the two strides of the period-2 gait at the second
period-doubling point gamma_2* (Theorem C), for the period-4 branch near gamma_2*.
   stride 0 of the period-4 numbering = stride 1 of the period-2 gait of Theorem C (theta ~ 0.2395),
   stride 1 of the period-4 numbering = stride 0 of the period-2 gait (theta ~ 0.2578).
 mode 'point': base point = floating centre;  mode 'box': base point = centre +- 1.25*a1*|d_k| (and gamma +- rg).
Usage: python3 mkpoly4.py point K D out.json        python3 mkpoly4.py box K D out.json a1 rg"""
import sys, time
from flint import arb
import psipoly as PP
from mkpoly import save, load

G0 = 0.017669374862463015
M0 = [[0.23954179304467194, -0.23517685828977449, 3.7137786653826713],
      [0.25782150534855913, -0.24866525430092074, 4.0564762794018669]]
DH = [[1.0, -0.68249615, 21.51952699],
      [-0.22216657, 0.30256469, 5.08493451]]

if __name__ == "__main__":
    mode, K, D, fn = sys.argv[1], int(sys.argv[2]), int(sys.argv[3]), sys.argv[4]
    t0 = time.time()
    m = M0[K]
    if mode == 'point':
        P = PP.psi_poly(arb(m[0]), arb(m[1]), arb(m[2]), arb(G0), D=D)
        meta = dict(mode=mode, D=D, K=K)
    else:
        a1 = float(sys.argv[5]); rg = float(sys.argv[6])
        rad = [1.25 * a1 * abs(DH[K][i]) + 1e-6 for i in range(3)]
        P = PP.psi_poly(arb(m[0], rad[0]), arb(m[1], rad[1]), arb(m[2], rad[2]), arb(G0, rg), D=D)
        meta = dict(mode=mode, D=D, K=K, a1=a1, rad=rad, rg=rg)
    save(P, fn, meta)
    print(mode, K, D, "sec", time.time() - t0)
