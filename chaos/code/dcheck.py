# -*- coding: utf-8 -*-
"""Domain check.  D = union of closed grid cells (side 2^-14 in (theta, thetadot)) meeting the hull of some
boundary/middle piece of steps 0..K-1, plus all cells enclosed by them (so that the complement of D is connected).
On every cell (all slopes of the slab): heelstrike conventions (strong check) and q > 0 (so the pre-impact map S
is a local diffeomorphism; with the boundary lemma for the reset J this gives the boundary inclusion of the paper).  Cells that fail are quartered (up to 3 times).
usage: python dcheck.py run.pkl outprefix"""
import sys, math, pickle, subprocess
from concurrent.futures import ThreadPoolExecutor
from collections import deque
import numpy as np
from hs7 import hull
WALK = "/home/user/chaos/v2/capd/walkcap_d"; NPROC = 4
S = 2.0 ** -14

def lo(x): return math.nextafter(float(x.lower()), -math.inf)
def hi(x): return math.nextafter(float(x.upper()), math.inf)

def run(lines):
    chunks = [lines[k::NPROC] for k in range(NPROC)]
    def work(ch):
        p = subprocess.run([WALK], input="\n".join(ch) + "\n", capture_output=True, text=True)
        return p.stdout.strip().split("\n") if p.stdout.strip() else []
    with ThreadPoolExecutor(NPROC) as ex: outs = list(ex.map(work, chunks))
    res = {}
    for o in outs:
        for l in o: res[l.split()[0]] = l
    return [res.get(l.split()[1], l.split()[1] + " FAIL missing") for l in lines]

def main():
    R = pickle.load(open(sys.argv[1], 'rb')); pref = sys.argv[2]
    K = R['des']['K']; glo, ghi = R['glo'], R['ghi']
    cells = set()
    for k in range(K):
        for p in R['steps'][k]:
            X, Y = hull(p)
            for i in range(math.floor(lo(X) / S), math.floor(hi(X) / S) + 1):
                for j in range(math.floor(lo(Y) / S), math.floor(hi(Y) / S) + 1):
                    cells.add((i, j))
    I = [c[0] for c in cells]; J = [c[1] for c in cells]
    i0, i1, j0, j1 = min(I) - 1, max(I) + 1, min(J) - 1, max(J) + 1
    # fill holes: empty cells not 4-connected to the frame belong to D
    seen = set(); dq = deque()
    for i in range(i0, i1 + 1):
        for j in (j0, j1): dq.append((i, j))
    for j in range(j0, j1 + 1):
        for i in (i0, i1): dq.append((i, j))
    while dq:
        c = dq.popleft()
        if c in seen or c in cells or not (i0 <= c[0] <= i1 and j0 <= c[1] <= j1): continue
        seen.add(c)
        i, j = c; dq.extend([(i + 1, j), (i - 1, j), (i, j + 1), (i, j - 1)])
    holes = [(i, j) for i in range(i0, i1 + 1) for j in range(j0, j1 + 1) if (i, j) not in cells and (i, j) not in seen]
    cells |= set(holes)
    print("cells", len(cells), "holes filled", len(holes), flush=True)
    todo = [((i + 0.5) * S, (j + 0.5) * S, S / 2, (i, j)) for (i, j) in sorted(cells)]
    qmin = 1e9; ok = True; level = 0; ndone = 0; boxes = []
    while todo and level <= 3:
        H = float.hex; lines = ["D c%d %s %s 3 0x0p+0 0x0p+0 %s 0x0p+0 0x0p+0 %s %s %s" % (n, H(cx), H(cy), H(h), H(h), H(glo), H(ghi)) for n, (cx, cy, h, tag) in enumerate(todo)]
        res = run(lines); nxt = []
        for (cx, cy, h, tag), l in zip(todo, res):
            f = l.split()
            if f[1] == 'OK' and float.fromhex(f[2]) > 0:
                qmin = min(qmin, float.fromhex(f[2])); ndone += 1; boxes.append((cx, cy, h, tag, l))
            else:
                if level == 3:
                    print("FAIL cell", tag, cx, cy, h, l, flush=True); ok = False
                for sx in (-0.5, 0.5):
                    for sy in (-0.5, 0.5): nxt.append((cx + sx * h, cy + sy * h, h / 2, tag))
        print("level", level, "checked", len(todo), "to subdivide", len(nxt) // 4, flush=True)
        todo = nxt; level += 1
    print("min q lower bound %.4g (exact %r = %s)" % (qmin, qmin, float.hex(qmin)))
    print("RESULT", "D VERIFIED" if ok and not todo else "D NOT VERIFIED", "cells", len(cells), "boxes ok", ndone)
    pickle.dump(dict(cells=sorted(cells), S=S, glo=glo, ghi=ghi, boxes=boxes), open(pref + '_D.pkl', 'wb'))

if __name__ == '__main__': main()
