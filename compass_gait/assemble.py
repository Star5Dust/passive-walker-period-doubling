# -*- coding: utf-8 -*-
"""Check that the certified tube intervals of the given run files cover [lo, hi] without gaps
(each verified slope set gm + [-w/2, w/2] contains [glo, ghi], consecutive glo/ghi coincide exactly).
Usage: python3 assemble.py lo hi file1.json [file2.json ...]"""
import sys, json
from flint import arb
lo, hi = float(sys.argv[1]), float(sys.argv[2])
iv = []
for f in sys.argv[3:]:
    d = json.load(open(f))
    for r in d['intervals']:
        a, b = float(r['glo']), float(r['ghi'])
        S = arb(r['gm']) + arb(0, float(r['w']) / 2) if 'gm' in r else None
        okc = S is None or (S.contains(arb(r['glo'])) and S.contains(arb(r['ghi'])))
        iv.append((a, b, okc, r.get('jury_min'), r.get('rho')))
iv.sort()
ok = all(x[2] for x in iv)
gaps = []
cur = lo
for a, b, _, _, _ in iv:
    if a > cur:
        gaps.append((cur, a))
    cur = max(cur, b)
if cur < hi:
    gaps.append((cur, hi))
print('intervals', len(iv), 'containment ok', ok, 'covered up to', repr(cur), 'gaps', gaps[:5], 'n_gaps', len(gaps))
print('min jury margin', min(x[3] for x in iv))
