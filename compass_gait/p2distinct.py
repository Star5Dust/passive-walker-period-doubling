# Check that in every period-2 interval the two stride boxes are disjoint (genuine period 2, not period 1).
import sys, json
from flint import arb
bad = 0; tot = 0; minsep = 1e9
for f in sys.argv[1:]:
    for r in json.load(open(f))['intervals']:
        K = [arb(s) for s in r['K']]          # stride0 (ts,ws,wn,T), stride1 (ts,ws,wn,T)
        tot += 1
        sep = max(float((K[i] - K[4 + i]).abs_lower()) for i in range(3))
        minsep = min(minsep, sep)
        if not any((K[i] - K[4 + i]).contains(0) is False for i in range(3)):
            bad += 1
print('intervals', tot, 'not separated', bad, 'min separation', minsep)
