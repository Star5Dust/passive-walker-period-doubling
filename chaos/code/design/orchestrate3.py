# chain v3: multi-set designs (pickN), K in KS, prefer more sets
import subprocess, sys, os
hi = float(sys.argv[1]); stop = float(sys.argv[2]); NMIN = int(sys.argv[3]); rg = 2.0 ** -17; KS = [7]
def sh(cmd):
    r = subprocess.run(cmd, shell=True, capture_output=True, text=True); return r.stdout + r.stderr
def fch(des, g):
    out = sh("python fcheck.py %s %r" % (des, g)).strip().split("\n")[-1]
    try:
        t = eval(out.split(" ", 1)[1].replace("np.float64", ""))
        return t is not None and t[0] and t[1] > 2e-4 and t[3] > 2e-5, out
    except Exception: return False, out
while hi > stop:
    found = False
    for ns in (2, 1):
        gd = hi - rg * ns; name = "%.6f" % gd
        cands = []
        for K in KS:
            if not os.path.exists("z_%s_%d.npy" % (name, K)): sh("python zscan.py %s %d 0.2400 0.2625 4501" % (name, K))
            for l in sh("python pickN.py %s %d 8e-4" % (name, K)).split("\n"):
                if l.startswith("N="):
                    f = l.split(); n = int(f[0][2:]); m = float(f[1][2:])
                    if n >= NMIN: cands.append((round(__import__("math").log(n) / K, 3), m, -K, K, f[3:]))
        seen = set(); cands = [c for c in sorted(cands, reverse=True) if not (tuple(c[4]) in seen or seen.add(tuple(c[4])))]
        for ci, (hval, m, _, K, ivs) in enumerate(cands[:6]):
            n = len(ivs)
            des = "desM_%s_%d.json" % (name, ci)
            out = sh("GFIT=gfit_%s.npy python design7.py %s %d 0.001220703125 %s %s" % (name, name, K, des, " ".join(ivs)))
            if not os.path.exists(des): continue
            import json
            if len(json.load(open(des))['sets']) < NMIN: print("design", name, "lost sets", flush=True); continue
            v = sh("python valid.py %s" % des).strip()
            if v != "VALID": print("design", name, K, n, "invalid", flush=True); continue
            ok1, o1 = fch(des, hi); ok2, o2 = fch(des, hi - 2 * rg * ns)
            print("design", name, "K=%d N=%d m=%g" % (K, n, m), o1, o2, flush=True)
            if ok1 and ok2: found = True; break
        if found: break
    if not found: print("no design found below", hi, flush=True); break
    tag = "M%s_%d" % (name, ci)
    sh("./runslabs.sh %s %r %r %d %s" % (des, hi, rg, ns, tag))
    lines = [l for l in open("summary.txt") if l.startswith(tag + "_")]
    if len(lines) < ns or not all("ALL COVERINGS VERIFIED" in l and "D VERIFIED" in l for l in lines):
        print("slab failure under", tag, flush=True); break
    hi = hi - 2 * rg * ns
    print("verified down to %r" % hi, flush=True)
