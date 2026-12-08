# chain v2: designs from the best branch pair of Z_K, K in KS
import subprocess, sys
hi = float(sys.argv[1]); stop = float(sys.argv[2]); rg = 2.0 ** -17; KS = [7, 8, 9]
def sh(cmd):
    r = subprocess.run(cmd, shell=True, capture_output=True, text=True); return r.stdout + r.stderr
def fch(des, g):
    out = sh("python fcheck.py %s %r" % (des, g)).strip().split("\n")[-1]
    try:
        t = eval(out.split(" ", 1)[1].replace("np.float64", ""))
        return t is not None and t[0] and t[1] > 2e-4, out
    except Exception: return False, out
while hi > stop:
    found = False
    for ns in (4, 2, 1):
        gd = hi - rg * ns; name = "%.6f" % gd
        import os
        for K in KS:
            if not os.path.exists("z_%s_%d.npy" % (name, K)): sh("python zscan.py %s %d 0.2490 0.2610 2401" % (name, K))
        pk = [l for l in sh("python pick2.py %s %s" % (name, ",".join(map(str, KS)))).split("\n") if l.startswith("CAND")]
        if not pk: print("pick failed", name, flush=True); continue
        for ci, cl in enumerate(pk):
            _, K, i0, i1 = cl.split()[:4]
            des = "desY_%s_%d.json" % (name, ci)
            sh("GFIT=gfit_%s.npy python design7.py %s %s 0.001220703125 %s %s %s" % (name, name, K, des, i0, i1))
            v = sh("python valid.py %s" % des).strip()
            if v != "VALID": print("design", name, cl, "geometry invalid", v[-120:], flush=True); continue
            ok1, o1 = fch(des, hi); ok2, o2 = fch(des, hi - 2 * rg * ns)
            print("design", name, cl, o1, o2, flush=True)
            if ok1 and ok2: found = True; break
        if found: break
    if not found: print("no design found below", hi, flush=True); break
    tag = "Y%s_%d" % (name, ci)
    print(sh("./runslabs.sh %s %r %r %d %s" % (des, hi, rg, ns, tag)), flush=True)
    lines = [l for l in open("summary.txt") if l.startswith(tag + "_")]
    if len(lines) < ns or not all("ALL COVERINGS VERIFIED" in l and "D VERIFIED" in l for l in lines):
        print("slab failure under", tag, flush=True); break
    hi = hi - 2 * rg * ns
    print("verified down to %r" % hi, flush=True)
