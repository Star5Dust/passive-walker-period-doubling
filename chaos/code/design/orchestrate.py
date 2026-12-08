# chain: design at the centre of the next 4 slabs below `hi`, float pre-check, rigorous slabs; repeat
import subprocess, sys, json, math
hi = float(sys.argv[1]); stop = float(sys.argv[2]); rg = 2.0 ** -17; NS = 4
def sh(cmd):
    r = subprocess.run(cmd, shell=True, capture_output=True, text=True); return r.stdout + r.stderr
def fch(des, g):
    out = sh("python fcheck.py %s %r" % (des, g)).strip().split("\n")[-1]
    try:
        t = eval(out.split(" ", 1)[1].replace("np.float64", ""))
        return t is not None and t[0] and t[1] > 2e-4, out
    except Exception: return False, out
while hi > stop:
    for ns in (NS, 2, 1):
        gd = hi - rg * ns; name = "%.6f" % gd
        sh("python zscan.py %s 7 0.2500 0.2600 2001" % name)
        pk = sh("python pick.py %s 7 3e-3" % name).strip().split("\n")
        if "ok=True" not in pk[-2]: print("pick failed", name, pk, flush=True); continue
        ivs = pk[-1].split()
        des = "desX_%s.json" % name
        sh("GFIT=gfit_%s.npy python design7.py %s 7 0.001220703125 %s %s %s" % (name, name, des, ivs[0], ivs[1]))
        ok1, o1 = fch(des, hi); ok2, o2 = fch(des, hi - 2 * rg * ns)
        print("design", name, ivs, o1, o2, flush=True)
        if ok1 and ok2: break
    else:
        print("no design found below", hi, flush=True); break
    tag = "X%s" % name
    print(sh("./runslabs.sh %s %r %r %d %s" % (des, hi, rg, ns, tag)), flush=True)
    lines = [l for l in open("summary.txt") if l.startswith(tag + "_")]
    if len(lines) < ns or not all("ALL COVERINGS VERIFIED" in l and "D VERIFIED" in l for l in lines):
        print("slab failure under", tag, flush=True); break
    hi = hi - 2 * rg * ns
    print("verified down to %r" % hi, flush=True)
