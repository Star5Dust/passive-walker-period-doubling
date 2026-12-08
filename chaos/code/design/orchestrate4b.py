# chain for thin-layer P^4 two-set designs: design at slab boundary k*2^-16 covers slabs k-1 and k
# single-slab variant: design at the centre (k+1/2)*2^-16 of slab k; usage: orchestrate4b.py kstart kstop prev_tl.json
import subprocess, sys, os, json
k = int(sys.argv[1]); kstop = int(sys.argv[2]); prev = sys.argv[3]; S = 2.0 ** -16; rg = S / 2
M = os.environ.get('M4', '1e-3'); W = os.environ.get('W4', '6e-5')
step = -1 if kstop < k else 1
def sh(cmd):
    r = subprocess.run(cmd, shell=True, capture_output=True, text=True); return r.stdout + r.stderr
def fch(des, g):
    out = sh("python fcheck4.py %s %r" % (des, g)).strip().split("\n")[-1]
    try:
        t = eval(out.split(" ", 1)[1].replace("np.float64", ""))
        return t is not None and t[0] and t[1] > float(os.environ.get('EX4','3e-4')) and t[2] > float(os.environ.get('FC4','1.5e-5')) and t[3] > float(os.environ.get('FC4','1.5e-5')), out
    except Exception: return False, out
while (k >= kstop) if step < 0 else (k <= kstop):
    gd = (k + 0.5) * S; tl = "tl_%dh" % k; des = "desT4_%dh.json" % k
    o = sh("python tl2.py %r %s %s" % (gd, prev, tl)); print(o.strip().split("\n")[-1], flush=True)
    if not os.path.exists(tl + ".json"): print("tl failed", o[-500:], flush=True); break
    if os.path.exists(des): os.remove(des)
    o = sh("python design4.py %s.json %s %s %s" % (tl, M, W, des))
    if not os.path.exists(des): print("design failed at", k, o[-800:], flush=True); break
    print("\n".join(o.strip().split("\n")[1:]), flush=True)
    v = sh("python valid.py %s" % des).strip().split("\n")[-1]
    ok1, o1 = fch(des, k * S); ok2, o2 = fch(des, (k + 1) * S)
    print("design", k, v, o1, "|", o2, flush=True)
    if v != "VALID" or not (ok1 and ok2): print("design rejected at", k, flush=True); break
    allok = True
    for kk in (k,):
        tag = "T4_%d" % kk; c = (kk + 0.5) * S
        if os.path.exists("summary4.txt") and any(l.startswith(tag + " ") and "ALL COVERINGS VERIFIED" in l and "RESULT D VERIFIED" in l for l in open("summary4.txt")):
            print("skip", tag, "(already verified)", flush=True); continue
        assert c - rg == kk * S and c + rg == (kk + 1) * S
        sh("python hs7.py %s %r %r 4e-5 4e-5 %s > %s.out 2>&1" % (des, c, rg, tag, tag))
        sh("python dcheck.py %s.pkl %s > %s_D.out 2>&1" % (tag, tag, tag))
        line = "%s slab [%r, %r] des=%s %s | %s | %s" % (tag, kk * S, (kk + 1) * S, des, sh("grep RESULT %s.log" % tag).strip(),
               sh("grep RESULT %s_D.out" % tag).strip(), sh("grep margins %s.log" % tag).strip())
        open("summary4.txt", "a").write(line + "\n"); print(line, flush=True)
        if "ALL COVERINGS VERIFIED" not in line or "D VERIFIED" not in line or "D NOT" in line: allok = False
    if not allok: print("slab failure at design", k, flush=True); break
    prev = tl + ".json"; k += step
