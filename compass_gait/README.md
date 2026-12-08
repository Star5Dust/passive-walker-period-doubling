# First two period doublings of the passive compass-gait walker (third paper)

Code and verification logs for the paper

> Yuteng Yi, *The first two period doublings of the passive compass-gait walker: a computer-assisted proof* (in preparation).

Model: Goswami–Thuilot–Espiau compass gait, nondimensional (leg mass 1, leg length 1, g = 1), hip mass β = 2, leg centre of mass at mid-leg. This folder is self-contained (it does not import `../code/`). Requirements: Python 3, `python-flint==0.9.0`, `numpy` (and `scipy`, `matplotlib` for the floating-point helpers and the figure). Run all commands inside `compass_gait/`.

## Results and where they are verified

| Theorem (paper) | Statement (short) | Scripts | Logs / certificates |
|---|---|---|---|
| A | stable period-one gait for every γ ∈ [0.02, γ1*), one continuous branch | `sweept.py` (n = 1, 142 tubes), `endpiece.py 1 0.0766346`, `assemble.py`, `linkd.py` (`CG_N=1`), `tubecheck.py` | `results/T1a.*`, `results/T1b.*`, `results/endpiece_n1.json`, `results/endpiece1.log`, `results/gap/linka.*` |
| B | first period doubling γ1* ∈ 0.07663563157561344454037440 ± 4.5e-27, simple, transversal, c ∈ 1289.854943964831024 ± 8.6e-16 > 0 | `pdcert.py`, `pdcheck.py` | `results/pd_n1.json`, `results/pd1.log`, `results/chk1.log` |
| C | second period doubling γ2* ∈ 0.0857664701322877390193866 ± 6.4e-26, simple, transversal, c ∈ 6171.590587449662 ± 9.2e-13 > 0 | `pdcert.py`, `pdcheck.py` | `results/pd_n2.json`, `results/pd2.log`, `results/chk2.log` |
| D | stable genuine period-two gait for every γ ∈ [0.07691614695459016, γ2*), one continuous branch | `sweept.py` (n = 2, 207 tubes), `endpiece.py 2 0.08576637`, `assemble.py`, `p2distinct.py`, `linkd.py` (`CG_N=2`), `tubecheck.py` | `results/T2a–T2d.*`, `results/endpiece_n2.json`, `results/endpiece2.log`, `results/gap/linkd.*` |
| E | period-two branch out of γ1*, amplitude a ∈ (0, 0.0038], γ(a) strictly increasing, stable, linked to D | `desing.py 1.01e-5` (local box), `sweepq.py` (18 amplitude tubes, with `sweepz.py`), `gapcheck.py`, `linkd.py` (top link) | `results/gap/local_1.01e-5.json`, `results/gap/d_1.01e-5.log`, `results/gap/q1.*`, `results/gap/q2.*`, `results/gap/gapcheck_output.txt` |

Modules: `cgr.py` (validated Taylor integrator, single shooting), `cgm.py` (one shooting segment), `msn.py` (multiple shooting with 8 segments per step, monodromy), `tpoly.py`, `tputil.py` (truncated multivariate polynomials with ball coefficients), `sweep1.py` (Jury conditions), `sweep1m.py`, `sweepn.py` (heelstrike checks), `derive.py` (symbolic derivation of the equations of motion and impact law), `cgn.py` (floating point only), `p2start.py`, `ms1.py`.

Notes:

* `cgm_v1_coldstart.py` is the version of `cgm.py` before the cold-start fix (in a fresh process it created Taylor series at the default truncation order 10). It is kept for the record only; **do not use it**. All links in `results/gap/link*.json` were recomputed with the fixed `cgm.py`.
* `results/gap/q1.json` (top 5 amplitude tubes) was produced by `sweepq_v1.py`; its `verify` function is identical to that of `sweepq.py`, which only adds the `resume=` option and a different step-size control. `q2.json` continues from the last interval of `q1.json`.
* `tubecheck.py` verifies in ball arithmetic that each tube's evaluation box contained the tube cross-sections (the sweeps chose these boxes by a floating-point comparison).
* The stored predictor centres (`am`, `gm`, `W_mid`) are the binary64 values used in the computation; the checks read them with `float(...)`. Interval end points are exact decimals.

## Re-checking the archived certificates (minutes, light load)

```
python3 gapcheck.py results/gap/local_1.01e-5.json 0.07691614695459016 results/gap/q1.json results/gap/q2.json
python3 tubecheck.py slope results/T1a.json results/T1b.json
python3 tubecheck.py slope results/T2a.json results/T2b.json results/T2c.json results/T2d.json
python3 tubecheck.py amp results/gap/q1.json results/gap/q2.json
python3 assemble.py 0.02 0.0766346 results/T1a.json results/T1b.json
python3 assemble.py 0.07691614695459016 0.08576637 results/T2a.json results/T2b.json results/T2c.json results/T2d.json
python3 p2distinct.py results/T2a.json results/T2b.json results/T2c.json results/T2d.json
CG_RES=results CG_N=2 python3 linkd.py /tmp/d_end.json 1 end
CG_RES=results CG_N=2 python3 linkd.py /tmp/d_top.json 1 top
CG_RES=results CG_N=1 python3 linkd.py /tmp/a_end.json 1 end
CG_RES=results CG_N=2 python3 linkd.py /tmp/d_joints.json 1 test0,100,205     # any of the 206 joints, ~5 s each
CG_RES=results CG_N=1 python3 linkd.py /tmp/a_joints.json 1 test0,70,140     # any of the 141 joints
```

All links: `CG_RES=results CG_N=2 python3 linkd.py out.json 4` (about 7 minutes on 4 cores), and the same with `CG_N=1` (about 3 minutes).

`python3 mkfig_compass.py fig_diagram.pdf` draws Fig. 1 from the stored tubes.

## Full recomputation (hours)

The bifurcation points: `python3 pdcert.py 1 starts/w1.npy 128` and `python3 pdcert.py 2 starts/w2.npy 128` (defaults N = 30, step 1/32; they write `pd_n1.json`, `pd_n2.json`), then `pdcheck.py`. The slope sweeps use `sweept.py n glo ghi out.json w0 start.npy` with the start points in `starts/`; the amplitude sweep `sweepq.py 0.0038 1e-5 out.json starts/p2_gapstart.npy 0.07695563157561344 2e-4 p1`. `endpiece.py` reads `pd_n{n}.json` from the working directory (copy it from `results/`).
