# Chaotic gaits for an interval of slopes in the simplest passive walker

Code, designs and verification logs for the paper

> Yuteng Yi, *Chaotic gaits for an interval of slopes in the simplest passive walker: a computer-assisted proof* (submitted).

The model is the simplest walking model of Garcia, Chatterjee, Ruina and Coleman (1998). Validated integration uses the CAPD library (version 6.1, commit `37057e5899bccaa6cd5701057b7e6ea5e232ef8b`, filib++ interval type `native_directed`); geometric checks use Arb ball arithmetic through `python-flint`. See `build_info.txt` for compiler flags and checksums.

## Results

| Theorem | Statement | Slabs | Logs |
|---|---|---|---|
| 1 | for every γ ∈ [1217·2⁻¹⁶, 1301·2⁻¹⁶] ≈ [0.018570, 0.019852], P⁴ has two disjoint mutually covering h-sets, so h_top(P) ≥ (log 2)/4 | `T4_1217` … `T4_1300` (slab k is [k, k+1]·2⁻¹⁶) | `runs/V2_T4_<k>.log`, `runs/V2_T4_<k>_D.out` |
| 2 | for every γ ∈ [a, c], P⁷ has four mutually covering h-sets, and five for γ ∈ [b, c]; a = 5445041065490907·2⁻⁵⁸, b = 5471429344557531·2⁻⁵⁸, c = 5476926902696411·2⁻⁵⁸ | `M0.018899_0_0`, `M0.018922_0_1`, `M0.018922_0_0`, `M0.018945_0_0`, `M0.018968_0_1`, `M0.018968_0_0` (four sets); `N5b_1`, `N5b_0`, `N5a_0` (five sets) | `runs/V2_<label>.log`, `runs/V2_<label>_D.out` |

Each `.log` ends with `RESULT ALL COVERINGS VERIFIED`. Each `_D.out` ends with `RESULT D VERIFIED` and prints the exact lower bound for q in hexadecimal. `runs/summary_v2.txt` collects the numbers of Table 2 of the paper; it is produced by `code/summarize_v2.py`.

## What is in this folder

| Path | Content |
|---|---|
| `code/capd/walkcap.cpp` | one-step enclosure: C² Poincaré map (CAPD), second-order Taylor model with Hessian, heelstrike check. Numbers are read and written as C99 hexadecimal literals, which is exact under every rounding mode |
| `code/capd/walkcap_d.cpp` | the same, plus the D mode: heelstrike check and an enclosure of q on grid cells |
| `code/hs7.py` | driver: boundary and middle-curve pieces, propagation over K steps, splitting with exact rational certificates, the covering checks (E) and (F) |
| `code/geom.py` | h-set geometry, validity (4) and disjointness, using Arb |
| `code/dcheck.py` | domain D (cells of side 2⁻¹⁴, holes filled), heelstrike check and q > 0 on every cell |
| `code/recheck_geom.py` | re-runs validity and disjointness on the stored design of a slab |
| `code/fnum.py` | floating-point stride map, used only for designs and simulations |
| `code/prep.py`, `code/runall.sh`, `code/jobs.txt` | the exact commands of the final run of all 93 slabs |
| `code/design/` | heuristic design tools: layer curve, exit edges, slope continuation. They are not needed to check the proof |
| `designs/<label>.json` | the exact design used for each slab. Polynomials are inline; for Theorem 2 the attractor fit is stored as `gfit_p` together with the sha256 of its source file |
| `runs/` | logs of the final run; `v2_D_boxes.zip` holds the per-cell results of the D checks; `v2_pieces_part{1,2,3}.zip` hold the stored pieces of every step of every slab (Python pickles) |
| `simulations/` | floating-point simulations, not rigorous: bifurcation diagram (`bif.py`), initial conditions sampled at many slopes (`multiic.py`), continuation of long-lived orbits (`survivors.py`, `survivors_ctrl.py`, `survivors_summary.txt`), walking lifetimes (`lifetime.py`), and the figure scripts |

## Reproducing

1. Build CAPD 6.1 from `github.com/CAPDGroup/CAPD` at the commit above (cmake, then make). Compile with `g++ $(capd-config --cflags) walkcap.cpp -o walkcap $(capd-config --libs)`, and build `walkcap_d` the same way.
2. Install Python ≥ 3.10, `numpy` and `python-flint`. Then set the paths `WALKCAP` in `hs7.py` and `WALK` in `dcheck.py` to your binaries.
3. For one slab, with the arguments taken from `code/jobs.txt`, run:
   ```
   python3 hs7.py ../designs/<label>.json <g0> <rg> <smax> <smaxg> runs/V2_<label>
   python3 dcheck.py runs/V2_<label>.pkl runs/V2_<label>
   ```
   One slab of Theorem 1 takes 1–5 minutes on four cores; one slab of Theorem 2 takes 6–12 minutes.

`code/capd/soundtest.py` is a sanity test that compares one-step enclosures with floating-point strides. It is not part of the proof.
