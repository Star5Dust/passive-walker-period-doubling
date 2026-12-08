# Computer-assisted proof of the first two period doublings in the simplest passive walker

Code and verification logs for the paper

> Yuteng Yi, *A computer-assisted proof of the first two period doublings in the simplest passive walker* (submitted).

The model is the simplest walking model of Garcia, Chatterjee, Ruina and Coleman (1998), with the slope γ as its only parameter. All proofs use ball arithmetic (Arb, through `python-flint`) and rigorous Taylor integration with a priori enclosures and Lagrange remainders. Floating-point code is used only to produce approximate centres; it does not enter the proofs.

**Second paper.** The folder [`period4/`](period4/) contains the code and logs for the third period doubling, the stable period-four gait and the short-period solution (see `period4/README.md`).

**Chaotic gaits.** The folder [`chaos/`](chaos/) contains the CAPD code, designs and logs for the computer-assisted proof of positive topological entropy for every slope in explicit intervals near γ ≈ 0.019 (see `chaos/README.md`).

**Third paper.** The folder [`compass_gait/`](compass_gait/) contains the code and logs for the first two period doublings of the passive compass-gait walker (Goswami–Thuilot–Espiau model, β = 2) and the stable period-one and period-two branches around them (see `compass_gait/README.md`).

## Results and where they are verified

| Theorem | Statement (short) | Scripts | Logs |
|---|---|---|---|
| A | stable period-one gait for every γ in [0.002, γ1*) (10 250 slope intervals; per-slope existence, uniqueness in a box, stability) | `sweep.py`, `strike_a.py` | `runs/stable_runs.zip`, `runs/strike_a_output.txt` |
| B | first period doubling at γ1* ∈ 0.0150884379411194635622233646431 ± 3.1e-32, transversal, supercritical | `pd.py`, `crit.py`, `nf.py` | `runs/pd_bracket_output.txt`, `runs/crit_output.txt` |
| C | second period doubling at γ2* ∈ 0.0176693748624630153755456628688 ± 7.0e-32, transversal, supercritical | `orbit.py`, `crit_n.py`, `nf.py` | `runs/crit2_output.txt` |
| D | stable period-two gait for every γ in (γ1*, γ2*), continued in the amplitude a ∈ (0, a2*) | part 1: `mkpoly.py`, `psipoly.py`, `part1c.py`, `p1final.py`, `strike_p1.py`; part 2: `branch2.py`, `strike_d.py`; part 3: `part3.py`; gluing: `assemble.py` | `p1/part1_output_v3.txt`, `p1/strike_p1_output.txt`, `runs5/p2_branch_intervals.zip`, `runs5/strike_d_output.txt`, `runs5/part3_output_v3.txt`, `runs5/assemble_output_v3.txt` |
| Remark | the two period-one gaits at γ = 0.009 | `g009.py` | `runs/g009_output.txt` |

Heelstrike conventions: `strike_check.py` (B bracket and critical points, `runs/strike_extra_output.txt`), `strike_a.py` (Theorem A), `strike_d.py` and `strike_p1.py` (Theorem D).
Files with suffixes `_v2`, `_v3` supersede earlier outputs of the same name; the `_v3` files are the ones cited in the paper.

## Core modules

| File | Content |
|---|---|
| `pw2.py` | rigorous Taylor integrator, shooting function, Jury quantities, parametric Krawczyk test, heelstrike checks |
| `jets.py` | first- and second-order forward automatic differentiation on Arb balls and power series |
| `tpoly.py` | truncated multivariate polynomials (third derivatives for the normal form) |
| `walker_numeric.py`, `starts.py`, `p2num.py`, `p2starts.py` | floating-point helpers (initial guesses only); `*.npy` are stored initial guesses |

## Reproducing

Requirements: Python ≥ 3.10, `pip install -r requirements.txt` (python-flint 0.9.0 was used). Run all commands inside `code/`.

**Re-check the archived Theorem D certificates (minutes, light load).** Unzip `runs5/p2_branch_intervals.zip` into a new empty directory, e.g. `check5/`, then

```
python3 p1final.py 4 1000 /tmp/part1_result.json check5
python3 part3.py check5/c10.jsonl
python3 assemble.py check5
for f in check5/c*.jsonl; do python3 strike_d.py $f; done
```

**Regenerate Theorem D part 2 from scratch (about 2 CPU hours).** `branch2.py` appends to its output files, so use a new empty directory and replace `runs5/` in `jobs5.txt` by that directory, then

```
python3 mkpoly.py point 6 p1/pc6.json
python3 mkpoly.py box 6 p1/pb6_1e-4.json 1e-4 2e-6
cat jobs5.txt | xargs -P 4 -L 1 sh -c 'python3 branch2.py "$0" "$1" "$2" "$3"'
```

**Theorem A sweep (about 2.7 CPU hours).** `python3 sweep.py g_start g_end out.jsonl stable` over the four slope ranges whose records are in `runs/stable_runs.zip`; then `python3 strike_a.py runs/stable_<range>.jsonl 40` for each file.

**Theorems B, C and the γ = 0.009 remark (minutes).** `python3 crit.py`, `python3 crit_n.py p2_crit.npy 0.0176693748624630` (stored period-two guess and approximate γ2*), `python3 g009.py`.

**Figure 1.** `python3 mkfig.py OUTDIR` (needs `matplotlib` and the unzipped run records in `runs/` and `runs5/`).

## License

MIT, see `LICENSE`.
