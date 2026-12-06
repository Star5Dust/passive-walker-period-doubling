# Third period doubling and stable period-four gait (second paper)

Code and verification logs for the paper

> Yuteng Yi, *The third period doubling and the stable period-four gait of the simplest passive walker: a computer-assisted proof* (in preparation).

This folder is self-contained: it includes the modules of the first paper (`../code/`) on which it builds. Apart from a corrected usage comment in `crit_n.py`, those modules are unchanged. Run all commands inside `period4/`.

## Results and where they are verified

| Theorem (paper) | Statement (short) | Scripts | Logs |
|---|---|---|---|
| 1 | third period doubling at γ3* ∈ 0.01816011956356921901315659688 ± 7.6e-30, transversal, normal-form coefficient c ∈ 3.405681e8 ± 30 > 0 | `crit_n.py` (n = 4, start `p4_crit.npy`) | `runs/crit4_output.txt` |
| 2 | stable period-four gait for every γ in (γ2*, γ3*), continued in the amplitude a = (θ0 − θ2)/2 ∈ (0, a3*) | part 1: `mkpoly4.py`, `part1_4.py`, `p1final_4.py`; part 2: `branch4.py` with `orbit4.py`; part 3: `part3_4.py`; gluing: `assemble4.py`; heelstrikes: `strike_4.py` | `p4/part1_output_v2.txt`, `runs4/p4_branch_intervals.zip`, `runs4/assemble4_output.txt`, `runs4/part3_4_output.txt`, `runs4/strike_4_output.txt` |
| 3 | short-period solution for every γ in [0.002, 0.019]: unique in a box, unstable, a gait under convention (b), not a gait under convention (a) (6561 slope intervals) | `short_b.py`, `assembleE.py` | `runsE2_short_intervals.zip`, `runsE2/assembleE_output.txt`, `runsE/short_point_output_v2.txt` (γ = 0.009) |

`jobs4_actual.txt` and `jobsE_actual.txt` list the chunks that were actually run. In part 2 the chunks c05b–c05d used `BASES=qr` (orthogonal change of basis in the monodromy product, see `orbit4.py`). `jcheck4.py` is a finite-difference check of the part 1 Jacobian; it is not part of the proof. `p8check.py` and `runs/p8check.txt` are numerical only. `mkfig_period4.py DIR` draws Fig. 1 of the paper from the unzipped part-2 records in `DIR` (e.g. `check4/`). Files with suffix `_v2` supersede earlier outputs of the same name.

## Re-checking the archived certificates (minutes, light load)

Unzip the archives into new empty directories, then

```
mkdir check4 && unzip runs4/p4_branch_intervals.zip -d check4
python3 p1final_4.py 8 200 /tmp/part1_result.json check4
python3 part3_4.py check4/c08.jsonl
python3 assemble4.py check4
for f in check4/c*.jsonl; do python3 strike_4.py $f 20; done

mkdir checkE && unzip runsE2_short_intervals.zip -d checkE
python3 assembleE.py checkE
python3 short_b.py point
```

Regenerating everything from scratch takes several CPU hours (Theorem 2 part 2 about 3 h, Theorem 3 about 2.7 h on a 4-core cloud machine); do not run it on a laptop.
