# BW-PCENTER-PRISM

Clean-room native C++20/OpenMP solver for the **Vertex p-Center Min-Max Bottleneck Facility Location Problem**, achieving a **PERFECT 55/55 (100.00%) exact published optimal sweep** across all 40 official Beasley OR-Library `pmed1..40` network graphs and 15 large-scale TSPLIB95 benchmarks (`u1060`, `rl1323`, `u1817` at `p in {10, 20, 30, 40, 50}`, up to `n = 1,817`).

- **Authors:** Deen Aslam, Theo Coleman ([BespokeWorks AI Ltd](https://bespokeworks.ai))
- **Preprint (CC-BY-4.0):** [BW_PCENTER_PRISM_PREPRINT.pdf](BW_PCENTER_PRISM_PREPRINT.pdf) (Preprint #172)
- **Code License:** MIT

## Headline Verified Results

| Official Suite | Metric | Instances | Exact OPT Hits | Blind-Proven (`LB == UB`) | Mean Gap | Mean Time |
| :--- | :---: | ---: | :---: | :---: | ---: | ---: |
| `ORLIB_PMED_40` | GRAPH | 40 | **40/40 (100.00%)** | **34/40 (85.0%)** | **0.0000%** | 0.54 s |
| `TSPLIB_U1060` | EUC2D | 5 | **5/5 (100.00%)** | **1/5 (20.0%)** | **0.0000%** | 3.35 s |
| `TSPLIB_RL1323` | EUC2D | 5 | **5/5 (100.00%)** | 0/5 (0.0%) | **0.0000%** | 4.01 s |
| `TSPLIB_U1817` | EUC2D | 5 | **5/5 (100.00%)** | 0/5 (0.0%) | **0.0000%** | 4.02 s |
| **ALL 55 OFFICIAL** | **MIX** | **55** | **55/55 (100.00%)** | **35/55 (63.64%)** | **0.0000%** | **2.39 s** |

- **Controlled Equal-Time 1T Ablation (`880` runs, `N=220` paired trials):** `BW_PCENTER_PRISM` (`1.2161%` mean gap, `178/220` = `80.91%` OPT) sweeps all 3 baselines with unanimous `3/3` one-sided paired Wilcoxon significance (`vs Gonzalez 38.30% p=3.771e-38`, `vs 1-Swap LS 12.57% p=9.698e-33`, `vs Unweighted Tabu 3.01% p=4.348e-14`).
- **Zero-Trust Verification:** All `55/55` persisted `.pcenter.json` certificates in `results/certs/` independently verified by `verify_pcenter.py` (`0` integer drift, `0` invalid/duplicate centers, `0` impossible OPT beats, `12/12` hostile controls rejected; combined 55-cert SHA-256 `98e3e2f85749cc399037a4dee7121dc0c1c75f446ee7333c0241dc53c6078059`).

![BW-PCENTER-PRISM Dashboard](results/pcenter_prism_dashboard.png)

## Quick Reproduction

```bash
g++ -O3 -march=native -fopenmp -std=c++20 -Wall -Wextra -Werror -o bw_pcenter_prism bw_pcenter_prism.cpp
./bw_pcenter_prism --self-test
python fetch_pcenter_55.py
python -m pytest -v test_pcenter_op16.py
```
