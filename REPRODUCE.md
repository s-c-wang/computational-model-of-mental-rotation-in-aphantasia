# Reproducing the results

## Setup

```
python -m pip install -r requirements.txt     # Python 3.13; the versions that produced the results
python -m pip install -e .
```

Place Kay et al.'s data as described in DATA.md.

## Running

`python run.py quick` regenerates every table, report and figure from the intermediate results shipped in `results/`.
`python run.py full` recomputes everything from the shipped readout banks: `--rebuild-banks` also rebuilds the banks,
`--out DIR` writes to `DIR` instead of over the shipped results, and `--workers` sets the number of processes (the
results do not depend on it).

| Step                            | What it produces for the paper                                                                                                                                                                                                                                                    | Outputs (in `results/` unless shown)                              |
| ------------------------------- | --------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- | ------------------------------------------------------------------- |
| `01_banks.py`                 | the readouts and their calibration: each figure's readouts on 1000 same and 1000 mirror trials at four imprecision levels, for both imprecision models; the median d′, and d_ref = 2.90                                                                                          | `banks/{vertical,random}.json`, `banks/calibration_*.csv`       |
| `02_search.py`                | the search: 16 384 settings (8192 in the original box, 8192 in the added range), then 50, at s_jit = 25° and 30°                                                                                                                                                                | `search/vertical/{stage1,stage2,pool}_s*.csv`, `summary_s*.txt` |
| `03_selection.py`             | the representative setting (9017; 12971 at s_jit = 30°) and the parameter table, checked at Kay et al.'s N                                                                                                                                                                       | `selection/vertical_s*.{csv,json}`                                |
| `04_partition.py`             | the partition, 2048 settings at each of four levels: all four signs in 94.0% at 25° (91.6% in the original box alone) and 95.2% at 30°; the sign patterns; the random axis at 19° and 24° (94.1%, 94.6%); the sensitivity matrices, which correlate r = .998 between the axes | `partition/*`                                                     |
| `05_experiments.py`           | 1000 experiments of Kay et al.'s design and size: the model's values against Kay et al.'s, and the rotation stage's constants (ρ, ρ0, k0, k1, σφ, σψ)                                                                                                                       | `experiments/vertical_s*_*`                                       |
| `06_kay_tests.py`             | the two results tables: Kay et al.'s tests on their data and on every experiment, and the size tests                                                                                                                                                                              | `kay_tests/*`                                                     |
| `07_detection.py`             | detection rates; replications from Kay et al.'s participants; how often Pearson's and Spearman's r agree in sign                                                                                                                                                                  | `detection/vertical_s25.txt`                                      |
| `08_rotation_stage_checks.py` | the rotation stage's checks: the error factor's effect on r, the speed factors' independence, trial-to-trial variability                                                                                                                                                          | `rotation_stage_checks/vertical_s25.txt`                          |
| `09_ablation.py`              | the ablation table, across the 2048 partition settings at s_jit = 25°                                                                                                                                                                                                            | `ablation/vertical_s25.{csv,txt}`                                 |
| `10_drift_form.py`            | the drift-form table (Appendix C), on 256 partition settings (all in the original box), with and without the anchor                                                                                                                                                               | `drift_form/vertical_s25*`                                        |
| `11_fig_kay_vs_model.py`      | Figure 2: Kay et al.'s participants and the typical simulated experiment (682)                                                                                                                                                                                                    | `figures/kay_vs_model.pdf`                                        |
| `12_fig_example_stimuli.py`   | Figure 3: example stimuli                                                                                                                                                                                                                                                         | `figures/gk_02_*.png`                                             |
| `13_fig_ridgeline.py`         | Figure A1: the same and mirror readouts of each figure                                                                                                                                                                                                                            | `figures/stimulus_dissim_ridgeline_vertical_s25.pdf`              |
| `14_fig_d_prime.py`           | Figure B1: the routes' d′                                                                                                                                                                                                                                                        | `figures/d_prime_ratio.pdf`                                       |
| `15_paper_numbers.py`         | every number the paper states (395), checked against the results                                                                                                                                                                                                                  | `paper_numbers.txt`                                               |

The 42 figures, and the six excluded, are defined in `src/mrmodel/stimuli.py` and `data/stimuli/gk_stimuli.json`
(DATA.md) and checked by `tests/test_stimuli.py`. Figure 1 is a drawing; Figure 2 is drawn by step 11. The
supplementary setting at s_jit = 30° is in the `vertical_s30` files of steps 03 and 05.

## Checking a reproduction

`python run.py check` reruns the quick steps on a copy of `results/` and compares every file they write with the
shipped one. After `python run.py full --out DIR`, `python tools/verify_rerun.py --compare DIR/results` compares the
whole rerun with the shipped results.
