# Reproducing the results

## Setup

```
python -m pip install -r requirements.txt     # Python 3.13; the versions that produced the results
python -m pip install -e .
```

Place Kay et al.'s data as described in DATA.md. The results were produced on Windows 11 with Python 3.13.6 and these
exact versions; continuous integration runs the tests on Linux.

## Two ways to run

`python run.py quick` regenerates every table, report and figure from the intermediate results shipped in `results/`
(the readout banks, the search, the partitions, the saved simulations), in about ten minutes. `python run.py full`
recomputes everything from the shipped readout banks; `--rebuild-banks` rebuilds those too. `python run.py check` runs
the quick steps on a copy of `results/` and compares every table they write with the shipped one, byte for byte.

| Step | What it computes | Time (8 cores) | Outputs (in `results/` unless shown) |
|---|---|---|---|
| `01_banks.py` | each figure's readouts on 1000 same and 1000 mirror trials at four imprecision levels, both imprecision models, and their calibration | about 1 h per model | `banks/{vertical,random}.json`, `banks/calibration_*.csv` |
| `02_search.py` | the three-stage search at s_jit = 25° and 30° | about 45 min per level | `search/vertical/{stage1,stage2,pool}_s*.csv` |
| `03_selection.py` | the representative setting at each level, checked at Kay et al.'s N | seconds | `selection/vertical_s*.{csv,json}` |
| `04_partition.py` | the partition at four levels (vertical axis 25°, 30°; random axis 19°, 24°) | about 45 min per level | `partition/*` |
| `05_experiments.py` | 1000 Kay-sized experiments at each setting; the rotation stage | about 10 min per setting | `experiments/vertical_s*_*` |
| `06_kay_tests.py` | Kay et al.'s tests on their data and on every experiment; size tests | a minute | `kay_tests/*` |
| `07_detection.py` | detection rates; replications from Kay et al.'s participants | a minute | `detection/vertical_s25.txt` |
| `08_rotation_stage_checks.py` | the error factor's effect on r; speed-factor independence; trial-to-trial variability | seconds | `rotation_stage_checks/vertical_s25.txt` |
| `09_ablation.py` | the ablation across the 1024 partition settings | about 2 h | `ablation/vertical_s25.{csv,txt}` |
| `10_drift_form.py` | the drift-form family on 256 partition settings, with and without the anchor | about 1.5 h per run | `drift_form/vertical_s25*` |
| `11`–`14_fig_*.py` | the figures | a few minutes | `figures/` |
| `15_paper_numbers.py` | every number the preprint states, checked against the results | a few minutes | `paper_numbers.txt` |

The times are approximate. Steps 04, 09 and 10 have `--report-only`, which rebuilds their reports from the saved
results; step 05 has `--reuse`, which takes the comparison stage from a saved simulation made from the same bank,
setting and seeds. Every simulation takes `--workers`; its results do not depend on the number of processes.

## What should match, and where

- **On any platform**, with the pinned versions: everything downstream of the readout banks. Every random draw comes
  from a fixed seed (below), and every simulation's random numbers are its own, whatever the number of processes.
- **The readout banks** come from rendering: thousands of floating-point steps whose last bits can differ between
  platforms and library versions. A rebuild on the original platform reproduces the shipped banks exactly (checked for
  two figures per imprecision model, 4000 trials each); elsewhere it may differ slightly, and so would everything
  downstream of a rebuilt bank. That is why the banks are shipped, and why `01_banks.py` writes a rebuild to
  `results/banks/rebuilt/` and reports how many readouts differ unless given `--replace`.
- **The figures** use Arial; where Arial is not installed a free substitute is used and the figures differ in typeface
  only. Their PDFs carry fixed timestamps, so a rerun gives the same bytes.

## Seeds

| What | Seed |
|---|---|
| readout banks | master seed 0, one stream spawned per figure in sorted id order |
| search | Sobol design seed 0; setting i's screen 1 000 003·0 + i, replicates + 500 000, the 1500-participant run + 900 000 |
| partition | Sobol design seed 1; setting i: 1 000 003 + i |
| selection check | 101–105 |
| simulated experiments | experiment i: 20261008 + i; its speed factors 20261008 + 7 000 000 + i (ψ) and + 8 000 000 + i (φ) |
| ablation | setting i: 7 000 000 + 10 i (aphantasia) and + 1 (controls), the same for every variant |
| drift form | setting i: 9 000 000 + 10 i (aphantasia) and + 1 (controls), the same for every k |
| replications from Kay et al.'s participants | 1 |
| figures | the dots' horizontal jitter and the bootstrapped bands: 0 |

## Choices made to keep every number identical to the preprint's

The release was rewritten from the code behind the preprint. Wherever a cleaner form could have changed a number in
its last bit, the original was kept:

1. **Arithmetic.** Every expression on the model's path is written as it was. For example, the spatial drift is
   (g·z̄ + (z − z̄)) / d′ rather than the algebraically equal z + (g − 1) z̄ over d′: a different rounding in the last
   bit can flip a rare diffusion outcome. Terms that were exactly zero in the paper's model (the angle sensitivities ω,
   the spatial capacity λ, an evaluative bias) were removed only where the regression tests confirm that nothing
   changes; √(κ²) was replaced by κ after checking that the two are equal for every double tested (10 million).
2. **The diffusion process** is a scalar loop with one normal draw per step; vectorising it would reorder the draws.
3. **The search's Sobol design is 7-dimensional.** Its 6th dimension is the visual route's angle sensitivity ω_I of
   an earlier version of the model, which the paper fixes at 0. Dropping the dimension would change the scrambling,
   and so every setting and its id (the representative setting is id 7632 of this design); the release draws it and
   discards it.
4. **The order of random draws** per participant: ability, then (controls) unreliability and reliance, then the
   non-decision time, then the 12 figures, then the trials.
5. **Rounding.** The readout banks hold readouts rounded to 4 decimals, as the model used them; each route's
   calibration comes from the unrounded readouts.
6. **Reading tables back.** pandas' default CSV parser can read a number one unit in the last place off. Where the
   preprint's pipeline took a computation's inputs from a saved table (the chosen setting's parameters, the ablation's
   and drift form's settings, the size tests, the detection rates, the figures' example experiment), the release reads
   that table the same way (`files.read_csv_frozen`); everywhere else it reads exactly. Without this, about one in five
   of the partition's parameter values, and so the ablation's and drift form's simulations, would differ in the last
   bit.
7. **Plot labels.** Figure B1 labels the routes *state* and *image*, as the preprint's figure does: the plotting library
   draws the clouds in the labels' alphabetical order, so the labels also decide which cloud lies on top.

## Verification

- `tests/regression/`: 17 probes, small seeded computations through every part of the pipeline (bank building,
  participants, criteria, search, selection, partition, ablation, drift form, Kay et al.'s data and tests, detection,
  two of the 1000 experiments, the rotation stage fitted to all 1000, the figures' example experiment). Each was run on
  the frozen code to make its golden file (`probes_freeze.py`, which refuses to run on anything but the frozen code)
  and must be reproduced exactly by the release (`release_probes.py`, whose translation tables record every rename).
  Golden files that involve Kay et al.'s data hold group-level statistics and digests only.
- `tools/convert_freeze.py` moved the preprint's results to this release's names and formats without recomputing
  them; `tools/verify_rerun.py` (`run.py check`) reruns the quick steps and compares.
- `tools/verify_heavy.py` recomputes a slice of every heavy step from scratch (all 1000 experiments; the first 64
  settings of the search's screen, 32 of the partition, 8 of the ablation, 4 of the drift form) and compares it with
  the shipped results, in about half an hour.
- `tests/test_stimuli.py`, `test_kay.py`, `test_model.py`: the figure set, Kay et al.'s numbers, and the model's stated
  properties.
