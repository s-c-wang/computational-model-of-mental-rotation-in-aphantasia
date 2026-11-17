# A computational model of mental rotation in aphantasia

Code and results for

> Wang, S.-C., & Ullman, T. (2026). *A computational model of mental rotation in aphantasia*. Preprint, PsyArXiv.

People with aphantasia report no visual imagery, yet they can rotate objects in mind: in Kay, Keogh and Pearson's (2024)
Shepard–Metzler task they were slower but more accurate than controls, and the two groups' speed–accuracy correlations
had opposite signs. The model explains this with two routes for comparing a mentally rotated figure with its target:

- a **spatial route**, which compares the figures' 3-D structure (cube positions) and is available to everyone, and
- a **visual route**, which renders the rotated figure back into a picture and compares pictures: faster to use but
  less reliable, and absent in aphantasia.

Each route's dissimilarity readout becomes evidence; the evidence drives a single drift–diffusion decision. People
differ in their spatial ability (g), and controls in their reliance on the visual route (α) and its unreliability (κ).
A shared rotation stage adds the time to rotate and angle-dependent errors, the same for both groups. Simulated
experiments of Kay et al.'s design and size are compared with their data, and a parameter space partition shows where
in the model's parameter space the pattern holds.

## Contents

| Folder | |
|---|---|
| `src/mrmodel/` | the model and its analyses as a Python package (MODEL.md maps each equation of the paper to its function) |
| `analyses/` | one script per result, numbered in the order they run |
| `results/` | every intermediate and final result the paper uses: readout banks, search, partitions, the 1000 simulated experiments, tests, reports |
| `figures/` | the paper's figures made by code |
| `data/stimuli/` | our reconstruction of Ganis and Kievit's (2015) cube figures; Kay et al.'s data are not included (DATA.md) |
| `tests/` | unit tests, and regression tests against the code that produced the preprint |
| `tools/` | the one-off conversion of the preprint's results to this release, and the rerun check |

## Reproducing the results

```
python -m pip install -r requirements.txt     # the exact versions that produced the results (Python 3.13)
python -m pip install -e .
python run.py quick                           # every table, report and figure from the shipped results: minutes
python run.py full --workers 8                # everything from the shipped readout banks: about 10 hours
python run.py check                           # rerun the quick steps on a copy and compare with the shipped files
python -m pytest                              # tests
```

Steps that need Kay et al.'s data are skipped until it is placed as described in DATA.md. REPRODUCE.md gives each
step's command, time and outputs, and what can and cannot be expected to match on another platform.

## Where each result comes from

| In the paper | Script | Output |
|---|---|---|
| The 42 figures; the excluded six (Stimuli) | `src/mrmodel/stimuli.py`, `tests/test_stimuli.py` | `data/stimuli/gk_stimuli.json` |
| Figure 3: example stimuli | `analyses/12_fig_example_stimuli.py` | `figures/gk_02_*.png` |
| Readouts and calibration; median d′ and their ratio | `analyses/01_banks.py`, `14_fig_d_prime.py` | `results/banks/` |
| The search (8192 settings, then 50) | `analyses/02_search.py` | `results/search/vertical/` |
| The representative setting (7632; 5280 at s_jit = 30°), parameter table | `analyses/03_selection.py` | `results/selection/` |
| The rotation stage's constants (ρ, ρ0, k0, k1, σφ, σψ) | `analyses/05_experiments.py` | `results/experiments/vertical_s25_rotation_stage.json` |
| Model values against Kay et al. (1000 experiments) | `analyses/05_experiments.py` | `results/experiments/vertical_s25_summary.csv` |
| Size tests and Kay et al.'s own tests (the two results tables) | `analyses/06_kay_tests.py` | `results/kay_tests/` |
| Detection rates; replications from Kay et al.'s participants; Pearson–Spearman agreement | `analyses/07_detection.py` | `results/detection/` |
| The rotation stage's checks (error factor, speed factors, trial-to-trial variability) | `analyses/08_rotation_stage_checks.py` | `results/rotation_stage_checks/` |
| Figure 2: Kay et al. against one simulated experiment | `analyses/11_fig_kay_vs_model.py` | `figures/kay_vs_model_*.pdf` |
| The ablation table | `analyses/09_ablation.py` | `results/ablation/` |
| The partition: 96.9% at 25°, 96.3% at 30°, the sign patterns; random axis 97.0% and 96.1%, r = .998 | `analyses/04_partition.py` | `results/partition/` |
| Appendix A, Figure A1: same and mirror readouts per figure | `analyses/13_fig_ridgeline.py` | `figures/stimulus_dissim_ridgeline_vertical_s25.pdf` |
| Appendix B, Figure B1: the routes' d′ | `analyses/14_fig_d_prime.py` | `figures/d_prime_ratio.pdf` |
| Appendix C: the drift-form table (with and without the anchor) | `analyses/10_drift_form.py` | `results/drift_form/` |
| Supplementary: the setting at s_jit = 30° | `analyses/03_selection.py`, `05_experiments.py` | `results/*/vertical_s30*` |
| **Every number above, checked against the results** | `analyses/15_paper_numbers.py` | `results/paper_numbers.txt` |

Figure 1 is a drawing. Figure 2 was assembled by hand from plots of the data that `11_fig_kay_vs_model.py` draws:
Kay et al.'s participants and simulated experiment 556.

## How this release relates to the code behind the preprint

The preprint's results were produced by a working codebase, frozen when the preprint was submitted (tag
`preprint-2026-11` of the authors' repository). This release rewrites the parts the paper uses, under the paper's names
(routes *spatial* and *visual*; parameters *ability*, *reliance*, *unreliability*), and drops everything the paper does
not use. No number changed:

- 17 regression probes run the same seeded computations through the release and through the frozen code, and must
  agree exactly (`tests/regression/`; the golden files were made from the frozen code).
- Rerunning the quick steps reproduces every shipped table byte for byte, and every number in the frozen code's
  reports (`tools/verify_rerun.py`). Recomputing a slice of every heavy step from scratch (all 1000 experiments, and the
  first settings of the search, the partition, the ablation and the drift form) reproduces the shipped results
  exactly (`tools/verify_heavy.py`).
- `analyses/15_paper_numbers.py` checks the 371 numbers the preprint states against the results. 367 are correct
  roundings; four are known slips of the preprint's text, none of which changes a conclusion: two values in the
  second results table are rounded twice (1.10 for 1.0948, .75 for 0.7447); "about 0.004 on average" is the median
  change (the mean is 0.005); and of the RT interaction, 10% of the experiments are significant, 5% in Kay et al.'s
  direction (the table is right; the text says 5% are significant).
- Figures 3, A1 and B1 are pixel-identical to the preprint's; the panels behind Figure 2 to the frozen code's.
- A rebuild of the readout banks reproduces the shipped ones exactly on the original platform (checked for two figures
  per imprecision model).

REPRODUCE.md lists every choice made to keep the numbers identical.

## Licences

Code: MIT (LICENSE). Results, figures and the figure library: CC BY 4.0 (LICENSE-data). Kay et al.'s data are theirs
and are not redistributed (DATA.md).

## Citation

See CITATION.cff.
