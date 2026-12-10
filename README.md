# A computational model of mental rotation in aphantasia

Code and results for

> Wang, S.-C., & Ullman, T. (2026). *A computational model of mental rotation in aphantasia*. Preprint, PsyArXiv.

**Version 2 (December 2026).** Each route's evidence drives the decision at face value (drift form k = 0), and the parameter box extends the between-participant spread of the visual route's unreliability from 5 to 10. 

**Version 1 (November 2026).** k = 1 and the original parameter box, git tag `v1-nov2026` (`git checkout v1-nov2026`).

<!-- People with aphantasia report no visual imagery, yet they can rotate objects in mind. In Kay et al. (2024)'s Shepard–Metzler task they were slower but more accurate than controls, and the two groups' speed–accuracy correlations had opposite signs. The model explains this with two routes for comparing a mentally rotated figure with
its target:

- a **spatial route**, which compares the figures' 3-D structure (cube positions) and is available to everyone, and
- a **visual route**, which renders the rotated figure back into a picture and compares pictures. It is faster to use but less reliable, and it is absent in aphantasia.

Each route's dissimilarity readout becomes evidence. The evidence is taken at face value, with no weighting by the
route's reliability, and summed into the drift of a single drift–diffusion decision. People differ in their spatial
ability (g). Controls also differ in their reliance on the visual route (α) and in its unreliability (κ). A shared
rotation stage adds the time to rotate and angle-dependent errors, the same for both groups. Simulated experiments with
Kay et al.'s design and sample size are compared with their data. A parameter space partition shows where in the
model's parameter space the pattern holds. -->

## Reproducing the results

```
python -m pip install -r requirements.txt     # the exact versions that produced the results (Python 3.13)
python -m pip install -e .
python run.py quick                           # every table, report and figure from the shipped results: minutes
python run.py full --workers 8                # everything from the shipped readout banks: about a day
python run.py check                           # rerun the quick steps on a copy and compare with the shipped files
python -m pytest                              # tests
```

Steps that need Kay et al.'s data will be skipped if the data are not placed as described in DATA.md. REPRODUCE.md lists each step, what it produces for the paper, and its outputs.

## Where things are

The model is in `src/mrmodel/`, and MODEL.md maps each equation of the paper to the function that implements it. Each
result has its own script in `analyses/`, numbered in the order they run, and its outputs are in `results/` and
`figures/`.

## Verification

On the machine that produced the results, `python run.py check` reproduces every shipped table byte for byte, and a
full rerun of this code from the readout banks (`python run.py full`, December 2026) reproduced every result file and
figure byte for byte.

## AI use

We used Claude Opus 5.5 (Anthropic) to help write the code in this repository. S.-C. Wang reviewed the code.

## Licenses

Code: MIT (LICENSE). Results, figures and our reconstruction of the cube figures (`data/stimuli/`): CC BY 4.0
(LICENSE-data). Kay et al.'s data are theirs and are not redistributed (DATA.md).

## Citation

See CITATION.cff. The code and results are archived on Zenodo:

- all versions: https://doi.org/10.5281/zenodo.25069196
- version 2 (December 2026 preprint): https://doi.org/10.5281/zenodo.25069255
- version 1 (November 2026 preprint): https://doi.org/10.5281/zenodo.25069197
