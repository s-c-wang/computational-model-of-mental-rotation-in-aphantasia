# Data

## Kay, Keogh and Pearson (2024): not included

The model is compared with the Shepard–Metzler task of

> Kay, L., Keogh, R., & Pearson, J. (2024). Slower but more accurate mental rotation performance in aphantasia linked
> to differences in cognitive strategies. *Consciousness and Cognition, 121*, 103694.
> https://doi.org/10.1016/j.concog.2024.103694

Their per-participant summary sheet is in their OSF deposit, reached through the link in their paper. It comes with no
licence, so it is not redistributed here. To run the steps that use it:

1. Download `Shepard-Metzler Task Data.xlsx` from the deposit.
2. Place it at `data/external/kay2024/Shepard-Metzler Task Data.xlsx` (the folder is ignored by git).
3. Check it is the file the paper used:

   ```
   sha256: abc493200034d14592195ee75ad2aa7d123d42b928bd8b6d3b0d2f7b1557791e
   ```

The sheet holds, per participant, sex, age, VVIQ score, and mean correct RT and accuracy at 0, 50, 100 and 150 degrees;
there are no trial-level data. `src/mrmodel/kay_data.py` applies Kay et al.'s exclusions (overall accuracy below 50%;
VVIQ ≤ 32 for aphantasia, > 32 for controls), giving their analysed N of 91 and 107.

Nothing in `results/` or `tests/` holds Kay et al.'s per-participant values: the results contain group-level statistics
only (of the kind their paper reports), and the regression tests pin the per-participant values by SHA-256 digests.

Without the file, the steps that need it are skipped (`run.py`, the tests): the selection, the simulated experiments'
rotation stage and statistics, Kay et al.'s tests, detection, the rotation-stage checks, and Figure 2's panels.

## The cube figures: `data/stimuli/gk_stimuli.json`

Our reconstruction of the 48 figures of

> Ganis, G., & Kievit, R. A. (2015). A new set of three-dimensional shapes for investigating mental rotation processes:
> Validation data and stimulus set. *Journal of Open Psychology Data, 3*(1), e3. https://doi.org/10.5334/jopd.ai

Ganis and Kievit published images of their figures; this file describes each figure's geometry (the number of cubes in
each arm and each arm's direction) and its "different" partner, so that the model can pose and compare the figures in
3-D. The file's notes give the rule for which figures are used and the evidence for each exclusion;
`tests/test_stimuli.py` checks the geometric part of it (which figures are achiral, and that every used figure's
partner is its mirror image). Released under CC BY 4.0, like Ganis and Kievit's stimulus set.

## Results

Everything in `results/` was produced by the code in this repository (see REPRODUCE.md), under CC BY 4.0.
