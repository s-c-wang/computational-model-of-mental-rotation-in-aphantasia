# The model in code

The paper's notation on the left, the function that implements it on the right (modules in `src/mrmodel/`).

## The comparison stage's readouts

| Paper | Code |
|---|---|
| A trial: the probe (the figure, or its mirror image) aligned to the reference by the best rotation about the vertical axis, then perturbed by a rotation of angle ~ N(0, s_jit) | `readouts.trial`, `yaw_align`, `perturbation` |
| Imprecision about the vertical axis (the paper's) or a random axis (robustness) | `readouts.perturbation(model="vertical" / "random")` |
| Spatial readout f_S: cube centers, each figure centered and scaled to unit RMS radius, RMS of the difference | `readouts.f_spatial` |
| Visual readout f_I: rendered images (160 px), each blurred by a Gaussian of SD 1 px, RMS of the difference | `readouts.f_visual`, `render.render` |
| Calibration of route r: Δμ_r, σ_r, d_r = Δμ_r / σ_r, and the accuracy-maximizing criterion c_r | `calibration.calibrate` |
| 1000 same and 1000 mirror trials per figure and level | `banks.build`; shipped in `results/banks/` |

## The decision

| Paper | Code |
|---|---|
| Evidence z = (f − c) / Δμ | `model.drift_spatial`, `model.drift_visual` |
| Spatial drift: ability g scales the class-mean part of the evidence, z̄ = sign(z) / 2, signed by the participant's own reading: v_S = (g z̄ + (z − z̄)) / d_ref | `model.drift_spatial` |
| Visual readout read with unreliability κ: within-kind SD widened from σ_I to κσ_I (effective discriminability d̃_I = d_I / κ); v_I = z_I / d_ref | `model.read_visual`, `model.drift_visual`, `population.simulate_participant` |
| d_ref = 2.90, the median d′ of the spatial route at s_jit = 25°: one constant for every route, figure and participant, so each route's evidence is taken at face value | `model.D_REF`, `DRIFT_SCALE` |
| Combined drift v = v_S + α v_I (aphantasia: no visual route) | `population.simulate_participant` |
| Diffusion from a/2 between 0 ('same') and a ('mirror'): a = 2.4, s = 1, Δt = 3 ms, deadline 8 s | `model.diffuse`, `population.Setting` |
| Response time: non-decision time t0 ~ N(520, 65) ms per participant plus the decision time | `population.simulate_participant`, `simulate_group` |

## Individual differences and the design

| Paper | Code |
|---|---|
| g ~ TN(ḡ, g_sd; [0.05, ∞)) (both groups), κ ~ TN(κ̄, κ_sd; [1, ∞)) and α ~ TN(ᾱ, α_sd; [0, ∞)) (controls) | `population.simulate_group`, `stats.trunc_normal` |
| The six parameters ḡ, g_sd, ᾱ, α_sd, κ̄, κ_sd | `population.Setting`: `ability_mean`, `ability_sd`, `reliance_mean`, `reliance_sd`, `unreliability_mean`, `unreliability_sd` |
| Kay et al.'s design: 12 of the 42 figures per participant, each once as same and once as mirror at each of 0/50/100/150° | `population.simulate_group` |
| Kay et al.'s N: 91 aphantasia, 107 controls | `experiments.KAY_N` |
| The parameter box: the original box, and the added range of κ_sd from 5 to 10 | `search.BOUNDS`, `search.ADDED`, `search.box` |

## The shared rotation stage

| Paper | Code |
|---|---|
| RT~(θ) = RT(θ) + ψ_j ρ0 + φ_j ρ θ | `rotation_stage.observe` |
| ψ_j, φ_j: TN(1, s; [0, ∞)) divided by its mean; σ_ψ, σ_φ their SDs | `rotation_stage.draw_factors`, `factor_sd` |
| acc~(θ) = 1 − k(θ)(1 − acc(θ)), k(θ) = k0 + k1 θ | `rotation_stage.observed_accuracy` |
| ρ, ρ0, k0, k1 from Kay et al.'s group means; s_ψ, s_φ from their RT spread at 0° and 100–150° | `rotation_stage.fit_constants`, `fit_spreads`, `experiments.fit_rotation_stage` |

## Evaluation

| Paper | Code |
|---|---|
| The four signs, the magnitude bands, b = r · SD(RT) | `criteria.evaluate` |
| The search: screen, 100 experiments at Kay et al.'s N, 1500 participants per group | `search.box`, `screen`, `replicates`, `big`, `shortlist`, `run_level` |
| The selection rule: detection (.6) and magnitude (.4) | `selection.score`, `detection.power` |
| The partition and its sensitivity matrix | `search.box` and `search.screen` (design seeds 1 and 3), `partition.report`, `partition.sensitivity` |
| Kay et al.'s statistics in a simulated experiment | `experiments.experiment_stats` |
| Kay et al.'s ANOVAs and post hoc tests; the size test | `kay_tests.all_tests`, `kay_tests.size_p` |
| Detection; replications from Kay et al.'s participants | `detection.model_rates`, `detection.kay_replications` |
| The ablation (a spread at 0, everyone at the population's actual mean) | `ablation.variant_params`, `ablation.task` |
| The drift form v = z / d̃^k · d_ref^(k−1), with d̃_S = d_S and d̃_I = d_I / κ (the model: k = 0; version 1: k = 1) | `drift_form.task`; `population.Setting.drift_exponent`, `drift_scale` |
