"""
The regression probes on the frozen code: small, seeded computations that run through the same code paths as the
paper's analyses.

Each probe takes a namespace `m` holding the frozen code's modules (MODULES, under their names there); probes_freeze.py
runs them on the frozen code to write the golden files. release_probes.py computes the same things through the release
package, and test_regression.py requires the two to agree exactly. The probes and the golden files stay as they are;
the shared helpers below (plain, digest, the representative setting, the synthetic groups) serve both sides.

Kay et al.'s (2024) per-participant data are not ours to publish. Probes that read them (NEEDS_KAY) store only
group-level statistics, of the kind their paper reports, and SHA-256 digests of per-participant values. They are
skipped where the data are absent.
"""
import hashlib
import json
import tempfile
from pathlib import Path

import numpy as np
import pandas as pd

MODULES = ("build_geometry", "criteria", "cosignificance", "drift_form", "kay_data", "kay_tests", "knob_grid",
           "knockout", "knockout_space", "paper_results", "param_search", "population", "psp",
           "select_operating_point", "speed_scaling", "stimuli")
GROUPS = ("aphantasia", "control")
ALL_ANGLES = (0, 50, 100, 150)
KAY_ANGLES = (100, 150)
# The representative setting (candidate 7632 of the search; results/paper/*_constants.json in the freeze),
# under the frozen code's parameter names. a_ang_image is the vestigial omega_I, fixed at 0 in the paper.
SETTING_7632 = {"g_state_mean": 4.626792411785573, "g_state_sd": 3.5092309722676878,
                "alpha_mean": 0.3039772370830178, "alpha_sd": 0.7417932339012623,
                "kappa_mean": 1.288664028048515, "a_ang_image": 0.0, "kappa_sd": 3.471600716002285}
PAPER_TAG = "zaxis_yaw_wI0_s25_detect_indep"            # the paper's representative-setting outputs (freeze names)
PAPER_CACHE = "zaxis_yaw_wI0_s25_detect_raw1000.npz"     # its 1000 simulated experiments, comparison stage


def plain(x):
    """numpy and tuple containers -> plain JSON values, exactly (floats keep their repr)."""
    if isinstance(x, dict):
        return {str(k): plain(v) for k, v in x.items()}
    if isinstance(x, (list, tuple)):
        return [plain(v) for v in x]
    if isinstance(x, np.ndarray):
        return [plain(v) for v in x.tolist()]
    if isinstance(x, (np.bool_, bool)):
        return bool(x)
    if isinstance(x, np.integer):
        return int(x)
    if isinstance(x, (np.floating, float)):
        return float(x)
    return x


def digest(x):
    """SHA-256 of a value's exact JSON form: pins data that must not be stored, such as Kay et al.'s participants."""
    return hashlib.sha256(json.dumps(plain(x), allow_nan=True).encode("utf-8")).hexdigest()


def table(df):
    """A DataFrame as {columns, rows}, rows as records, exact values."""
    return {"columns": [str(c) for c in df.columns], "rows": df.to_dict(orient="records")}


# ------------------------------------------------------------------------------ stimuli, banks, comparison stage
def bank(m):
    """A small readout bank through the real bake path: the first two usable figures, sigma 25, z-axis jitter, yaw
    alignment, 160 px renders, 20 trials per type, per-figure RNG spawned from master seed 0 (as in build_multi)."""
    lib = m.stimuli.load_gk_library()
    excluded = m.build_geometry._excluded_ids()
    obj_ids = sorted(o for o in lib if o.startswith("gk_") and o not in excluded)
    children = dict(zip(obj_ids, np.random.default_rng(0).spawn(len(obj_ids))))
    out = {"objects": obj_ids}
    for oid in obj_ids[:2]:
        _, per_sigma, rows = m.build_geometry._build_object((oid, children[oid], (25,), 20, 160, "z", "yaw"))
        out[oid] = {"per_sigma": per_sigma, "rows": rows}
    return out


def _population(m, M=20, seed=20261117):
    data = m.build_geometry.load_baked(m.build_geometry.ZAXIS_YAW_BAKED)
    geo, oids, fixed = data["geometry"]["25"], data["meta"]["objects"], data["meta"]["fixed"]
    knobs = m.param_search._knobs_from(dict(SETTING_7632), fixed)
    rng = np.random.default_rng(seed)
    aph = m.population.simulate_population_multi("aphantasia", geo, oids, knobs, ALL_ANGLES, M=M, rng=rng)
    ctl = m.population.simulate_population_multi("control", geo, oids, knobs, ALL_ANGLES, M=M, rng=rng)
    return aph, ctl


def population(m):
    aph, ctl = _population(m)
    return {"aphantasia": aph, "control": ctl}


def criteria(m):
    aph, ctl = _population(m)
    c = m.criteria
    margins = c.evaluate(aph, ctl, kay_angles=KAY_ANGLES, all_angles=ALL_ANGLES)
    return {"margins": margins,
            "important_pass": c.important_pass(margins),
            "secondary_violations": c.secondary_violations(margins),
            "magnitude_hits": c.magnitude_hits(margins),
            "magnitude_hits_b": c.magnitude_hits(margins, c.MAGNITUDE_B),
            "group_means": c.group_means(aph, ctl, ALL_ANGLES),
            "b": [c.b_rt_acc(aph, KAY_ANGLES), c.b_rt_acc(ctl, KAY_ANGLES)],
            "rt_sd": [c.rt_sd(aph, KAY_ANGLES), c.rt_sd(ctl, KAY_ANGLES)]}


# ------------------------------------------------------------------------------ search, selection, partition
def search_stage1(m):
    """Stage 1 of the search on the first 8 points of the 7-D Sobol design (seed 0), omega_I fixed at 0, M = 10."""
    df = m.param_search.run_stage1(25, 8, 10, seed=0, max_workers=2, geom_path=m.build_geometry.ZAXIS_YAW_BAKED,
                                   overrides={"a_ang_image": 0.0})
    return {"columns": list(df.columns), "rows": df.to_dict(orient="records")}


def selection(m):
    """The paper's selection rule (detection .6, b magnitude .4, no parsimony term) on the certified sigma-25 pool
    of the search, and the pick's check at Kay's N (two of the five seeds, M = 12)."""
    so = m.select_operating_point
    pool = pd.read_csv(so.ZAXIS_YAW_RESULTS.parent / "search_wI0_capb_ms" / "final_accepted_sigma25.csv")
    if "asymptotic_pass" in pool.columns:
        pool = pool[pool["asymptotic_pass"].astype(bool)].reset_index(drop=True)
    saved = dict(so.WEIGHTS)
    so.WEIGHTS.update(robust=0.6, magnitude=0.4, parsimony=0.0)
    try:
        scored = so.score_candidates(pool, "b_ms", "detect")
    finally:
        so.WEIGHTS.clear()
        so.WEIGHTS.update(saved)
    top = scored.iloc[0]
    check = so.verify_point(top, 25, seeds=(101, 102), M=12, geom_path=m.build_geometry.ZAXIS_YAW_BAKED)
    return {"scored": table(scored), "pick": int(top.candidate_id), "check": check}


def partition_report(m):
    """The partition's report (the 96.9% and the sign-pattern table) from the sigma-25 partition's per-setting results,
    with the derived columns rebuilt."""
    psp = m.psp
    d = pd.read_csv(m.param_search.RESULTS / "z_axis_yaw" / "psp" / "psp_sigma25_wI0.csv")
    derived = ["pattern", "kay_pattern", "b_ctl_over_gap", "b_aph_over_gap", "gap0_ratio"]
    rebuilt = psp.add_derived(d.drop(columns=derived))
    text, sens = psp.report(rebuilt, 25, "zaxis_yaw", 500)
    return {"derived": table(rebuilt[derived]), "report": text, "sensitivity": table(sens.reset_index()),
            "wilson": [psp.wilson(992, 1024), psp.wilson(0, 10), psp.wilson(10, 10)]}


def ablation(m):
    """The partition-wide ablation's unit of work at the representative setting (M = 20 per group): every variant,
    spreads held at the population's actual mean and not held."""
    ks = m.knockout_space
    ks._init(m.build_geometry.ZAXIS_YAW_BAKED, 25)
    params = dict(SETTING_7632)
    rows = []
    for gi, group in enumerate(GROUPS):
        for name, _, groups in ks.VARIANTS:
            if group in groups:
                for held in ((True,) if name == "full model" else (True, False)):
                    rows.append(ks._task((7632, params, name, held, group, 20, 7_000_000 + 10 * 7632 + gi)))
    held_means = {name: m.knockout.hold_means(params, over, ks._FIXED) for name, over, _ in ks.VARIANTS}
    return {"tasks": rows, "held_means": held_means}


def drift_form(m):
    """The drift-form family's unit of work at the representative setting (M = 20 per group), anchored and not."""
    dfm = m.drift_form
    dfm._init(25)
    rows = [dfm._task((7632, dict(SETTING_7632), k, 20, 9_000_000 + 10 * 7632, anchor))
            for k in (-2.0, -0.5, 0.0, 1.0, 2.0) for anchor in (True, False)]
    return {"d_ref": dfm._D_REF, "rows": rows}


# ------------------------------------------------------------------------------ Kay et al.'s data and tests
def _kay(m):
    """Kay et al.'s group-level summary."""
    return m.kay_data.summary(m.kay_data.load())


def kay_data(m):
    """Kay et al.'s data after their exclusions: the group-level summary, and digests of the per-participant values."""
    kd = m.kay_data
    df = kd.load()
    every = kd.load(exclude=False)
    out = {"summary": kd.summary(df), "n_before_exclusions": {g: int((every.group == g).sum()) for g in GROUPS}}
    for g in GROUPS:
        d = df[df.group == g]
        out[g] = {"n": len(d),
                  "rt_digest": digest(d[[f"rt_{a}" for a in ALL_ANGLES]].to_numpy(float)),
                  "acc_digest": digest(d[[f"acc_{a}" for a in ALL_ANGLES]].to_numpy(float)),
                  "window_digest": digest(kd.window(d))}
    return out


def kay_tests_on_kay(m):
    """Kay et al.'s ANOVAs and post hoc tests, recomputed on their data, and the outcome of each test."""
    kt = m.kay_tests
    a = kt.kay_arrays(m.kay_data.load())
    row = kt.all_tests(a["aphantasia"][0], a["control"][0], a["aphantasia"][1], a["control"][1])
    return {"tests": row, "outcomes": kt.kay_outcomes(row)}


def _synthetic_groups(seed):
    """Two groups' mean correct RT and accuracy per angle, roughly like Kay's, with one participant missing a cell."""
    rng = np.random.default_rng(seed)
    rise = np.array([0.0, 400.0, 900.0, 1400.0])
    rt_a = rng.normal(2600, 700, (40, 1)) + rise * rng.uniform(0.8, 1.6, (40, 1)) + rng.normal(0, 150, (40, 4))
    rt_c = rng.normal(2300, 600, (48, 1)) + rise * rng.uniform(0.6, 1.3, (48, 1)) + rng.normal(0, 150, (48, 4))
    acc_a = np.clip(np.round(rng.normal([0.97, 0.93, 0.86, 0.82], 0.06, (40, 4)) * 24) / 24, 0, 1)
    acc_c = np.clip(np.round(rng.normal([0.95, 0.88, 0.78, 0.74], 0.07, (48, 4)) * 24) / 24, 0, 1)
    rt_a[5, 3] = np.nan
    return rt_a, rt_c, acc_a, acc_c


def kay_tests_synthetic(m):
    """Kay et al.'s tests, their outcomes, the reproduction rule and the size-test p, on synthetic data (runs without
    Kay's data)."""
    kt = m.kay_tests
    ref = kt.all_tests(*_synthetic_groups(1))
    other = kt.all_tests(*_synthetic_groups(2))
    outcomes = kt.kay_outcomes(ref)
    sim = np.random.default_rng(3).normal(0.0, 1.0, 999)
    return {"tests": ref, "outcomes": outcomes,
            "reproduces": [[t, o, kt.reproduces(other, t, o, ref)] for t, o in outcomes],
            "mc_p": [kt.mc_p(sim, x) for x in (-4.0, -1.96, -0.3, 0.0, 0.5, 2.5, 10.0)]
                    + [kt.mc_p(np.r_[sim, np.nan], 1.0)]}


def power(m):
    """The detection probability of a correlation (Fisher z), on a grid."""
    kg = m.knob_grid
    grid = [[r, n, kg.power(r, n)] for r in (-0.5, -0.1, 0.0, 0.05, 0.2, 0.37, 0.6, 0.95) for n in (30, 91, 107)]
    return grid + [[0.3, 107, kg.power(0.3, 107, alpha=0.05)]]


def detection(m):
    """Detection: replications drawn from Kay et al.'s participants (B = 400) at both alphas, and the partition's
    ceiling on synthetic b values."""
    cs, kd = m.cosignificance, m.kay_data
    df = kd.load()
    kay = kd.summary(df)
    out = {"bootstrap": {str(a): cs.kay_replications(df, B=400, alpha=a) for a in (kd.ALPHA_KAY, 0.05)}}
    b = np.random.default_rng(4).uniform(-500.0, 500.0, (25, 2))
    with tempfile.TemporaryDirectory() as tmp:
        path = Path(tmp) / "partition.csv"
        pd.DataFrame({"b_aph": b[:, 0], "b_ctl": b[:, 1]}).to_csv(path, index=False)
        out["partition_ceiling"] = cs.partition_ceiling(kay, path)
    return out


def speed_kay(m):
    """r(RT at 0 deg, slope of RT over 50-150 deg) and r(intercept, slope) in Kay et al.'s data."""
    ss, kd = m.speed_scaling, m.kay_data
    df = kd.load()
    return {g: ss.speed_slope(df[df.group == g][[f"rt_{a}" for a in kd.ANGLES]].to_numpy(float)) for g in GROUPS}


# ------------------------------------------------------------------------------ the simulated experiments
def experiments(m):
    """Two of the paper's 1000 Kay-sized experiments (seeds 20261008 + 0 and + 1) at the representative setting: the
    comparison stage, the rotation stage fitted to these two (the paper's accuracy model, independent speeds), both
    speed-spread settings, Kay's statistics and tests on each experiment, and the summary against Kay's values."""
    pr, kt, ss = m.paper_results, m.kay_tests, m.speed_scaling
    kay = _kay(m)
    kay_row = kay_tests_on_kay(m)["tests"]
    raw = pr.simulate(m.build_geometry.ZAXIS_YAW_BAKED, 25, dict(SETTING_7632), 2, workers=2)
    consts, extra = pr.fit_rotation_stage(raw, kay, "angle_correction_const", "independent")
    rep_df = pr.replicate_rows(raw, consts)
    out = {"raw": raw, "constants": consts, "fit": extra, "replicates": table(rep_df),
           "summary": table(pr.summarize(rep_df, pr.kay_reference(kay))), "per_experiment": []}
    for i, r in enumerate(raw):
        obs = pr.observe_experiment(r, consts, consts["sd_psi"], i)
        tests = kt.all_tests(obs["aphantasia"][0], obs["control"][0], obs["aphantasia"][1], obs["control"][1])
        out["per_experiment"].append({
            "observed": obs,
            "comparison_stage": pr.experiment_stats(r, m.kay_data.ALPHA_KAY),
            "kay_tests": tests,
            "reproduces": [[t, o, kt.reproduces(tests, t, o, kay_row)] for t, o in kt.kay_outcomes(kay_row)],
            "speed_slope": {g: ss.speed_slope(obs[g][0]) for g in GROUPS}})
    return out


def rotation_stage_fit(m):
    """The rotation stage fitted to the paper's 1000 simulated experiments (their cached comparison stage): the paper's
    rho, rho0, k0, k1 and speed spreads."""
    pr = m.paper_results
    z = np.load(pr.CACHE / PAPER_CACHE, allow_pickle=False)
    raw = [{g: (z[f"rt_{g}"][i], z[f"acc_{g}"][i]) for g in GROUPS} for i in range(len(z["rt_aphantasia"]))]
    consts, extra = pr.fit_rotation_stage(raw, _kay(m), "angle_correction_const", "independent")
    return {"constants": consts, "fit": extra}


def typical_experiment(m):
    """Which of the paper's 1000 experiments the figures show, under both rules."""
    pr = m.paper_results
    rep = pd.read_csv(pr.OUT / f"{PAPER_TAG}_replicates.csv")
    ks = rep[rep.setting == "kay_spread"].reset_index(drop=True)
    return {rule: pr.typical_rep(ks, rule) for rule in ("representative", "correlations")}


PROBES = {f.__name__: f for f in (bank, population, criteria, search_stage1, selection, partition_report, ablation,
                                  drift_form, kay_data, kay_tests_on_kay, kay_tests_synthetic, power, detection,
                                  speed_kay, experiments, rotation_stage_fit, typical_experiment)}
NEEDS_KAY = {"selection", "kay_data", "kay_tests_on_kay", "detection", "speed_kay", "experiments", "rotation_stage_fit"}
