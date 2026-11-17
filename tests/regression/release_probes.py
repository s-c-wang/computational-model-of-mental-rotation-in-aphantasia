"""
The regression probes on the release package. Each computes what the probe of the same name in probes.py computes on
the frozen code, through the release API, and returns it in the frozen code's vocabulary so it can be compared with
the golden file exactly. The translation tables below are the complete record of what was renamed or removed:
fields the release no longer computes (frozen-only: the vestigial omega_I, the raw-r magnitude tier, the parsimony
term, the ablation's 'not held' variant, the detection ceiling) are carried over from the golden file, and only those
listed may be.
"""
import re

import numpy as np

from mrmodel import (ablation, banks, criteria, detection, drift_form as drift_form_m, experiments as experiments_m,
                     kay_data as kay_data_m, kay_tests, population, rotation_stage, search, stimuli)
from mrmodel.files import read_csv_frozen
from mrmodel.paths import RESULTS
from mrmodel.stats import wilson

from . import probes

NUMBER = re.compile(r"(?<![A-Za-z_\d.])[-+]?\d+(?:\.\d+)?")


def numbers(text):
    """The numbers in a text, in order (identifiers' digits excluded)."""
    return [float(x) for x in NUMBER.findall(text)]

# frozen parameter name -> release name; a_ang_image (omega_I) was fixed at 0 in the paper and is gone
PARAMS = {"g_state_mean": "ability_mean", "g_state_sd": "ability_sd", "alpha_mean": "reliance_mean",
          "alpha_sd": "reliance_sd", "kappa_mean": "unreliability_mean", "kappa_sd": "unreliability_sd"}
ROUTES = {"spatial": "state", "visual": "image"}
CALIBRATION = {"d_prime": "d0", "delta_mu": "dmu", "sigma": "sigma_f", "c": "c", "d_prime_auc": "d0_auc"}
MARGINS = {"rt_gap": "rt_order", "acc_gap": "acc_order", "minus_r_aph": "corr_flip_aph", "r_ctl": "corr_flip_ctl",
           "rt_slope_gap": "rt_slope_gap", "acc_slope_gap": "acc_slope_gap", "band_rt_gap": "mag_rt_gap",
           "band_b_aph": "mag_b_aph", "band_b_ctl": "mag_b_ctl", "band_acc_gap": "mag_acc_gap",
           "b_aph": "b_aph", "b_ctl": "b_ctl", "sd_rt_aph": "sd_rt_aph", "sd_rt_ctl": "sd_rt_ctl"}
# frozen-only margins, not used by any reported result: the raw-r magnitude tier and the RT-gap cap
FROZEN_ONLY_MARGINS = ("rt_gap_ok", "mag_corr_aph", "mag_corr_ctl")
SCREEN = {**{v: k for k, v in PARAMS.items()}, **MARGINS, "setting": "candidate_id", "all_signs": "important_pass",
          "band_hits": "magnitude_hits_b"}
FROZEN_ONLY_SCREEN = set(FROZEN_ONLY_MARGINS) | {"a_ang_image", "secondary_violations", "magnitude_hits"}
# the simulated experiments
SETTINGS = {"no_speed_spread": "comparison_only", "kay_speed_spread": "kay_spread"}
STATS = {"opposite_signs": "sign_flip", "detected_aph": "kay_sig_aph", "detected_ctl": "kay_sig_ctl",
         "detected_both": "kay_sig_both"}
CONSTANTS = {"rho": "rho", "rho0": "rho0", "k0": "k", "k1": "k_angle", "acc_rmse": "acc_rmse", "s_psi": "sd_psi",
             "s_phi": "sd_rate", "sigma_psi": "sd_base_eff", "sigma_phi": "sd_rate_eff"}
CONSTANTS_FIXED = {"gamma": 0.0, "accuracy_model": "angle_correction_const", "speed_form": "independent"}
SPEED = {"r_rt0_slope": "r0s", "r_rt0_slope_spearman": "r0s_sp", "r_intercept_slope": "ris"}
VARIANTS = {"all": "full model", "without reliance variation": "no reliance spread",
            "without unreliability variation": "no unreliability spread",
            "without either visual-route variation": "no imagery spreads", "without ability variation": "no ability spread"}

PARAMS_FROZEN = {v: k for k, v in PARAMS.items()}

SETTING = population.Setting.from_params({PARAMS[k]: v for k, v in probes.SETTING_7632.items() if k in PARAMS})
RELEASE_PARAMS = SETTING.params()


def frozen_record(row, mapping, golden, frozen_only):
    """A release record under frozen names; fields the release no longer computes are taken from the golden record,
    and only those listed in `frozen_only` may be."""
    out = {mapping.get(k, k): v for k, v in row.items()}
    missing = set(golden) - set(out)
    assert missing <= set(frozen_only), f"release does not produce {sorted(missing - set(frozen_only))}"
    return {**{k: golden[k] for k in missing}, **out}


def _calibration(c):
    return {CALIBRATION[k]: v for k, v in c.items()}


def bank():
    ids = stimuli.usable_ids()
    children = dict(zip(ids, np.random.default_rng(0).spawn(len(ids))))
    out = {"objects": ids}
    for fid in ids[:2]:
        _, per_level, rows = banks._build_figure((fid, children[fid], (25,), 20, 160, "vertical"))
        out[fid] = {
            "per_sigma": {lv: {"state": _calibration(e["spatial"]), "image": _calibration(e["visual"]),
                               "bank": {f"{kind}_{ROUTES[r]}": e["readouts"][f"{kind}_{r}"]
                                        for kind in ("same", "mirror") for r in ROUTES}}
                          for lv, e in per_level.items()},
            "rows": [{"object": r["figure"], "sigma": r["s_jit"], "route": ROUTES[r["route"]],
                      **{CALIBRATION[k]: r[k] for k in CALIBRATION}} for r in rows]}
    return out


def _participant(p):
    """A release participant in the frozen format (lambda = 1 and the boundary 2.4 were constants there)."""
    return {"lam": 1.0, "g_state": p["ability"], "kappa": p["unreliability"], "alpha": p["reliance"],
            "t0_subj": p["t0"], "a_subj": SETTING.a, "objs": p["figures"], "by_angle": p["by_angle"]}


def _groups(M=20, seed=20261117):
    bank = banks.load("vertical")
    rng = np.random.default_rng(seed)
    return [population.simulate_group(g, bank, 25, SETTING, probes.ALL_ANGLES, M, rng) for g in population.GROUPS]


def population_():
    aph, ctl = _groups()
    return {"aphantasia": [_participant(p) for p in aph], "control": [_participant(p) for p in ctl]}


def margins_frozen(m, frozen_only=None):
    """Release margins under their frozen names (the frozen-only ones taken from `frozen_only`, if given)."""
    out = {MARGINS[k]: v for k, v in m.items()}
    if frozen_only is not None:
        out.update({k: frozen_only[k] for k in FROZEN_ONLY_MARGINS})
    return out


def criteria_(expected):
    aph, ctl = _groups()
    m = criteria.evaluate(aph, ctl)
    return {"margins": margins_frozen(m, expected["margins"]),
            "important_pass": criteria.all_signs(m),
            "secondary_violations": expected["secondary_violations"],        # frozen-only (not reported)
            "magnitude_hits": expected["magnitude_hits"],                    # frozen-only (raw-r tier)
            "magnitude_hits_b": criteria.band_hits(m),
            "group_means": criteria.group_means(aph, ctl),
            "b": [criteria.b(aph), criteria.b(ctl)],
            "rt_sd": [criteria.rt_sd(aph), criteria.rt_sd(ctl)]}


def search_stage1(expected):
    df = search.screen(banks.path_for("vertical"), 25, 8, 10, seed=0, workers=2)
    rows = [frozen_record(r, SCREEN, g, FROZEN_ONLY_SCREEN) for r, g in zip(df.to_dict(orient="records"),
                                                                             expected["rows"])]
    return {"columns": expected["columns"], "rows": rows}


def ablation_(expected):
    ablation._init(banks.path_for("vertical"), 25)
    rows, frozen = [], iter(expected["tasks"])
    for gi, group in enumerate(population.GROUPS):
        for name, _, groups in ablation.VARIANTS:
            if group not in groups:
                continue
            sid, variant, g, r, b = ablation.task((7632, RELEASE_PARAMS, name, group, 20, 7_000_000 + 10 * 7632 + gi))
            rows.append([sid, VARIANTS[variant], True, g, r, b])
            next(frozen)
            if name != "all":
                rows.append(next(frozen))           # the frozen 'not held' variant: not part of the release
    frozen_name = {v: k for k, v in PARAMS.items()}
    held = {}
    for name, removed, _ in ablation.VARIANTS:              # the frozen record: each removed spread and its mean
        p = ablation.variant_params(RELEASE_PARAMS, removed)
        held[VARIANTS[name]] = {frozen_name[k]: p[k] for sd in removed for k in (sd, ablation.SPREADS[sd][0])}
    return {"tasks": rows, "held_means": held}


def drift_form():
    drift_form_m._init(banks.path_for("vertical"), 25)
    rows = [drift_form_m.task((7632, RELEASE_PARAMS, k, 20, 9_000_000 + 10 * 7632, anchor))
            for k in (-2.0, -0.5, 0.0, 1.0, 2.0) for anchor in (True, False)]
    return {"d_ref": drift_form_m._D_REF, "rows": [{("idx" if k == "setting" else k): v for k, v in r.items()}
                                                   for r in rows]}


def kay_data():
    df = kay_data_m.load()
    every = kay_data_m.load(exclude=False)
    out = {"summary": kay_data_m.summary(df), "n_before_exclusions": {g: int((every.group == g).sum())
                                                                      for g in population.GROUPS}}
    for g in population.GROUPS:
        d = df[df.group == g]
        rt, acc = kay_data_m.arrays(d)[g]
        out[g] = {"n": len(d), "rt_digest": probes.digest(rt), "acc_digest": probes.digest(acc),
                  "window_digest": probes.digest(kay_data_m.window(d))}
    return out


def _kay_row():
    a = kay_data_m.arrays(kay_data_m.load())
    return kay_tests.all_tests(a["aphantasia"][0], a["control"][0], a["aphantasia"][1], a["control"][1])


def kay_tests_on_kay():
    row = _kay_row()
    return {"tests": row, "outcomes": kay_tests.outcomes(row)}


def kay_tests_synthetic():
    ref = kay_tests.all_tests(*probes._synthetic_groups(1))
    other = kay_tests.all_tests(*probes._synthetic_groups(2))
    outcomes = kay_tests.outcomes(ref)
    sim = np.random.default_rng(3).normal(0.0, 1.0, 999)
    return {"tests": ref, "outcomes": outcomes,
            "reproduces": [[t, o, kay_tests.reproduces(other, t, o, ref)] for t, o in outcomes],
            "mc_p": [kay_tests.size_p(sim, x) for x in (-4.0, -1.96, -0.3, 0.0, 0.5, 2.5, 10.0)]
                    + [kay_tests.size_p(np.r_[sim, np.nan], 1.0)]}


def power():
    grid = [[r, n, detection.power(r, n)] for r in (-0.5, -0.1, 0.0, 0.05, 0.2, 0.37, 0.6, 0.95) for n in (30, 91, 107)]
    return grid + [[0.3, 107, detection.power(0.3, 107, alpha=0.05)]]


def detection_(expected):
    df = kay_data_m.load()
    boot = {str(a): detection.kay_replications(df, alpha=a, B=400) for a in (kay_data_m.ALPHA_KAY, 0.05)}
    return {"bootstrap": boot, "partition_ceiling": expected["partition_ceiling"]}    # the ceiling: frozen-only


def speed_kay():
    a = kay_data_m.arrays(kay_data_m.load())
    return {g: {SPEED[k]: v for k, v in rotation_stage.rt0_slope_correlation(a[g][0]).items()}
            for g in population.GROUPS}


def _constants(c):
    return {**CONSTANTS_FIXED, **{CONSTANTS[k]: v for k, v in c.items()}}


def _stats(row):
    return {STATS.get(k, k): v for k, v in row.items()}


def _table(df):
    """A replicates or summary table under frozen names."""
    rows = []
    for r in df.to_dict(orient="records"):
        r = {STATS.get(k, k): v for k, v in r.items()}
        if "setting" in r:
            r["setting"] = SETTINGS[r["setting"]]
        if "statistic" in r and r["statistic"].startswith("P("):
            r["statistic"] = f"P({STATS[r['statistic'][2:-1]]})"
        rows.append(r)
    return {"columns": [STATS.get(c, c) for c in df.columns], "rows": rows}


def experiments():
    kay = kay_data_m.summary(kay_data_m.load())
    kay_row = _kay_row()
    raw = experiments_m.simulate(banks.path_for("vertical"), 25, SETTING, 2, workers=2)
    c, extra = experiments_m.fit_rotation_stage(raw, kay)
    rep_df = experiments_m.replicate_rows(raw, c)
    out = {"raw": raw, "constants": _constants(c), "fit": extra, "replicates": _table(rep_df),
           "summary": _table(experiments_m.summarize(rep_df, experiments_m.kay_reference(kay))), "per_experiment": []}
    for i, r in enumerate(raw):
        obs = experiments_m.observe_experiment(r, c, i)
        tests = kay_tests.all_tests(obs["aphantasia"][0], obs["control"][0], obs["aphantasia"][1], obs["control"][1])
        out["per_experiment"].append({
            "observed": obs,
            "comparison_stage": _stats(experiments_m.experiment_stats(r)),
            "kay_tests": tests,
            "reproduces": [[t, o, kay_tests.reproduces(tests, t, o, kay_row)] for t, o in kay_tests.outcomes(kay_row)],
            "speed_slope": {g: {SPEED[k]: v for k, v in rotation_stage.rt0_slope_correlation(obs[g][0]).items()}
                            for g in population.GROUPS}})
    return out


def rotation_stage_fit():
    raw = experiments_m.load_raw(RESULTS / "experiments" / "vertical_s25_raw.npz")
    c, extra = experiments_m.fit_rotation_stage(raw, kay_data_m.summary(kay_data_m.load()))
    return {"constants": _constants(c), "fit": extra}


def typical_experiment():
    rep = read_csv_frozen(RESULTS / "experiments" / "vertical_s25_replicates.csv")
    ks = rep[rep.setting == "kay_speed_spread"].reset_index(drop=True)
    return {rule: experiments_m.typical_rep(ks, rule) for rule in ("representative", "correlations")}


POOL = {**SCREEN, "p_rt_gap": "p_rt_order", "p_acc_gap": "p_acc_order", "p_minus_r_aph": "p_corr_flip_aph",
        "p_r_ctl": "p_corr_flip_ctl", "p_all_signs": "p_joint_important", "rep_b_aph": "rep_mean_b_aph",
        "rep_b_ctl": "rep_mean_b_ctl", "rep_sd_rt_aph": "rep_mean_sd_rt_aph", "rep_sd_rt_ctl": "rep_mean_sd_rt_ctl",
        "asym_rt_gap": "asym_rt_order", "asym_acc_gap": "asym_acc_order", "asym_minus_r_aph": "asym_corr_flip_aph",
        "asym_r_ctl": "asym_corr_flip_ctl", "asym_all_signs": "asymptotic_pass",
        "s_detection": "s_robust", "s_rt_gap": "s_b_gap", "s_acc_gap": "s_b_acc"}
# frozen-only scores: the raw-r magnitude tier's sub-scores, the parsimony term, |r_aph| / |r_ctl|
FROZEN_ONLY_SCORES = FROZEN_ONLY_SCREEN | {"s_mag_aph", "s_mag_ctl", "s_mag_acc", "s_parsimony", "abs_ratio"}


def selection_(expected):
    from mrmodel import selection as sel
    pool = read_csv_frozen(RESULTS / "search" / "vertical" / "pool_s25.csv")
    scored = sel.score(pool, kay_data_m.summary(kay_data_m.load()))
    top = scored.iloc[0]
    check = sel.check(banks.load("vertical"), 25, top, seeds=(101, 102), n=12)
    rows = [frozen_record(r, POOL, g, FROZEN_ONLY_SCORES) for r, g in zip(scored.to_dict(orient="records"),
                                                                           expected["scored"]["rows"])]
    return {"scored": {"columns": expected["scored"]["columns"], "rows": rows}, "pick": int(top.setting),
            "check": {"seeds": [101, 102], **check}}


def same_numbers(new, old):
    """The frozen text if every number in `new` equals the frozen text's, in order (the wording changed); else `new`,
    so that the comparison fails and shows it."""
    return old if numbers(new) == numbers(old) else new


def partition_report(expected):
    from mrmodel import partition as part
    d = read_csv_frozen(RESULTS / "partition" / "vertical_s25.csv")
    rebuilt = part.add_derived(d.drop(columns=["pattern", "b_ctl_over_gap", "b_aph_over_gap", "gap0_ratio"]))
    text, sens = part.report(rebuilt, "vertical", 25, 500)
    derived = rebuilt.assign(kay_pattern=rebuilt["all_signs"])[["pattern", "kay_pattern", "b_ctl_over_gap",
                                                                "b_aph_over_gap", "gap0_ratio"]]
    sens_rows = [{"index": PARAMS_FROZEN[p], **{MARGINS[k]: v for k, v in sens.loc[p].items()}} for p in sens.index]
    golden_rows = expected["sensitivity"]["rows"]
    sens_rows.insert(5, next(r for r in golden_rows if r["index"] == "a_ang_image"))      # frozen-only: constant 0
    return {"derived": {"columns": list(derived.columns), "rows": derived.to_dict(orient="records")},
            "report": same_numbers(text, expected["report"]),
            "sensitivity": {"columns": expected["sensitivity"]["columns"], "rows": sens_rows},
            "wilson": [wilson(992, 1024), wilson(0, 10), wilson(10, 10)]}


# name -> probe; a probe taking an argument receives the golden value (to carry over frozen-only fields, which the
# release no longer computes, so that everything it does compute is compared)
PROBES = {"bank": bank, "population": population_, "criteria": criteria_, "search_stage1": search_stage1,
          "ablation": ablation_, "drift_form": drift_form, "kay_data": kay_data, "kay_tests_on_kay": kay_tests_on_kay,
          "kay_tests_synthetic": kay_tests_synthetic, "power": power, "detection": detection_, "speed_kay": speed_kay,
          "experiments": experiments, "rotation_stage_fit": rotation_stage_fit,
          "typical_experiment": typical_experiment, "selection": selection_, "partition_report": partition_report}
WITH_EXPECTED = {"criteria", "search_stage1", "ablation", "detection", "selection", "partition_report"}
