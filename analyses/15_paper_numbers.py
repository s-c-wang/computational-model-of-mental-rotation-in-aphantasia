"""
15_paper_numbers.py -- every number the preprint states about the model and the data, checked against the results.

The printed values are the revised preprint's (version 2, December 2026). The first version's check, against the
November 2026 preprint, is in git tag v1-nov2026.

Each claim names where it appears, what it is, and the value as printed; the script recomputes the value from results/
(and Kay et al.'s data, for a few) and passes the claim if the printed value is a correct rounding of it (within half a
unit of its last printed digit), or, for a claim printed as a bound ("< 1%", "> 99%"), if the bound holds. Claims whose
wording the code shows to be inaccurate are listed as KNOWN with the reason (to correct in a revision); they do not
fail the run. Writes results/paper_numbers.txt; exits with an error if any other claim fails.

Not checked here: Kay et al.'s and Provost and Heathcote's numbers quoted from their papers, and the measured column of
the misalignment table (Khazoum et al.'s data, outside this release).

    python analyses/15_paper_numbers.py
"""
import functools
import json
import re
import sys
from decimal import Decimal

import numpy as np
import pandas as pd
from scipy import stats as sps

from mrmodel import banks, criteria, detection, drift_form, experiments, kay_data, kay_tests, partition, rotation_stage
from mrmodel import search, selection
from mrmodel.files import read_csv, read_csv_frozen, write_text
from mrmodel.paths import RESULTS
from mrmodel.population import Setting

KAY = kay_data.KAY_XLSX.exists()


class R:
    """The results, loaded once."""
    size = read_csv(RESULTS / "kay_tests" / "vertical_s25_size_tests.csv").set_index("statistic")
    summary = read_csv(RESULTS / "experiments" / "vertical_s25_summary.csv")
    tests = read_csv(RESULTS / "kay_tests" / "vertical_s25_tests.csv")
    rep = read_csv_frozen(RESULTS / "experiments" / "vertical_s25_replicates.csv")
    chosen = json.loads((RESULTS / "selection" / "vertical_s25.json").read_text(encoding="utf-8"))
    rot = json.loads((RESULTS / "experiments" / "vertical_s25_rotation_stage.json").read_text(encoding="utf-8"))
    calib = read_csv(RESULTS / "banks" / "calibration_vertical.csv")
    part = {(m, s): read_csv(RESULTS / "partition" / f"{m}_s{s}.csv")
            for m, s in (("vertical", 25), ("vertical", 30), ("random", 19), ("random", 24))}
    ablation = read_csv(RESULTS / "ablation" / "vertical_s25.csv")
    drift = read_csv(RESULTS / "drift_form" / "vertical_s25.csv")
    bank = banks.load("vertical")


def stat(setting, statistic, col="model_median"):
    s = R.summary
    return float(s[(s.setting == setting) & (s.statistic == statistic)][col].iloc[0])


def size(statistic, col):
    return float(R.size.loc[statistic, col])


def q(x, p):
    return float(np.quantile(np.asarray(x, float), p))


def pct(x):
    return 100 * float(np.mean(x))


def repro(test):
    return pct(R.tests[f"repro_{test}"])


def ks():
    return R.rep[R.rep.setting == "kay_speed_spread"]


def d_prime(level, route):
    c = R.calib
    return c[(c.s_jit == level) & (c.route == route)].set_index("figure").d_prime


def ratio(level):
    return d_prime(level, "spatial") / d_prime(level, "visual")


def ablation_r(variant, col, p=None):
    v = R.ablation[R.ablation.variant == variant][col].dropna()
    return float(v.median() if p is None else v.quantile(p))


def pattern_share(model, level, pattern):
    d = R.part[(model, level)]
    return pct(d.pattern == pattern)


def drift_row(k):
    g = R.drift[R.drift.k == k]
    signs = (g.rt_gap > 0) & (g.acc_gap > 0) & (g.r_aph < 0) & (g.r_ctl > 0)
    return g, signs


def drift_ci(k, bound):
    g, signs = drift_row(k)
    p, n, z = signs.mean(), len(g), 1.96
    den = 1 + z * z / n
    mid = (p + z * z / (2 * n)) / den
    half = z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / den
    return 100 * (mid - half if bound == 0 else mid + half)


def box_range(name):
    """A parameter's range over the whole box: the original box, extended by the added range."""
    lo, hi = search.BOUNDS[name]
    return lo, max(hi, search.ADDED.get(name, (lo, hi))[1])


def share_ci(key, bound):
    """The 95% Wilson interval of the partition's share with all four signs (percent)."""
    d = R.part[key]
    return 100 * partition.wilson(int(d.all_signs.sum()), len(d))[bound]


def sensitivity_r(a, b):
    sa, sb = partition.sensitivity(R.part[a]), partition.sensitivity(R.part[b])
    cols = list(partition.SENSITIVITY)
    return float(np.corrcoef(sa[cols].to_numpy().ravel(), sb[cols].to_numpy().ravel())[0, 1])


def misalignment(s_jit, what):
    x = sps.halfnorm(scale=s_jit)
    return {"within45": 100 * x.cdf(45), "mean": x.mean(), "median": x.median(), "p90": x.ppf(0.9)}[what]


_KAY = {}


def kay(key):
    """Kay et al.'s data, for the few claims recomputed from it."""
    if not _KAY:
        df = kay_data.load()
        _KAY["df"], _KAY["summary"] = df, kay_data.summary(df)
        a = kay_data.arrays(df)
        _KAY["rt0"] = {g: rotation_stage.rt0_slope_correlation(a[g][0])["r_rt0_slope"] for g in a}
        for alpha in (kay_data.ALPHA_KAY, 0.05):
            _KAY[f"boot{alpha}"] = detection.kay_replications(df, alpha)
    return _KAY[key]


@functools.lru_cache(maxsize=None)
def _error_factor_changes():
    raw = experiments.load_raw(RESULTS / "experiments" / "vertical_s25_raw.npz")
    rot = R.rep[R.rep.setting == "no_speed_spread"].set_index("rep")
    comp = pd.DataFrame([experiments.experiment_stats(r) for r in raw])
    d = np.concatenate([np.abs(rot[s].to_numpy() - comp[s].to_numpy()) for s in ("spearman_aph", "pearson_ctl")])
    flips = sum(int((np.sign(rot[s].to_numpy()) != np.sign(comp[s].to_numpy())).sum())
                for s in ("spearman_aph", "pearson_ctl"))
    per = {s: np.abs(rot[s].to_numpy() - comp[s].to_numpy()) for s in ("spearman_aph", "pearson_ctl")}
    return {"mean": max(float(v.mean()) for v in per.values()), "median": max(float(np.median(v)) for v in per.values()),
            "max": float(d.max()), "flips": flips}


def error_factor_change(how):
    """The error factor's effect on the window correlations over the 1000 experiments: the larger of the two
    correlations' mean or median absolute change, the largest change, and the number of sign changes."""
    return _error_factor_changes()[how]


# (where, what, printed, value) -- printed as in the preprint (a bound: "<1", ">99", "<=0.02"); value a function
DT = R.rot["rotation_stage"]
P = R.chosen["params"]
CLAIMS = [
    # ---- Stimuli, Method ------------------------------------------------------------------------------------------
    ("Stimuli", "figures excluded of 48", "6", lambda: len(R.bank["meta"]["excluded"])),
    ("Stimuli", "figures used", "42", lambda: len(R.bank["meta"]["figures"])),
    ("Stimuli", "same and mirror trials per figure and level", "1000", lambda: R.bank["meta"]["n_each"]),
    ("Stimuli", "spatial d', median over figures, s_jit 25", "2.90", lambda: float(d_prime(25, "spatial").median())),
    ("Stimuli", "visual d', median over figures, s_jit 25", "1.06", lambda: float(d_prime(25, "visual").median())),
    ("Stimuli", "spatial d' above visual d' for all figures at s_jit 25 (count)", "42",
     lambda: int((ratio(25) > 1).sum())),
    ("Method", "aphantasic participants per experiment", "91", lambda: kay_data.KAY_N["aphantasia"]),
    ("Method", "control participants per experiment", "107", lambda: kay_data.KAY_N["control"]),
    ("Method", "figures per participant", "12", lambda: Setting.figures_per_participant),
    ("Method", "trials per participant", "96", lambda: 4 * Setting.figures_per_participant * Setting.trials_per_figure),
    ("Method", "simulated experiments", "1000", lambda: len(ks())),
    ("Method / Results", "share of the parameter space with all four signs, s_jit 25", "94.0",
     lambda: pct(R.part[("vertical", 25)].all_signs)),
    # ---- Results: Table 4 and the text around it ----------------------------------------------------------------------
    *[(f"Table 4 / Results", f"{name}: {label}", printed, (lambda n=name, c=col: size(n, c)))
      for name, rows in (
          ("RT difference, all angles", (("Kay", "kay", "351"), ("model median", "model_median", "551"),
                                         ("model 2.5%", "model_lo95", "389"), ("model 97.5%", "model_hi95", "721"),
                                         ("p", "p", ".016"))),
          ("RT difference, 100-150", (("Kay", "kay", "513"), ("model median", "model_median", "554"),
                                      ("model 2.5%", "model_lo95", "338"), ("model 97.5%", "model_hi95", "774"),
                                      ("p", "p", ".74"))),
          ("accuracy difference, all angles", (("Kay", "kay", ".087"), ("model median", "model_median", ".102"),
                                               ("model 2.5%", "model_lo95", ".081"),
                                               ("model 97.5%", "model_hi95", ".121"), ("p", "p", ".15"))),
          ("accuracy difference, 100-150", (("Kay", "kay", ".107"), ("model median", "model_median", ".135"),
                                            ("model 2.5%", "model_lo95", ".106"), ("model 97.5%", "model_hi95", ".163"),
                                            ("p", "p", ".056"))),
          ("aphantasia r, Spearman", (("Kay", "kay", "-.33"), ("model median", "model_median", "-.23"),
                                      ("model 2.5%", "model_lo95", "-.41"), ("model 97.5%", "model_hi95", "-.03"),
                                      ("p", "p", ".27"))),
          ("controls r, Pearson", (("Kay", "kay", "+.36"), ("model median", "model_median", "+.19"),
                                   ("model 2.5%", "model_lo95", ".01"), ("model 97.5%", "model_hi95", "+.37"),
                                   ("p", "p", ".058"))),
          ("aphantasia b", (("Kay", "kay", "-198"), ("model median", "model_median", "-177"),
                            ("model 2.5%", "model_lo95", "-337"), ("model 97.5%", "model_hi95", "-28"),
                            ("p", "p", ".79"))),
          ("controls b", (("Kay", "kay", "+307"), ("model median", "model_median", "+157"),
                          ("model 2.5%", "model_lo95", "+9"), ("model 97.5%", "model_hi95", "+307"),
                          ("p", "p", ".052"))))
      for label, col, printed in rows],
    ("Table 4", "aphantasia Spearman r, comparison stage alone", "-.67", lambda: stat("no_speed_spread", "spearman_aph")),
    ("Table 4", "controls Pearson r, comparison stage alone", "+.49", lambda: stat("no_speed_spread", "pearson_ctl")),
    ("Results", "accuracy difference, all angles, Kay (percent)", "8.7", lambda: 100 * size("accuracy difference, all angles", "kay")),
    ("Results", "accuracy difference, all angles, model (percent)", "10.2",
     lambda: 100 * size("accuracy difference, all angles", "model_median")),
    ("Results", "the same, 2.5% (percent)", "8.1", lambda: 100 * size("accuracy difference, all angles", "model_lo95")),
    ("Results", "the same, 97.5% (percent)", "12.1", lambda: 100 * size("accuracy difference, all angles", "model_hi95")),
    ("Results", "comparison stage alone, aphantasia Spearman 2.5%", "-0.78",
     lambda: stat("no_speed_spread", "spearman_aph", "model_lo95")),
    ("Results", "comparison stage alone, aphantasia Spearman 97.5%", "-0.54",
     lambda: stat("no_speed_spread", "spearman_aph", "model_hi95")),
    ("Results", "comparison stage alone, controls Pearson 2.5%", "0.35",
     lambda: stat("no_speed_spread", "pearson_ctl", "model_lo95")),
    ("Results", "comparison stage alone, controls Pearson 97.5%", "0.62",
     lambda: stat("no_speed_spread", "pearson_ctl", "model_hi95")),
    # ---- Results: Table 5 and the text around it ----------------------------------------------------------------------
    *[("Table 5", f"Kay et al.'s {dv} {eff} F (as they report it)", printed,
       (lambda dv=dv, eff=eff: kay_data.KAY_REPORTED[dv][eff][0]))
      for dv, eff, printed in (("rt", "group", "13.5"), ("rt", "angle", "506.7"), ("rt", "interaction", "14.6"),
                               ("acc", "group", "22.8"), ("acc", "angle", "144.9"), ("acc", "interaction", "4.9"))],
    *[("Table 5", f"model {dv} {eff} F, {label}", printed, (lambda dv=dv, eff=eff, p=p: q(R.tests[f"{dv}_{eff}_F"], p)))
      for dv, eff, vals in (("rt", "group", ("40.6", "19.5", "70.5")), ("rt", "angle", ("392", "319", "475")),
                            ("rt", "interaction", ("0.6", "0.0", "4.3")), ("acc", "group", ("104", "59", "170")),
                            ("acc", "angle", ("259", "216", "311")), ("acc", "interaction", ("22.6", "11.4", "39.2")))
      for (label, p), printed in zip((("median", 0.5), ("2.5%", 0.025), ("97.5%", 0.975)), vals)],
    *[("Table 5", f"model {dv} d at {a} deg, {label}", printed, (lambda dv=dv, a=a, p=p: q(R.tests[f"{dv}_d_{a}"], p)))
      for dv, a, vals in (("rt", 0, (".80", ".60", "1.00")), ("rt", 50, (".80", ".57", "1.02")),
                          ("rt", 100, (".80", ".52", "1.08")), ("rt", 150, (".79", ".44", "1.16")),
                          ("acc", 0, (".59", ".44", ".75")), ("acc", 50, ("0.95", ".70", "1.23")),
                          ("acc", 100, ("1.33", ".98", "1.69")), ("acc", 150, ("1.70", "1.26", "2.18")))
      for (label, p), printed in zip((("median", 0.5), ("2.5%", 0.025), ("97.5%", 0.975)), vals)],
    *[("Table 5", f"Kay et al.'s {dv} d at {a} deg", printed, (lambda dv=dv, j=j: kay_data.KAY_REPORTED[dv]["by_angle_d"][j]))
      for dv, vals in (("rt", (".22", ".29", ".62", ".77")), ("acc", (".32", ".58", ".72", ".71")))
      for j, (a, printed) in enumerate(zip(kay_data.ANGLES, vals))],
    *[("Table 5", f"same conclusion: {test}", printed, (lambda t=test: repro(t)))
      for test, printed in (("rt_group", "100"), ("rt_angle", "100"), ("rt_interaction", "4"), ("rt_at_0", "<1"),
                            ("rt_at_50", "<1"), ("rt_at_100", ">99"), ("rt_at_150", "97"), ("acc_group", "100"),
                            ("acc_angle", "100"), ("acc_interaction", "100"), ("acc_at_0", "3"), ("acc_at_50", "100"),
                            ("acc_at_100", "100"), ("acc_at_150", "100"))],
    ("Results", "Kay et al.'s conclusions reproduced in at least 96% of the experiments (count)", "10",
     lambda: sum(repro(t) >= 95.5 for t, _ in kay_tests.outcomes(_kay_row()))),
    ("Results", "RT interaction: share of experiments significant ('only 8%')", "8",
     lambda: pct(R.tests.rt_interaction_p < kay_tests.ALPHA)),
    ("Results", "accuracy at 0 deg: share of experiments non-significant, as Kay et al.'s ('only 3%')", "3",
     lambda: repro("acc_at_0")),
    ("Table 5 / Results", "detected: aphantasia, alpha .0125", "36", lambda: 100 * detection.model_rates(ks(), kay_data.ALPHA_KAY)[0]),
    ("Table 5 / Results", "detected: controls, alpha .0125", "28", lambda: 100 * detection.model_rates(ks(), kay_data.ALPHA_KAY)[1]),
    ("Table 5 / Results", "detected: both, alpha .0125", "11", lambda: 100 * detection.model_rates(ks(), kay_data.ALPHA_KAY)[2]),
    ("Results", "detected: aphantasia, alpha .05", "59", lambda: 100 * detection.model_rates(ks(), 0.05)[0]),
    ("Results", "detected: controls, alpha .05", "52", lambda: 100 * detection.model_rates(ks(), 0.05)[1]),
    ("Results", "detected: both, alpha .05", "30", lambda: 100 * detection.model_rates(ks(), 0.05)[2]),
    ("Table 5 / Results", "replications from Kay et al.'s participants: aphantasia, alpha .0125", "74",
     lambda: 100 * kay(f"boot{kay_data.ALPHA_KAY}")[0]),
    ("Results", "the same: controls", "92", lambda: 100 * kay(f"boot{kay_data.ALPHA_KAY}")[1]),
    ("Table 5 / Results", "the same: both", "68", lambda: 100 * kay(f"boot{kay_data.ALPHA_KAY}")[2]),
    ("Results", "the same at alpha .05: aphantasia", "86", lambda: 100 * kay("boot0.05")[0]),
    ("Results", "the same at alpha .05: controls", "98", lambda: 100 * kay("boot0.05")[1]),
    ("Results", "the same at alpha .05: both", "84", lambda: 100 * kay("boot0.05")[2]),
    ("Table 5", "Kay et al.'s aphantasia Spearman p", ".001", lambda: kay("summary")["groups"]["aphantasia"]["spearman_p"]),
    ("Table 5", "Kay et al.'s controls Pearson p", "<.001", lambda: kay("summary")["groups"]["control"]["pearson_p"]),
    ("Discussion", "share of the parameter space with all four signs", "94", lambda: pct(R.part[("vertical", 25)].all_signs)),
    # ---- Model: the drift, the rotation stage, individual differences ---------------------------------------------------
    ("Model", "visual route's image size (px)", "160", lambda: R.bank["meta"]["image_size"]),
    ("Model", "d_ref", "2.90", lambda: drift_form.d_ref(R.bank, 25)),
    ("Model", "non-decision time, mean (ms)", "520", lambda: 1000 * Setting.t0),
    ("Model", "non-decision time, SD (ms)", "65", lambda: 1000 * Setting.t0_sd),
    ("Model", "bound separation a", "2.4", lambda: Setting.a),
    ("Model", "diffusion noise s", "1", lambda: Setting.s),
    ("Model", "time step (ms)", "3", lambda: 1000 * Setting.dt),
    ("Model", "rho (ms/deg)", "8.5", lambda: DT["rho"]),
    ("Model", "rho0 (ms)", "693", lambda: DT["rho0"]),
    ("Model", "k0", "0.32", lambda: DT["k0"]),
    ("Model", "k1 (/deg)", "0.0040", lambda: DT["k1"]),
    ("Model", "sigma_phi", "0.61", lambda: DT["sigma_phi"]),
    ("Model", "sigma_psi", "0.53", lambda: DT["sigma_psi"]),
    ("Model", "error factor at 0 deg", "0.32", lambda: DT["k0"]),
    ("Model", "error factor at 150 deg", "0.92", lambda: DT["k0"] + DT["k1"] * 150),
    ("Model", "r(RT at 0 deg, slope) in Kay et al.'s aphantasia group", "0.03", lambda: kay("rt0")["aphantasia"]),
    ("Model", "the same in controls", "<0.01", lambda: kay("rt0")["control"]),
    ("Model", "the error factor's change of r: on average", "0.005", lambda: error_factor_change("mean")),
    ("Model", "the error factor's change of r: largest", "0.02", lambda: error_factor_change("max")),
    ("Model", "the error factor's sign changes (count)", "0", lambda: error_factor_change("flips")),
    ("Model", "trial-to-trial variability: increase of the RT SD (%, largest)", "<2",
     lambda: max(rotation_stage.trial_variability(kay("summary"), g, 3)[2] for g in kay_data.GROUPS)),
    # ---- Appendix: calibration, misalignment, criteria ------------------------------------------------------------------
    ("Appendix B", "spatial d' above visual d' at every level (count of figure x level)", "168",
     lambda: int(sum((ratio(s) > 1).sum() for s in (20, 25, 30, 35)))),
    ("Appendix B", "median d' ratio, s_jit 25", "2.8", lambda: float(ratio(25).median())),
    ("Appendix B", "median d' ratio across s_jit 20-35: smallest ('2.8-2.9')", "2.8",
     lambda: min(float(ratio(s).median()) for s in (20, 25, 30, 35))),
    ("Appendix B", "median d' ratio across s_jit 20-35: largest", "2.9",
     lambda: max(float(ratio(s).median()) for s in (20, 25, 30, 35))),
    ("Appendix B", "representative setting's mean visual unreliability", "3.39", lambda: P["unreliability_mean"]),
    ("Appendix B", "the same, SD", "8.71", lambda: P["unreliability_sd"]),
    *[("Appendix B, misalignment table", f"rotation error N(0, {s}^2): {label}", printed,
       (lambda s=s, w=w: misalignment(s, w)))
      for s, vals in ((25, ("93", "20", "17", "41")), (30, ("87", "24", "20", "49")))
      for (label, w), printed in zip((("within +/-45 deg (%)", "within45"), ("mean absolute", "mean"),
                                       ("median absolute", "median"), ("90th percentile absolute", "p90")), vals)],
    ("Appendix", "Pearson and Spearman agree in sign (%, the smaller of the two groups)", ">99",
     lambda: min(pct(np.sign(ks()[f"pearson_{s}"]) == np.sign(ks()[f"spearman_{s}"])) for s in ("aph", "ctl"))),
    # ---- Appendix: the parameter table, the search, the selection ------------------------------------------------------
    *[("Parameter table", f"representative {name}", printed, (lambda n=name: P[n]))
      for name, printed in (("ability_mean", "4.11"), ("ability_sd", "2.68"), ("reliance_mean", "0.06"),
                            ("reliance_sd", "2.39"), ("unreliability_mean", "3.39"), ("unreliability_sd", "8.71"))],
    *[("Parameter table", f"range of {name}, {end}", printed, (lambda n=name, i=i: box_range(n)[i]))
      for name, lo, hi in (("ability_mean", "0.5", "6"), ("ability_sd", "0", "5"), ("reliance_mean", "0", "3"),
                           ("reliance_sd", "0", "5"), ("unreliability_mean", "1", "10"), ("unreliability_sd", "0", "10"))
      for i, (end, printed) in enumerate((("lower", lo), ("upper", hi)))],
    ("Parameter table", "d_ref", "2.90", lambda: drift_form.d_ref(R.bank, 25)),
    ("Parameter table", "rho (ms/deg)", "8.5", lambda: DT["rho"]),
    ("Parameter table", "rho0 (ms)", "693", lambda: DT["rho0"]),
    ("Parameter table", "k0", "0.32", lambda: DT["k0"]),
    ("Parameter table", "k1 (/deg)", "0.0040", lambda: DT["k1"]),
    ("Parameter table", "sigma_phi", "0.61", lambda: DT["sigma_phi"]),
    ("Parameter table", "sigma_psi", "0.53", lambda: DT["sigma_psi"]),
    ("Appendix", "the spread of visual unreliability: upper end of the box", "10", lambda: box_range("unreliability_sd")[1]),
    ("Appendix", "partition: settings in each part of the box", "1024", lambda: partition.N_SETTINGS),
    ("Appendix", "partition: settings", "2048", lambda: len(R.part[("vertical", 25)])),
    ("Appendix", "partition: participants per group", "500", lambda: partition.M),
    ("Appendix", "magnitude target: RT difference (ms)", "513", lambda: kay("summary")["rt_gap"]),
    ("Appendix", "magnitude target: accuracy difference", "0.107", lambda: kay("summary")["acc_gap"]),
    ("Appendix", "magnitude target: aphantasia b (ms)", "-198", lambda: kay("summary")["groups"]["aphantasia"]["b"]),
    ("Appendix", "magnitude target: controls b (ms)", "307", lambda: kay("summary")["groups"]["control"]["b"]),
    ("Appendix", "accuracy band half-width", "0.05", lambda: criteria.ACC_GAP_TOL),
    ("Appendix", "accuracy band in standard errors (about)", "~2.5", lambda: criteria.ACC_GAP_TOL / kay("summary")["acc_gap_se"]),
    ("Appendix", "search: settings screened in each part of the box", "8192", lambda: search.N_SCREEN),
    ("Appendix", "search: settings screened in total", "16384", lambda: 2 * search.N_SCREEN),
    ("Appendix", "search: participants per group in the screen", "30", lambda: search.M_SCREEN),
    ("Appendix", "search: settings kept", "50", lambda: search.SHORTLIST),
    ("Appendix", "search: experiments per kept setting", "100", lambda: search.REPS),
    ("Appendix", "search: participants per group in the large run", "1500", lambda: search.M_BIG),
    ("Appendix", "selection: detection weight", "0.6", lambda: selection.WEIGHTS["detection"]),
    ("Appendix", "selection: magnitude weight", "0.4", lambda: selection.WEIGHTS["magnitude"]),
    ("Appendix", "the figure's experiment: central band of the means (%)", "80",
     lambda: 100 * (experiments.TYPICAL_BAND[1] - experiments.TYPICAL_BAND[0])),
    ("Appendix", "the figure's experiment: central band of the window differences (%)", "50",
     lambda: 100 * (experiments.TYPICAL_WINDOW_BAND[1] - experiments.TYPICAL_WINDOW_BAND[0])),
    # ---- Appendix: the partition, its table, the ablation, the random axis ----------------------------------------------
    ("Appendix", "all four signs, s_jit 25 (%)", "94.0", lambda: pct(R.part[("vertical", 25)].all_signs)),
    ("Appendix", "the same, count", "1926", lambda: int(R.part[("vertical", 25)].all_signs.sum())),
    ("Appendix", "95% interval, lower, s_jit 25", "92.9", lambda: share_ci(("vertical", 25), 0)),
    ("Appendix", "95% interval, upper, s_jit 25", "95.0", lambda: share_ci(("vertical", 25), 1)),
    ("Appendix", "all four signs, s_jit 30 (%)", "95.2", lambda: pct(R.part[("vertical", 30)].all_signs)),
    ("Appendix", "95% interval, lower, s_jit 30", "94.2", lambda: share_ci(("vertical", 30), 0)),
    ("Appendix", "95% interval, upper, s_jit 30", "96.1", lambda: share_ci(("vertical", 30), 1)),
    ("Appendix", "aphantasia slower in every setting (%)", "100", lambda: pct(R.part[("vertical", 25)].rt_gap > 0)),
    ("Appendix", "settings without higher accuracy in aphantasia (%)", "0.4", lambda: pct(R.part[("vertical", 25)].acc_gap <= 0)),
    ("Appendix", "the same, count ('the nine exceptions')", "9", lambda: int((R.part[("vertical", 25)].acc_gap <= 0).sum())),
    ("Appendix", "of them, mean visual unreliability below 2.3 (count, 'eight')", "8",
     lambda: int((R.part[("vertical", 25)].query("acc_gap <= 0").unreliability_mean < 2.3).sum())),
    ("Appendix", "of them, mean ability below 1 (count)", "5",
     lambda: int((R.part[("vertical", 25)].query("acc_gap <= 0").ability_mean < 1).sum())),
    ("Appendix", "their reversed accuracy differences, at most", "0.021",
     lambda: float(-R.part[("vertical", 25)].query("acc_gap <= 0").acc_gap.min())),
    ("Appendix", "settings without the aphantasia correlation", "59", lambda: int((R.part[("vertical", 25)].minus_r_aph <= 0).sum())),
    ("Appendix", "of them, ability SD below 1 (count)", "58",
     lambda: int((R.part[("vertical", 25)].query("minus_r_aph <= 0").ability_sd < 1).sum())),
    ("Appendix", "settings without the controls' correlation", "59", lambda: int((R.part[("vertical", 25)].r_ctl <= 0).sum())),
    ("Appendix", "of them, reliance SD below 1 (count)", "47",
     lambda: int((R.part[("vertical", 25)].query("r_ctl <= 0").reliance_sd < 1).sum())),
    ("Appendix", "of them, ability SD above 3 (count)", "41",
     lambda: int((R.part[("vertical", 25)].query("r_ctl <= 0").ability_sd > 3).sum())),
    *[("Partition table", f"pattern {pat}, s_jit {s} (%)", printed, (lambda pat=pat, s=s: pattern_share("vertical", s, pat)))
      for pat, v25, v30 in (("++++", "94.0", "95.2"), ("++-+", "2.8", "2.8"), ("+++-", "2.7", "1.9"),
                            ("+-++", "0.2", "0"), ("+-+-", "0.2", "<0.1"), ("+--+", "<0.1", "<0.1"))
      for s, printed in ((25, v25), (30, v30))],
    *[("Partition table", f"the other 10 patterns, s_jit {s} (%)", "0",
       (lambda s=s: 100 - sum(pattern_share("vertical", s, p) for p in ("++++", "++-+", "+++-", "+-++", "+-+-", "+--+"))))
      for s in (25, 30)],
    ("Appendix", "random axis: all four signs, s_jit 19 (%)", "94.1", lambda: pct(R.part[("random", 19)].all_signs)),
    ("Appendix", "random axis: all four signs, s_jit 24 (%)", "94.6", lambda: pct(R.part[("random", 24)].all_signs)),
    ("Appendix", "sensitivity matrices, vertical 25 against random 19", "0.998",
     lambda: sensitivity_r(("vertical", 25), ("random", 19))),
    *[("Ablation table", f"{variant}: {group} r, {label}", printed, (lambda v=variant, c=col, p=p: ablation_r(v, c, p)))
      for variant, col, vals in (("all", "r_aph", ("-.58", "-.72", "-.09")), ("all", "r_ctl", ("+.42", "+.20", "+.58")),
                                 ("without reliance variation", "r_ctl", ("+.36", "+.02", "+.48")),
                                 ("without unreliability variation", "r_ctl", ("+.34", "+.04", "+.51")),
                                 ("without either visual-route variation", "r_ctl", ("-.01", "-.13", "+.06")),
                                 ("without ability variation", "r_aph", ("+.01", "-.05", "+.06")),
                                 ("without ability variation", "r_ctl", ("+.59", "+.37", "+.68")))
      for group in [{"r_aph": "aphantasia", "r_ctl": "controls"}[col]]
      for (label, p), printed in zip((("median", None), ("10th percentile", 0.1), ("90th percentile", 0.9)), vals)],
    *[("Ablation text", f"{variant}: {group} r, median", printed, (lambda v=variant, c=col: ablation_r(v, c)))
      for variant, col, group, printed in (("all", "r_aph", "aphantasia", "-0.58"),
                                           ("without ability variation", "r_aph", "aphantasia", "+0.01"),
                                           ("all", "r_ctl", "controls", "0.42"),
                                           ("without either visual-route variation", "r_ctl", "controls", "-0.01"),
                                           ("without reliance variation", "r_ctl", "controls", "0.36"),
                                           ("without unreliability variation", "r_ctl", "controls", "0.34"))],
    # ---- Appendix C: the drift form ------------------------------------------------------------------------------------
    ("Appendix C", "d_ref", "2.90", lambda: drift_form.d_ref(R.bank, 25)),
    ("Appendix C", "drift form: settings", "256", lambda: R.drift.setting.nunique()),
    ("Appendix C", "all four signs at every k >= 0 (%, smallest)", ">=90",
     lambda: min(100 * drift_row(k)[1].mean() for k in (0.0, 0.5, 1.0, 1.5, 2.0))),
    *[("Drift-form table", f"k = {k}: {label}", printed, fn)
      for k, vals in ((-2.0, ("0.0", "0.0", "1.5", "58.2", "45.3", "100.0", "0.4", "4", "-.001", "-.56", "-.56")),
                      (-1.5, ("0.0", "0.0", "1.5", "77.7", "41.4", "98.8", "0.8", "12", "-.002", "-.57", "-.55")),
                      (-1.0, ("3.9", "2.1", "7.0", "97.7", "71.5", "98.4", "6.2", "61", ".008", "-.56", "-.50")),
                      (-0.5, ("51.6", "45.5", "57.6", "100.0", "94.9", "97.7", "54.7", "284", ".068", "-.58", ".03")),
                      (0.0, ("90.2", "86.0", "93.3", "100.0", "99.6", "96.1", "94.5", "615", ".146", "-.59", ".37")),
                      (0.5, ("95.3", "92.0", "97.3", "100.0", "99.6", "97.3", "98.4", "852", ".198", "-.59", ".40")),
                      (1.0, ("98.8", "96.6", "99.6", "100.0", "100.0", "99.6", "99.2", "964", ".213", "-.59", ".36")),
                      (1.5, ("95.7", "92.5", "97.6", "100.0", "100.0", "98.8", "96.5", "990", ".222", "-.57", ".30")),
                      (2.0, ("94.5", "91.0", "96.7", "100.0", "100.0", "100.0", "94.5", "988", ".222", "-.54", ".26")))
      for (label, fn), printed in zip((
          ("all four signs (%)", lambda k=k: 100 * drift_row(k)[1].mean()),
          ("95% interval, lower", lambda k=k: drift_ci(k, 0)),
          ("95% interval, upper", lambda k=k: drift_ci(k, 1)),
          ("aphantasia slower (%)", lambda k=k: pct(drift_row(k)[0].rt_gap > 0)),
          ("aphantasia more accurate (%)", lambda k=k: pct(drift_row(k)[0].acc_gap > 0)),
          ("aphantasia r < 0 (%)", lambda k=k: pct(drift_row(k)[0].r_aph < 0)),
          ("controls r > 0 (%)", lambda k=k: pct(drift_row(k)[0].r_ctl > 0)),
          ("median RT difference (ms)", lambda k=k: float(drift_row(k)[0].rt_gap.median())),
          ("median accuracy difference", lambda k=k: float(drift_row(k)[0].acc_gap.median())),
          ("median aphantasia r", lambda k=k: float(drift_row(k)[0].r_aph.median())),
          ("median controls r", lambda k=k: float(drift_row(k)[0].r_ctl.median()))), vals)],
]
NEEDS_KAY_WORDS = ("Kay et al.'s aphantasia Spearman p", "Kay et al.'s controls Pearson p", "replications from",
                   "the same: controls", "the same: both", "the same at alpha", "r(RT at 0 deg", "the same in controls",
                   "trial-to-trial", "magnitude target", "band in standard errors", "conclusions reproduced")
# claims the code shows to be worded inaccurately: what the preprint says against what the results give
KNOWN = {}


_KAY_ROW = {}


def _kay_row():
    if not _KAY_ROW:
        a = kay_data.arrays(kay("df"))
        _KAY_ROW["row"] = kay_tests.all_tests(a["aphantasia"][0], a["control"][0], a["aphantasia"][1], a["control"][1])
    return _KAY_ROW["row"]


def check(printed, value):
    """Does `value` round to `printed`, satisfy the printed bound, or (printed "~x", "about x") lie within 5% of x?"""
    m = re.fullmatch(r"(<=|>=|<|>|~)?([+-]?)(\d*)(?:\.(\d+))?", printed)
    bound, sign, whole, frac = m.groups()
    target = float(Decimal(f"{sign}{whole or '0'}.{frac or '0'}"))
    if bound == "~":
        return abs(value - target) <= 0.05 * abs(target)
    if bound:
        return {"<": value < target, ">": value > target, "<=": value <= target, ">=": value >= target}[bound]
    half = 0.5 * 10 ** -len(frac or "")
    return abs(value - target) <= half + 1e-12


def main():
    lines, failed, known, skipped = [], 0, 0, 0
    for where, what, printed, fn in CLAIMS:
        if not KAY and any(w in what for w in NEEDS_KAY_WORDS):
            lines.append(f"skipped   {where:28s} {what}: {printed}   (needs Kay et al.'s data)")
            skipped += 1
            continue
        value = float(fn())
        ok = check(printed, value)
        if ok:
            status = "ok"
        elif what in KNOWN:
            status = "KNOWN"
            known += 1
        else:
            status = "MISMATCH"
            failed += 1
        lines.append(f"{status:9s} {where:28s} {what}: printed {printed}, computed {value:.6g}"
                     + (f"   [{KNOWN[what]}]" if status == "KNOWN" else ""))
    n = len(CLAIMS)
    head = (f"{n} numbers in the preprint checked against the results: {n - failed - known - skipped} ok, "
            f"{known} known wording issues, {failed} mismatches, {skipped} skipped (no Kay et al. data)")
    text = "\n".join([head, ""] + lines)
    write_text(RESULTS / "paper_numbers.txt", text)
    print(text)
    sys.exit(1 if failed else 0)


if __name__ == "__main__":
    main()
