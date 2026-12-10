"""
experiments.py -- simulated experiments of Kay et al.'s design and size, and their statistics.

An experiment: 91 aphantasic and 107 control participants (Kay et al.'s N after exclusions), each tested on 12 figures
at 0/50/100/150 deg (population.simulate_group); experiment i uses the seed 20261008 + i. The comparison stage's
per-participant means then pass through the shared rotation stage (rotation_stage.py), fitted once to the group means
of all the experiments, with the speed factors of experiment i drawn from the seeds 20261008 + 7e6 + i (psi) and
+ 8e6 + i (phi). Every statistic is computed twice:

    kay_speed_spread   the fitted speed factors: the between-participant RT spread matches Kay et al.'s
    no_speed_spread    psi = phi = 1: the comparison stage's own spread (the rotation stage's constants unchanged)

For each experiment, experiment_stats() computes Kay et al.'s statistics: group means per angle, the window
correlations (Pearson and Spearman; the window accuracy rounded as in kay_data.window, so equal accuracies stay tied),
b, the group differences, and whether each correlation is detected (aphantasia Spearman r < 0, controls Pearson r > 0,
each at alpha = .0125).
"""
import hashlib
import json
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats as sps

from . import banks, kay_data, rotation_stage
from .population import GROUPS, simulate_group

ANGLES = kay_data.ANGLES
WIN = [ANGLES.index(a) for a in kay_data.WINDOW]          # the columns of 100 and 150 deg
SHORT = {"aphantasia": "aph", "control": "ctl"}
SEED0 = 20261008
SPEED_SEED, RATE_SEED = 7_000_000, 8_000_000
SETTINGS = ("no_speed_spread", "kay_speed_spread")
DETECTIONS = ("opposite_signs", "detected_aph", "detected_ctl", "detected_both")

_BANK = _S_JIT = _SETTING = None


def _init(bank_path, s_jit, setting):
    global _BANK, _S_JIT, _SETTING
    _BANK, _S_JIT, _SETTING = banks.load(bank_path), s_jit, setting


def _one_experiment(rep):
    """Experiment `rep` -> {group: (RT, accuracy)}, each participants x angles."""
    rng = np.random.default_rng(SEED0 + rep)
    out = {}
    for g in GROUPS:
        subs = simulate_group(g, _BANK, _S_JIT, _SETTING, ANGLES, kay_data.KAY_N[g], rng)
        out[g] = (np.array([[s["by_angle"][a]["rt"] for a in ANGLES] for s in subs], float),
                  np.array([[s["by_angle"][a]["acc"] for a in ANGLES] for s in subs], float))
    return out


def simulate(bank_path, s_jit, setting, reps, workers=None):
    """Experiments 0 .. reps-1 (the comparison stage) -> a list of {group: (RT, accuracy)}."""
    with ProcessPoolExecutor(max_workers=workers, initializer=_init, initargs=(str(bank_path), s_jit, setting)) as ex:
        return list(ex.map(_one_experiment, range(reps), chunksize=4))


def raw_key(bank_path, s_jit, setting, reps):
    """What a saved simulation was made from: the bank's content hash, the level, the setting, the count and seeds."""
    return {"bank_sha256": hashlib.sha256(Path(bank_path).read_bytes()).hexdigest(), "s_jit": int(s_jit),
            "setting": setting.as_dict(), "reps": int(reps), "seed0": SEED0, "n": kay_data.KAY_N}


def save_raw(path, raw, key):
    """Save the comparison stage of every experiment (each group's RT and accuracy), with `key`, the inputs that
    made it (load_raw checks it)."""
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(path, key=json.dumps(key), **{f"{v}_{g}": np.stack([r[g][j] for r in raw])
                                                       for g in GROUPS for j, v in enumerate(("rt", "acc"))})


def load_raw(path, key=None):
    """A saved simulation; with `key`, None unless it was made from the same inputs."""
    if not Path(path).exists():
        return None
    z = np.load(path, allow_pickle=False)
    if key is not None and json.loads(str(z["key"])) != json.loads(json.dumps(key)):
        return None
    return [{g: (z[f"rt_{g}"][i], z[f"acc_{g}"][i]) for g in GROUPS} for i in range(len(z["rt_aphantasia"]))]


# ------------------------------------------------------------------------------------------------ the rotation stage
def fit_rotation_stage(raw, kay):
    """The rotation stage's constants from the experiments' group means and Kay et al.'s summary -> (constants, fit
    details: the comparison stage's group means and the fitted RT SDs)."""
    model_rt = {g: np.nanmean(np.stack([r[g][0] for r in raw]), axis=(0, 1)) for g in GROUPS}
    model_acc = {g: np.mean(np.stack([r[g][1] for r in raw]), axis=(0, 1)) for g in GROUPS}
    c = rotation_stage.fit_constants(model_rt, model_acc, kay, ANGLES)
    raw_var = {}
    for g in GROUPS:
        w = [np.nanmean(r[g][0][:, WIN], axis=1) for r in raw]
        raw_var[g] = (float(np.mean([np.nanvar(r[g][0][:, 0], ddof=1) for r in raw])),
                      float(np.mean([x.var(ddof=1) for x in w])))
    s_psi, s_phi, fitted = rotation_stage.fit_spreads(raw_var, kay, c["rho"], c["rho0"], kay_data.WINDOW)
    c.update(s_psi=s_psi, s_phi=s_phi, sigma_psi=rotation_stage.factor_sd(s_psi),
             sigma_phi=rotation_stage.factor_sd(s_phi))
    return c, {"model_rt": model_rt, "model_acc": model_acc, "window_rt_sd_fitted": {g: fitted[g][1] for g in GROUPS},
               "rt0_sd_fitted": {g: fitted[g][0] for g in GROUPS}}


def observe_experiment(r, c, i, spread=True):
    """Experiment i of the comparison stage through the rotation stage (spread=False: psi = phi = 1)."""
    rng_psi = np.random.default_rng(SEED0 + SPEED_SEED + i)
    rng_phi = np.random.default_rng(SEED0 + RATE_SEED + i)
    s_psi, s_phi = (c["s_psi"], c["s_phi"]) if spread else (0.0, 0.0)
    return {g: rotation_stage.observe(r[g][0], r[g][1], ANGLES, c, s_psi, s_phi, rng_psi, rng_phi) for g in GROUPS}


# ------------------------------------------------------------------------------------------------ statistics
def _corr(x, y, fn):
    m = np.isfinite(x) & np.isfinite(y)
    r = fn(x[m], y[m])
    return float(r.statistic), float(r.pvalue)


def experiment_stats(obs, alpha=kay_data.ALPHA_KAY):
    """Kay et al.'s statistics for one experiment {group: (RT, accuracy)}."""
    row, win = {}, {}
    for g in GROUPS:
        rt, acc = obs[g]
        s = SHORT[g]
        for j, a in enumerate(ANGLES):
            row[f"rt_{s}_{a}"] = float(np.nanmean(rt[:, j]))
            row[f"acc_{s}_{a}"] = float(np.mean(acc[:, j]))
            row[f"sd_acc_{s}_{a}"] = float(np.std(acc[:, j], ddof=1))
        rw, aw = np.nanmean(rt[:, WIN], axis=1), np.round(acc[:, WIN].mean(axis=1), kay_data.ACC_DECIMALS)
        win[g] = (rw, aw)
        row[f"pearson_{s}"], row[f"pearson_p_{s}"] = _corr(rw, aw, sps.pearsonr)
        row[f"spearman_{s}"], row[f"spearman_p_{s}"] = _corr(rw, aw, sps.spearmanr)
        row[f"sd_rt_{s}"] = float(np.nanstd(rw, ddof=1))
        row[f"sd_acc_{s}"] = float(np.std(aw, ddof=1))
        row[f"b_{s}"] = row[f"pearson_{s}"] * row[f"sd_rt_{s}"]
    row["rt_gap"] = float(np.nanmean(win["aphantasia"][0]) - np.nanmean(win["control"][0]))
    row["acc_gap"] = float(win["aphantasia"][1].mean() - win["control"][1].mean())
    for a in ANGLES:
        row[f"rt_gap_{a}"] = row[f"rt_aph_{a}"] - row[f"rt_ctl_{a}"]
        row[f"acc_gap_{a}"] = row[f"acc_aph_{a}"] - row[f"acc_ctl_{a}"]
    row["opposite_signs"] = (row["pearson_aph"] < 0) and (row["pearson_ctl"] > 0)
    row["detected_aph"] = (row["spearman_aph"] < 0) and (row["spearman_p_aph"] < alpha)
    row["detected_ctl"] = (row["pearson_ctl"] > 0) and (row["pearson_p_ctl"] < alpha)
    row["detected_both"] = row["detected_aph"] and row["detected_ctl"]
    return row


def kay_reference(kay):
    """Kay et al.'s values under experiment_stats' names."""
    ref = {}
    for g in GROUPS:
        k, s = kay["groups"][g], SHORT[g]
        for j, a in enumerate(ANGLES):
            ref[f"rt_{s}_{a}"] = k["rt_by_angle"][j]
            ref[f"acc_{s}_{a}"] = k["acc_by_angle"][j]
            ref[f"sd_acc_{s}_{a}"] = k["acc_se_by_angle"][j] * np.sqrt(k["n"])
        ref[f"pearson_{s}"], ref[f"spearman_{s}"] = k["pearson_r"], k["spearman_r"]
        ref[f"sd_rt_{s}"], ref[f"b_{s}"] = k["win_rt_sd"], k["b"]
        ref[f"sd_acc_{s}"] = k["win_acc_sd"]
    ref["rt_gap"], ref["acc_gap"] = kay["rt_gap"], kay["acc_gap"]
    for j, a in enumerate(ANGLES):
        ref[f"rt_gap_{a}"] = kay["rt_gap_by_angle"][j]
        ref[f"acc_gap_{a}"] = kay["acc_gap_by_angle"][j]
    return ref


def replicate_rows(raw, c):
    """Kay et al.'s statistics for every experiment, under both speed settings: one row per setting x experiment."""
    rows = []
    for setting in SETTINGS:
        for i, r in enumerate(raw):
            obs = observe_experiment(r, c, i, spread=setting == "kay_speed_spread")
            rows.append({"setting": setting, "rep": i, **experiment_stats(obs)})
    return pd.DataFrame(rows)


def summarize(rep_df, ref):
    """Per setting and statistic: the median and central 95% (2.5th-97.5th percentiles) across experiments, Kay et
    al.'s value and the share of experiments at or below it; and the share of experiments detecting each correlation."""
    rows = []
    for setting, d in rep_df.groupby("setting", sort=False):
        for k, kv in ref.items():
            x = d[k].to_numpy(float)
            x = x[np.isfinite(x)]
            rows.append({"setting": setting, "statistic": k, "model_median": float(np.median(x)),
                         "model_lo95": float(np.quantile(x, 0.025)), "model_hi95": float(np.quantile(x, 0.975)),
                         "kay": float(kv), "kay_percentile": float((x <= kv).mean())})
        for k in DETECTIONS:
            rows.append({"setting": setting, "statistic": f"P({k})", "model_median": float(d[k].mean())})
    return pd.DataFrame(rows)


# ------------------------------------------------------------------------------------------------ the figure's example
TYPICAL_BAND = (0.10, 0.90)
TYPICAL_WINDOW_BAND = (0.25, 0.75)


def typical_rep(ks, rule="representative"):
    """Which experiment the figures show, from the kay_speed_spread rows `ks` of the replicates. Among the experiments
    whose group means and differences at every angle lie within the 10th-90th percentiles across experiments, and whose
    window RT and accuracy differences lie within the 25th-75th, the one whose within-group correlations (aphantasia
    Spearman and Pearson, controls Pearson) are closest to their medians (sum of squared z-scores). If none qualifies:
    the experiment whose aphantasia Spearman and controls Pearson are closest to their medians (rule 'correlations')."""
    if rule == "correlations":
        dist = (ks.spearman_aph - ks.spearman_aph.median()) ** 2 + (ks.pearson_ctl - ks.pearson_ctl.median()) ** 2
        return int(ks.loc[dist.idxmin(), "rep"])

    def inside(cols, band):
        keep = np.ones(len(ks), bool)
        for c in cols:
            keep &= ks[c].between(ks[c].quantile(band[0]), ks[c].quantile(band[1])).to_numpy()
        return keep

    per_angle = [f"{v}_{g}_{a}" for v in ("rt", "acc") for g in ("aph", "ctl") for a in ANGLES] + \
                [f"{v}_gap_{a}" for v in ("rt", "acc") for a in ANGLES]
    keep = inside(per_angle, TYPICAL_BAND) & inside(["rt_gap", "acc_gap"], TYPICAL_WINDOW_BAND)
    if not keep.any():
        return typical_rep(ks, "correlations")
    corr = ["spearman_aph", "pearson_aph", "pearson_ctl"]
    z = (ks.loc[keep, corr] - ks[corr].median()) / ks[corr].std()
    return int(ks.loc[(z ** 2).sum(axis=1).idxmin(), "rep"])
