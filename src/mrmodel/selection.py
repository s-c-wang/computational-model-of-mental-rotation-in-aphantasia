"""
selection.py -- the representative setting: of the search's certified pool (search.py, stage 3 with all four signs),
the setting with the highest score

    score = 0.6 detection + 0.4 magnitude

    detection  the chance that one experiment of Kay et al.'s size finds both within-group correlations significant
               (alpha = .0125, in Kay's directions): detection.power for each group, with the correlation the setting
               would show given Kay et al.'s RT spread, r = b / SD(RT), using b from stage 3; the product of the two;
               divided by the pool's highest
    magnitude  the mean closeness to Kay et al. of the RT gap, the two b and the accuracy gap (stage 3): 1 at Kay's
               value, 0.5 at the edge of the band (+/- 2 SE; accuracy +/- .05), 0 at twice that distance. These are
               the comparison stage's values; for the accuracy gap that is before the rotation stage's error factor,
               which shrinks it (criteria.py)

The chosen setting is then simulated at Kay et al.'s N with five fixed seeds (101-105), as a check.
"""
import numpy as np

from . import criteria, detection
from .kay_data import (KAY_ACC_GAP, KAY_B_APH, KAY_B_APH_SE, KAY_B_CTL, KAY_B_CTL_SE, KAY_N, KAY_RT_GAP,
                       KAY_RT_GAP_SE, WINDOW)
from .population import GROUPS, PARAMETERS, Setting, simulate_group

WEIGHTS = {"detection": 0.6, "magnitude": 0.4}
CHECK_SEEDS = (101, 102, 103, 104, 105)


def _closeness(x, target, half_width):
    """1 at the target, 0.5 at target +/- half_width, 0 at twice that distance."""
    return (1.0 - (x - target).abs() / (2.0 * half_width)).clip(0, 1)


def detection_probabilities(pool, kay):
    """(aphantasia, controls): each setting's chance that a Kay-sized experiment detects the correlation."""
    sd = {g: kay["groups"][g]["win_rt_sd"] for g in GROUPS}
    n = {g: kay["groups"][g]["n"] for g in GROUPS}
    p_aph = np.array([detection.power(float(np.clip(-b / sd["aphantasia"], -.99, .99)), n["aphantasia"])
                      for b in pool["asym_b_aph"]])
    p_ctl = np.array([detection.power(float(np.clip(b / sd["control"], -.99, .99)), n["control"])
                      for b in pool["asym_b_ctl"]])
    return p_aph, p_ctl


def score(pool, kay):
    """The certified settings (asym_all_signs) scored and sorted best first."""
    d = pool[pool["asym_all_signs"].astype(bool)].reset_index(drop=True)
    d["p_aph"], d["p_ctl"] = detection_probabilities(d, kay)
    d["p_both"] = d["p_aph"] * d["p_ctl"]
    d["s_detection"] = d["p_both"] / max(float(d["p_both"].max()), 1e-12)
    k = criteria.BAND_SE
    d["s_rt_gap"] = _closeness(d["asym_rt_gap"], KAY_RT_GAP, k * KAY_RT_GAP_SE)
    d["s_b_aph"] = _closeness(d["asym_b_aph"], KAY_B_APH, k * KAY_B_APH_SE)
    d["s_b_ctl"] = _closeness(d["asym_b_ctl"], KAY_B_CTL, k * KAY_B_CTL_SE)
    d["s_acc_gap"] = _closeness(d["asym_acc_gap"], KAY_ACC_GAP, criteria.ACC_GAP_TOL)
    d["s_magnitude"] = d[["s_rt_gap", "s_b_aph", "s_b_ctl", "s_acc_gap"]].mean(axis=1)
    d["score"] = WEIGHTS["detection"] * d["s_detection"] + WEIGHTS["magnitude"] * d["s_magnitude"]
    return d.sort_values("score", ascending=False).reset_index(drop=True)


def check(bank, s_jit, params, seeds=CHECK_SEEDS, n=None):
    """The setting simulated at Kay et al.'s N (or n per group) at 100 and 150 deg, once per seed -> {statistic:
    [value per seed]}: r in each group, the RT and accuracy gaps, b in each group."""
    setting = Setting.from_params(params)
    out = {k: [] for k in ("r_aph", "r_ctl", "rt_gap", "acc_gap", "b_aph", "b_ctl")}
    for s in seeds:
        rng = np.random.default_rng(s)
        aph = simulate_group("aphantasia", bank, s_jit, setting, WINDOW, n or KAY_N["aphantasia"], rng)
        ctl = simulate_group("control", bank, s_jit, setting, WINDOW, n or KAY_N["control"], rng)
        out["r_aph"].append(-criteria.minus_r_aph(aph))
        out["r_ctl"].append(criteria.r_ctl(ctl))
        out["rt_gap"].append(criteria.rt_gap(aph, ctl))
        out["acc_gap"].append(criteria.acc_gap(aph, ctl))
        out["b_aph"].append(criteria.b(aph))
        out["b_ctl"].append(criteria.b(ctl))
    return out


def record(scored, model, s_jit, check_result, seeds=CHECK_SEEDS):
    """The chosen setting as a JSON-able record."""
    top = scored.iloc[0]
    return {"imprecision": model, "s_jit": int(s_jit), "weights": WEIGHTS, "setting": int(top.setting),
            "score": float(top.score), "params": {p: float(top[p]) for p in PARAMETERS},
            "asym": {k: float(top[k]) for k in top.index if k.startswith("asym_") and k != "asym_all_signs"},
            "check_seeds": list(seeds), "check": {k: [float(x) for x in v] for k, v in check_result.items()}}
