"""
drift_form.py -- does the pattern depend on the exact form of the drift? The model's drift is a route's evidence
divided by its effective discriminability, v = z / d~ (model.py). Here the exponent varies:

    v = z / d~^k * d_ref^(k - 1)

    k = 1     the model
    k = 0     the drift does not depend on reliability
    k < 0     more reliable evidence drives a larger drift; k = -2 sums the two routes' log-likelihood ratios
              (z d'^2), the reliability-weighted, Bayes-optimal combination

d_ref, the median spatial d' at the imprecision level, anchors the scale: a figure of median spatial discriminability
has the same drift at every k, so only the dependence on d' changes, not the overall speed of the decisions.
Without the anchor (v = z / d~^k), every k agrees at d' = 1 instead: all drifts are multiplied by d_ref^(1 - k),
which in a diffusion model is the same as a wider boundary and a different time unit, i.e. a change in caution.

For the first 256 settings of the partition (by id), both groups are simulated at each k (500 per group, 100-150 deg,
the same seed across k) and scored on the four signs, Pearson r in both groups.
"""
import numpy as np

from . import banks, criteria
from .population import GROUPS, PARAMETERS, Setting, simulate_group

K_GRID = (-2.0, -1.5, -1.0, -0.5, 0.0, 0.5, 1.0, 1.5, 2.0)
N_SETTINGS, M, SEED_BASE = 256, 500, 9_000_000


def d_ref(bank, s_jit):
    """The median spatial d' across the figures at this level."""
    level = bank["levels"][str(int(s_jit))]
    return float(np.median([level[f]["spatial"]["d_prime"] for f in bank["meta"]["figures"]]))


def scale(k, ref, anchor=True):
    return ref ** (k - 1.0) if anchor else 1.0


_BANK = _S_JIT = _D_REF = None


def _init(bank_path, s_jit):
    global _BANK, _S_JIT, _D_REF
    _BANK, _S_JIT = banks.load(bank_path), s_jit
    _D_REF = d_ref(_BANK, s_jit)


def task(t):
    """(setting id, parameters, k, n, seed, anchor) -> the four signs' margins, r and the group means."""
    sid, params, k, n, seed, anchor = t
    setting = Setting.from_params(params, drift_exponent=k, drift_scale=scale(k, _D_REF, anchor))
    aph, ctl = (simulate_group(g, _BANK, _S_JIT, setting, criteria.WINDOW, n, np.random.default_rng(seed + gi))
                for gi, g in enumerate(GROUPS))
    win = lambda subs, v: float(np.mean([np.mean([s["by_angle"][a][v] for a in criteria.WINDOW]) for s in subs]))
    return {"setting": sid, "k": k, "rt_gap": criteria.rt_gap(aph, ctl), "acc_gap": criteria.acc_gap(aph, ctl),
            "r_aph": criteria.r(aph), "r_ctl": criteria.r(ctl), "acc_aph": win(aph, "acc"),
            "acc_ctl": win(ctl, "acc"), "rt_aph": win(aph, "rt"), "rt_ctl": win(ctl, "rt")}


def tasks(partition, anchor=True, n_settings=N_SETTINGS, n=M):
    rows = partition.sort_values("setting").iloc[:n_settings]
    return [(int(r.setting), {p: float(getattr(r, p)) for p in PARAMETERS}, k, n, SEED_BASE + 10 * int(r.setting),
             anchor) for r in rows.itertuples() for k in K_GRID]
