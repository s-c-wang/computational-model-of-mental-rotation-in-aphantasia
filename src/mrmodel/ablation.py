"""
ablation.py -- where the within-group correlations come from: across the partition's settings, each source of
individual differences is removed in turn, and both groups' r(RT, accuracy) (Pearson, 100-150 deg, the comparison
stage) is recorded.

Removing a source sets its spread to 0 with everyone at the population's actual mean. Ability, reliance and
unreliability are drawn from normals truncated below (at 0.05, 0 and 1), so their actual means exceed the mean
parameters when the spread is large; holding the actual mean removes the differences between people without moving
their average. Every variant of a setting and group uses the same seed (common random numbers).
"""
import numpy as np
from scipy.stats import truncnorm

from . import banks, criteria
from .kay_data import WINDOW
from .population import PARAMETERS, Setting, simulate_group

# (name, spreads set to 0, groups it applies to). Reliance and unreliability exist only in controls.
VARIANTS = (
    ("all", (), ("aphantasia", "control")),
    ("without reliance variation", ("reliance_sd",), ("control",)),
    ("without unreliability variation", ("unreliability_sd",), ("control",)),
    ("without either visual-route variation", ("reliance_sd", "unreliability_sd"), ("control",)),
    ("without ability variation", ("ability_sd",), ("aphantasia", "control")),
)
SPREADS = {"ability_sd": ("ability_mean", "ability_min"), "reliance_sd": ("reliance_mean", 0.0),
           "unreliability_sd": ("unreliability_mean", 1.0)}
M, SEED_BASE = 500, 7_000_000


def actual_mean(mu, sd, lo):
    """The mean of N(mu, sd) truncated below at lo (max(mu, lo) when sd is 0)."""
    if sd <= 0:
        return max(float(mu), float(lo))
    return float(truncnorm.mean((lo - mu) / sd, np.inf, loc=mu, scale=sd))


def variant_params(params, removed, ability_min=Setting.ability_min):
    """The setting's parameters with the `removed` spreads at 0 and their means at the population's actual mean."""
    out = dict(params)
    for sd_name in removed:
        mean_name, lo = SPREADS[sd_name]
        lo = ability_min if lo == "ability_min" else lo
        out[mean_name] = actual_mean(float(params[mean_name]), float(params[sd_name]), float(lo))
        out[sd_name] = 0.0
    return out


_BANK = _S_JIT = None


def _init(bank_path, s_jit):
    global _BANK, _S_JIT
    _BANK, _S_JIT = banks.load(bank_path), s_jit


def task(t):
    """(setting id, parameters, variant, group, n, seed) -> (setting id, variant, group, r, b)."""
    sid, params, variant, group, n, seed = t
    removed = dict((v[0], v[1]) for v in VARIANTS)[variant]
    setting = Setting.from_params(variant_params(params, removed))
    subs = simulate_group(group, _BANK, _S_JIT, setting, WINDOW, n, np.random.default_rng(seed))
    return sid, variant, group, criteria.r(subs), criteria.b(subs)


def tasks(partition, n=M):
    """Every setting x group x variant, with one seed per setting and group."""
    out = []
    for r in partition.itertuples():
        params = {p: float(getattr(r, p)) for p in PARAMETERS}
        for gi, group in enumerate(("aphantasia", "control")):
            seed = SEED_BASE + 10 * int(r.setting) + gi
            out += [(int(r.setting), params, name, group, n, seed) for name, _, groups in VARIANTS if group in groups]
    return out
