"""
population.py -- simulated participants and groups (the comparison stage).

Each participant draws, once:
    ability g          ~ TN(ability_mean, ability_sd; [0.05, inf))            both groups
    unreliability kappa ~ TN(unreliability_mean, unreliability_sd; [1, inf))  controls
    reliance alpha     ~ TN(reliance_mean, reliance_sd; [0, inf))             controls
    non-decision time  t0 ~ N(0.52 s, 0.065 s)
    12 of the 42 figures, at random
and is then tested at every angle on those figures, as in Kay et al. (2024): each figure once as 'same' and once as
'mirror' per angle, 24 trials per angle. A trial draws one paired (spatial, visual) readout of its kind from the
figure's bank (banks.py) and runs model.py's decision on it. Aphantasic participants have no visual route.

The comparison stage has no rotation time and no angle-dependent errors: the shared rotation stage
(rotation_stage.py) adds both to the simulated experiments. Within the comparison stage the angle only labels the
conditions, so each angle is a fresh set of trials on the participant's figures.

The order of the random draws (ability; unreliability and reliance; t0; the figures; then the trials) is part of
the model's definition: it fixes every simulated number for a given seed.
"""
from dataclasses import asdict, dataclass

import numpy as np

from .kay_data import KAY_FIGURES
from .model import DRIFT_EXPONENT, DRIFT_SCALE, diffuse, drift_spatial, drift_visual, read_visual
from .stats import trunc_normal

GROUPS = ("aphantasia", "control")
PARAMETERS = ("ability_mean", "ability_sd", "reliance_mean", "reliance_sd", "unreliability_mean", "unreliability_sd")


@dataclass(frozen=True)
class Setting:
    """A model setting: the six searched parameters and the fixed constants (seconds for times)."""
    ability_mean: float
    ability_sd: float
    reliance_mean: float
    reliance_sd: float
    unreliability_mean: float
    unreliability_sd: float
    a: float = 2.4                       # diffusion boundary
    s: float = 1.0                       # diffusion noise
    dt: float = 0.003                    # time step
    max_t: float = 8.0                   # decision deadline
    t0: float = 0.52                     # non-decision time, mean
    t0_sd: float = 0.065                 # non-decision time, SD across participants
    ability_min: float = 0.05            # ability's truncation point
    figures_per_participant: int = KAY_FIGURES
    trials_per_figure: int = 2           # one 'same' and one 'mirror' per angle
    drift_exponent: float = DRIFT_EXPONENT   # the drift form (model.py): k = 0 in the model
    drift_scale: float = DRIFT_SCALE         # 1 / D_REF

    @classmethod
    def from_params(cls, params, **fixed):
        """A Setting from a mapping holding (at least) the six PARAMETERS."""
        return cls(**{p: float(params[p]) for p in PARAMETERS}, **fixed)

    def params(self):
        return {p: getattr(self, p) for p in PARAMETERS}

    def as_dict(self):
        return asdict(self)


def simulate_participant(level, figures, setting, ability, unreliability, reliance, has_visual, t0, rng):
    """One participant's trials at one angle on their `figures` -> {acc, rt (mean correct RT, ms; NaN if no trial
    was correct)}. `level`: the bank at the imprecision level in use ({figure: entry}, banks.py)."""
    k_exp, scale = setting.drift_exponent, setting.drift_scale
    half = setting.trials_per_figure // 2
    n_trials = len(figures) * setting.trials_per_figure
    rts = np.empty(n_trials); correct = np.empty(n_trials, bool)
    k = 0
    for fid in figures:
        entry = level[fid]
        cal_s, cal_v, readouts = entry["spatial"], entry["visual"], entry["readouts"]
        d_s = cal_s["d_prime"]
        d_v = cal_v["d_prime"] / unreliability
        for kind in ("same", "mirror"):
            bank_s, bank_v = readouts[f"{kind}_spatial"], readouts[f"{kind}_visual"]
            for _ in range(half):
                i = int(rng.integers(len(bank_s)))
                v = drift_spatial(bank_s[i], cal_s, d_s, ability, k_exp, scale)
                if has_visual:
                    f_v = read_visual(bank_v[i], cal_v["sigma"], unreliability, rng)
                    v = v + reliance * drift_visual(f_v, cal_v, d_v, k_exp, scale)
                t_dec, chose_mirror = diffuse(v, setting.a, setting.s, setting.dt, setting.max_t, rng)
                rts[k] = t0 * 1000.0 + t_dec * 1000.0
                correct[k] = (chose_mirror == (kind == "mirror"))
                k += 1
    return {"acc": float(correct.mean()), "rt": float(rts[correct].mean()) if correct.any() else float("nan")}


def simulate_group(group, bank, s_jit, setting, angles, n, rng):
    """n participants of `group` ('aphantasia' or 'control'), each tested at every angle -> a list of
    {ability, unreliability, reliance, t0 (s), figures, by_angle: {angle: {acc, rt}}}."""
    level, all_figures = bank["levels"][str(int(s_jit))], bank["meta"]["figures"]
    has_visual = group == "control"
    out = []
    for _ in range(n):
        ability = trunc_normal(setting.ability_mean, setting.ability_sd, setting.ability_min, rng)
        if has_visual:
            unreliability = trunc_normal(setting.unreliability_mean, setting.unreliability_sd, 1.0, rng)
            reliance = trunc_normal(setting.reliance_mean, setting.reliance_sd, 0.0, rng)
        else:
            unreliability, reliance = 1.0, 0.0
        t0 = setting.t0 + setting.t0_sd * rng.standard_normal()
        figures = [str(f) for f in rng.permutation(all_figures)[:setting.figures_per_participant]]
        by_angle = {angle: simulate_participant(level, figures, setting, ability, unreliability, reliance,
                                                has_visual, t0, rng) for angle in angles}
        out.append({"ability": ability, "unreliability": unreliability, "reliance": reliance, "t0": t0,
                    "figures": figures, "by_angle": by_angle})
    return out
