"""
search.py -- the three-stage search for settings that reproduce Kay et al.'s pattern, at one imprecision level.

  1. Screen: the first 8192 settings of a scrambled Sobol design over BOUNDS (seed 0), 30 participants per group, all
     four angles, every criterion recorded (criteria.py). A setting passes if all four signs hold.
  2. Of those that pass, the 50 closest to Kay et al.'s magnitudes (most of the four bands hit, then the highest mean
     standardised depth inside them) are each simulated 100 times at Kay et al.'s N (91 / 107), at 100 and 150 deg:
     the share of experiments in which each sign, and all four, hold.
  3. The same 50, once each with 1500 participants per group (asym_*: the signs and b with little sampling noise).

The Sobol design is 7-dimensional. Its 6th dimension is the visual route's angle sensitivity omega_I of an earlier
version of the model, which the paper fixes at 0. The release draws the same design and discards that dimension, so the
settings, and their ids, are the paper's (the representative setting is id 7632). The partition (partition.py) is the
screen of a second design (seed 1) with 500 participants per group.

Each setting's random numbers come from its own seed (task_seed), so results do not depend on the number of processes.
"""
import functools
import time
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import pandas as pd
from scipy.stats import qmc

from . import banks, criteria
from .population import PARAMETERS, Setting, simulate_group

KAY_N = {"aphantasia": 91, "control": 107}
# the design's dimensions, in order; None is the discarded omega_I (bounds kept as drawn)
DESIGN = (("ability_mean", (0.5, 6.0)), ("ability_sd", (0.0, 5.0)), ("reliance_mean", (0.0, 3.0)),
          ("reliance_sd", (0.0, 5.0)), ("unreliability_mean", (1.0, 10.0)), (None, (1.5, 7.5)),
          ("unreliability_sd", (0.0, 5.0)))
BOUNDS = {name: b for name, b in DESIGN if name is not None}
assert tuple(BOUNDS) == PARAMETERS
LEVELS = {"vertical": (25, 30), "random": (19, 24)}      # the levels the paper searched
N_SCREEN, M_SCREEN, REPS, M_BIG, SHORTLIST = 8192, 30, 100, 1500, 50
SEED_OFFSETS = {"screen": 0, "replicates": 500_000, "big": 900_000}


def design(n, seed):
    """The first n settings of the scrambled Sobol design -> a list of {parameter: value}."""
    sampler = qmc.Sobol(d=len(DESIGN), scramble=True, seed=seed)
    m = max(1, int(np.ceil(np.log2(max(n, 1)))))
    u = sampler.random_base2(m=m)[:n]
    scaled = qmc.scale(u, [b[0] for _, b in DESIGN], [b[1] for _, b in DESIGN])
    return [{name: row[j] for j, (name, _) in enumerate(DESIGN) if name is not None} for row in scaled]


def task_seed(seed, setting_id, stage):
    return int(seed) * 1_000_003 + int(setting_id) + SEED_OFFSETS[stage]


_BANK = _S_JIT = None


def _init(bank_path, s_jit):
    global _BANK, _S_JIT
    _BANK, _S_JIT = banks.load(bank_path), s_jit


def _pool(bank_path, s_jit, workers):
    return ProcessPoolExecutor(max_workers=workers, initializer=_init, initargs=(str(bank_path), s_jit))


def _groups(params, n_aph, n_ctl, angles, rng):
    setting = Setting.from_params(params)
    return (simulate_group("aphantasia", _BANK, _S_JIT, setting, angles, n_aph, rng),
            simulate_group("control", _BANK, _S_JIT, setting, angles, n_ctl, rng))


def _screen_one(task, n, angles):
    sid, params, seed = task
    aph, ctl = _groups(params, n, n, angles, np.random.default_rng(seed))
    m = criteria.evaluate(aph, ctl, criteria.WINDOW, angles)
    return {**params, "setting": sid, **m, "all_signs": criteria.all_signs(m), "band_hits": criteria.band_hits(m),
            **criteria.group_means(aph, ctl, angles)}


def screen(bank_path, s_jit, n_settings, n_per_group, seed=0, workers=None, angles=criteria.ANGLES):
    """Stage 1 (and the partition): every setting of the design, one simulation each -> a DataFrame by setting id."""
    tasks = [(i, p, task_seed(seed, i, "screen")) for i, p in enumerate(design(n_settings, seed))]
    with _pool(bank_path, s_jit, workers) as ex:
        rows = list(ex.map(functools.partial(_screen_one, n=n_per_group, angles=angles), tasks, chunksize=8))
    return pd.DataFrame(rows).sort_values("setting").reset_index(drop=True)


def _replicates_one(task, reps, angles):
    sid, params, seed = task
    hits = dict.fromkeys(criteria.SIGNS, 0)
    joint = 0
    extra = {k: [] for k in ("b_aph", "b_ctl", "sd_rt_aph", "sd_rt_ctl")}
    for r in range(reps):
        aph, ctl = _groups(params, KAY_N["aphantasia"], KAY_N["control"], angles, np.random.default_rng(seed + r))
        m = {"rt_gap": criteria.rt_gap(aph, ctl, angles), "acc_gap": criteria.acc_gap(aph, ctl, angles),
             "minus_r_aph": criteria.minus_r_aph(aph, angles), "r_ctl": criteria.r_ctl(ctl, angles)}
        for k, v in m.items():
            hits[k] += v > 0
        joint += all(v > 0 for v in m.values())
        extra["b_aph"].append(criteria.b(aph, angles))
        extra["b_ctl"].append(criteria.b(ctl, angles))
        extra["sd_rt_aph"].append(criteria.rt_sd(aph, angles))
        extra["sd_rt_ctl"].append(criteria.rt_sd(ctl, angles))
    return {"setting": sid, **{f"p_{k}": hits[k] / reps for k in criteria.SIGNS}, "p_all_signs": joint / reps,
            **{f"rep_{k}": float(np.nanmean(v)) for k, v in extra.items()}}


def _big_one(task, n, angles):
    sid, params, seed = task
    aph, ctl = _groups(params, n, n, angles, np.random.default_rng(seed))
    m = {"rt_gap": criteria.rt_gap(aph, ctl, angles), "acc_gap": criteria.acc_gap(aph, ctl, angles),
         "minus_r_aph": criteria.minus_r_aph(aph, angles), "r_ctl": criteria.r_ctl(ctl, angles)}
    return {"setting": sid, **{f"asym_{k}": v for k, v in m.items()}, "asym_all_signs": all(v > 0 for v in m.values()),
            "asym_b_aph": criteria.b(aph, angles), "asym_b_ctl": criteria.b(ctl, angles),
            "asym_sd_rt_aph": criteria.rt_sd(aph, angles), "asym_sd_rt_ctl": criteria.rt_sd(ctl, angles)}


def _per_setting(fn, stage, settings, bank_path, s_jit, seed, workers, **kw):
    tasks = [(int(r.setting), {p: getattr(r, p) for p in PARAMETERS}, task_seed(seed, int(r.setting), stage))
             for r in settings.itertuples()]
    with _pool(bank_path, s_jit, workers) as ex:
        return pd.DataFrame(list(ex.map(functools.partial(fn, **kw), tasks, chunksize=1)))


def replicates(bank_path, s_jit, settings, reps=REPS, seed=0, workers=None, angles=criteria.WINDOW):
    """Stage 2: each setting `reps` times at Kay et al.'s N."""
    return _per_setting(_replicates_one, "replicates", settings, bank_path, s_jit, seed, workers, reps=reps,
                        angles=angles)


def big(bank_path, s_jit, settings, n=M_BIG, seed=0, workers=None, angles=criteria.WINDOW):
    """Stage 3: each setting once, with n participants per group."""
    return _per_setting(_big_one, "big", settings, bank_path, s_jit, seed, workers, n=n, angles=angles)


def shortlist(passing, k=SHORTLIST):
    """The k settings closest to Kay et al.'s magnitudes: most bands hit, then the highest mean standardised depth
    inside the four bands (each band z-scored across the passing settings)."""
    if len(passing) <= k:
        return passing
    m = passing[list(criteria.BANDS)]
    hits = (m > 0).sum(axis=1)
    sd = m.std(axis=0).replace(0.0, np.nan)
    depth = ((m - m.mean(axis=0)) / sd).fillna(0.0).mean(axis=1)
    order = pd.DataFrame({"hits": hits, "depth": depth}, index=passing.index) \
        .sort_values(["hits", "depth"], ascending=False)
    return passing.loc[order.index[:k]]


def run_level(model, s_jit, out_dir, n_settings=N_SCREEN, m_screen=M_SCREEN, reps=REPS, m_big=M_BIG,
              k=SHORTLIST, seed=0, workers=None):
    """The whole search at one level; writes stage1_s<level>.csv, stage2_s<level>.csv and pool_s<level>.csv (the
    certified settings with their stage-1, 2 and 3 results) to out_dir."""
    out_dir.mkdir(parents=True, exist_ok=True)
    bank_path = banks.path_for(model)
    t = time.time()
    df1 = screen(bank_path, s_jit, n_settings, m_screen, seed, workers)
    df1.to_csv(out_dir / f"stage1_s{s_jit}.csv", index=False)
    passing = df1[df1["all_signs"]]
    print(f"[{model} s_jit {s_jit}] stage 1: {len(passing)}/{len(df1)} settings show all four signs "
          f"({time.time() - t:.0f} s)", flush=True)
    short = shortlist(passing, k)
    df2 = replicates(bank_path, s_jit, short, reps, seed, workers)
    df2.to_csv(out_dir / f"stage2_s{s_jit}.csv", index=False)
    df3 = big(bank_path, s_jit, short, m_big, seed, workers)
    pool = short.merge(df2, on="setting").merge(df3, on="setting")
    pool.to_csv(out_dir / f"pool_s{s_jit}.csv", index=False)
    print(f"[{model} s_jit {s_jit}] stages 2-3: {int(pool['asym_all_signs'].sum())}/{len(pool)} keep all four signs "
          f"with {m_big} per group ({time.time() - t:.0f} s)", flush=True)
    return df1, df2, pool
