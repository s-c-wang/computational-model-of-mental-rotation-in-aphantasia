"""
search.py -- the three-stage search for settings that reproduce Kay et al.'s pattern, at one imprecision level.

  1. Screen: every setting of the parameter box (below), 30 participants per group, all four angles, every criterion
     recorded (criteria.py). A setting passes if all four signs hold.
  2. Of those that pass, the 50 closest to Kay et al.'s magnitudes (most of the four bands hit, then the highest mean
     standardized depth inside them) are each simulated 100 times at Kay et al.'s N (91 / 107), at 100 and 150 deg:
     the share of experiments in which each sign, and all four, hold.
  3. The same 50, once each with 1500 participants per group (asym_*: the signs and b with little sampling noise).

The parameter box. The original box is DESIGN's ranges (the spread of unreliability up to 5), sampled by the first
8192 settings of a scrambled Sobol design (seed 0; ids 0-8191). The paper extends it with ADDED, the spread of
unreliability from 5 to 10 at the same density: 8192 more settings from a second design (seed 2; ids 8192-16383) over
the same ranges otherwise. (The best-fitting settings of the drift form k = 0 pressed against the original box's
upper limit of that spread; the first version of the paper, git tag v1-nov2026, used the original box alone.) The
partition (partition.py) screens a second pair of designs (seeds 1 and 3) with 500 participants per group.

Each Sobol design is 7-dimensional. Its 6th dimension is the visual route's angle sensitivity omega_I of an earlier
version of the model, which the paper fixes at 0. The release draws the same designs and discards that dimension, so
the settings, and their ids, are the paper's.

Each setting's random numbers come from its own seed (task_seed, by id), so results do not depend on the number of
processes.
"""
import functools
import time
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import pandas as pd
from scipy.stats import qmc

from . import banks, criteria
from .files import write_csv, write_text
from .kay_data import ANGLES, KAY_N, WINDOW
from .population import PARAMETERS, Setting, simulate_group

# the design's dimensions, in order; None is the discarded omega_I (bounds kept as drawn)
DESIGN = (("ability_mean", (0.5, 6.0)), ("ability_sd", (0.0, 5.0)), ("reliance_mean", (0.0, 3.0)),
          ("reliance_sd", (0.0, 5.0)), ("unreliability_mean", (1.0, 10.0)), (None, (1.5, 7.5)),
          ("unreliability_sd", (0.0, 5.0)))
BOUNDS = {name: b for name, b in DESIGN if name is not None}
assert tuple(BOUNDS) == PARAMETERS
ADDED = {"unreliability_sd": (5.0, 10.0)}               # the range added to the original box, at the same density
LEVELS = (25, 30)                                        # the vertical-axis levels the paper searched
N_SCREEN, M_SCREEN, REPS, M_BIG, SHORTLIST = 8192, 30, 100, 1500, 50     # N_SCREEN settings per part of the box
SEED, ADDED_SEED = 0, 2                                  # the Sobol designs of the original box and of the added range
SEED_OFFSETS = {"screen": 0, "replicates": 500_000, "big": 900_000}
BOX_RECORD = {"original": {p: list(b) for p, b in BOUNDS.items()}, "added": {p: list(b) for p, b in ADDED.items()},
              "settings_per_part": N_SCREEN, "design_seeds": [SEED, ADDED_SEED]}


def design(n, seed):
    """The first n settings of the scrambled Sobol design over the original box -> a list of {parameter: value}."""
    return design_in(n, seed, {})


def design_in(n, seed, bounds):
    """The first n settings of a scrambled Sobol design over DESIGN's ranges, with some replaced ({name: (lo, hi)})."""
    sampler = qmc.Sobol(d=len(DESIGN), scramble=True, seed=seed)
    m = max(1, int(np.ceil(np.log2(max(n, 1)))))
    u = sampler.random_base2(m=m)[:n]
    lims = [bounds.get(name, b) if name is not None else b for name, b in DESIGN]
    scaled = qmc.scale(u, [lo for lo, _ in lims], [hi for _, hi in lims])
    return [{name: row[j] for j, (name, _) in enumerate(DESIGN) if name is not None} for row in scaled]


def box(n, seed, added_seed):
    """The whole parameter box as [(id, params)]: the original box's n settings (ids 0..n-1, design `seed`), then the
    added range's n (ids n..2n-1, design `added_seed`)."""
    return ([(i, p) for i, p in enumerate(design(n, seed))]
            + [(n + i, p) for i, p in enumerate(design_in(n, added_seed, ADDED))])


def in_original_box(setting_ids, n):
    """Which of these settings belong to the original box (ids below n)."""
    return np.asarray(setting_ids) < n


def task_seed(seed, setting_id, stage):
    """One setting's seed at one stage: 1 000 003 x the design seed + the setting's id + the stage's offset."""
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
    m = criteria.evaluate(aph, ctl, WINDOW, angles)
    return {**params, "setting": sid, **m, "all_signs": criteria.all_signs(m), "band_hits": criteria.band_hits(m),
            **criteria.group_means(aph, ctl, angles)}


def screen(bank_path, s_jit, settings, n_per_group, seed=SEED, workers=None, angles=ANGLES):
    """Stage 1 (and the partition): each setting [(id, params)] simulated once, with its own seed
    task_seed(seed, id) -> a DataFrame by setting id."""
    tasks = [(int(i), p, task_seed(seed, i, "screen")) for i, p in settings]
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


def replicates(bank_path, s_jit, settings, reps=REPS, seed=0, workers=None, angles=WINDOW):
    """Stage 2: each setting `reps` times at Kay et al.'s N."""
    return _per_setting(_replicates_one, "replicates", settings, bank_path, s_jit, seed, workers, reps=reps,
                        angles=angles)


def big(bank_path, s_jit, settings, n=M_BIG, seed=0, workers=None, angles=WINDOW):
    """Stage 3: each setting once, with n participants per group."""
    return _per_setting(_big_one, "big", settings, bank_path, s_jit, seed, workers, n=n, angles=angles)


def shortlist(passing, k=SHORTLIST):
    """The k settings closest to Kay et al.'s magnitudes: most bands hit, then the highest mean standardized depth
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


def summary(df1, pool, model, s_jit, n=N_SCREEN):
    """The screen's pass rate over the whole box and over each of its parts, and where the shortlist came from."""
    orig = in_original_box(df1["setting"], n)
    passed = df1["all_signs"].to_numpy(bool)
    rate = lambda m: f"{int(passed[m].sum())}/{int(m.sum())} = {100 * passed[m].mean():.1f}%"
    from_added = int((~in_original_box(pool["setting"], n)).sum())
    return (f"[{model} s_jit {s_jit}] the search's screen, {M_SCREEN} participants per group: all four signs in\n"
            f"   the whole box               {rate(np.ones(len(passed), bool))}\n"
            f"   the original box            {rate(orig)}   (the spread of unreliability up to 5; ids below {n})\n"
            f"   the added range             {rate(~orig)}   (that spread from 5 to 10)\n"
            f"shortlist: {len(pool)} settings, {from_added} of them from the added range; "
            f"{int(pool['asym_all_signs'].sum())}/{len(pool)} keep all four signs with {M_BIG} per group\n")


def run_level(model, s_jit, out_dir, n_settings=N_SCREEN, m_screen=M_SCREEN, reps=REPS, m_big=M_BIG,
              k=SHORTLIST, seed=SEED, added_seed=ADDED_SEED, workers=None):
    """The whole search at one level, over the whole box (2 x n_settings); writes stage1_s<level>.csv,
    stage2_s<level>.csv, pool_s<level>.csv (the certified settings with their stage-1, 2 and 3 results) and
    summary_s<level>.txt to out_dir."""
    out_dir.mkdir(parents=True, exist_ok=True)
    bank_path = banks.path_for(model)
    t = time.time()
    df1 = screen(bank_path, s_jit, box(n_settings, seed, added_seed), m_screen, seed, workers)
    write_csv(df1, out_dir / f"stage1_s{s_jit}.csv")
    passing = df1[df1["all_signs"]]
    print(f"[{model} s_jit {s_jit}] stage 1: {len(passing)}/{len(df1)} settings show all four signs "
          f"({time.time() - t:.0f} s)", flush=True)
    short = shortlist(passing, k)
    df2 = replicates(bank_path, s_jit, short, reps, seed, workers)
    write_csv(df2, out_dir / f"stage2_s{s_jit}.csv")
    df3 = big(bank_path, s_jit, short, m_big, seed, workers)
    pool = short.merge(df2, on="setting").merge(df3, on="setting")
    write_csv(pool, out_dir / f"pool_s{s_jit}.csv")
    print(f"[{model} s_jit {s_jit}] stages 2-3: {int(pool['asym_all_signs'].sum())}/{len(pool)} keep all four signs "
          f"with {m_big} per group ({time.time() - t:.0f} s)", flush=True)
    text = summary(df1, pool, model, s_jit, n_settings)
    write_text(out_dir / f"summary_s{s_jit}.txt", text)
    print(text, flush=True)
    return df1, df2, pool
