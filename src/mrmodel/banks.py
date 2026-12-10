"""
banks.py -- the readout banks: for every used figure and imprecision level, 1000 'same' and 1000 'mirror' trials of
the two routes' readouts (readouts.py), and each route's calibration (calibration.py). The simulated participants draw
their trials from these banks (population.py).

A bank is built once per imprecision model (about an hour on 8 cores) and shipped as JSON in results/banks/:

    {"meta":   {"imprecision", "levels", "figures", "excluded", "n_each", "image_size", "seed", "decimals"},
     "levels": {"<s_jit>": {"<figure>": {"spatial":  {delta_mu, sigma, c, d_prime, d_prime_auc},
                                         "visual":   {...},
                                         "readouts": {"same_spatial": [...], "same_visual": [...],
                                                      "mirror_spatial": [...], "mirror_visual": [...]}}}}}

The readouts are stored rounded to 4 decimals and the model uses the rounded values; each route's calibration is
computed from the unrounded ones. Entry i of same_spatial and same_visual come from the same trial (likewise for
mirror), so a drawn trial keeps the two routes' readouts paired.

Each figure gets its own random stream, spawned in sorted-id order from one master seed, so a bank does not depend on
how many processes build it.
"""
import csv
import io
import json
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

from . import stimuli
from .calibration import calibrate
from .files import write_json, write_text
from .paths import RESULTS
from .readouts import IMPRECISION_MODELS, readout_trials

LEVELS = {"vertical": (20, 25, 30, 35), "random": (15, 19, 24, 28)}   # s_jit in degrees, difficulty-matched
N_EACH = 1000                     # trials of each kind per figure and level
IMAGE_SIZE = 160                  # px, the visual route's renders
SEED = 0
DECIMALS = 4
ROUTES = ("spatial", "visual")
KINDS = ("same", "mirror")
BANK_DIR = RESULTS / "banks"


def path_for(model):
    """The shipped readout bank of an imprecision model ('vertical' or 'random')."""
    return BANK_DIR / f"{model}.json"


_LIB = None


def _init_worker():
    global _LIB
    _LIB = stimuli.load_library()


def _build_figure(task):
    """One figure at every level -> (figure id, {level: entry}, calibration rows)."""
    fid, seed_seq, levels, n_each, size, model = task
    lib = _LIB if _LIB is not None else stimuli.load_library()
    figure, mirror = lib[fid]
    rng = np.random.default_rng(seed_seq)
    per_level, rows = {}, []
    for s_jit in levels:
        r = readout_trials(figure, mirror, s_jit, n_each, size, rng, model)
        entry = {route: calibrate(r[f"same_{route}"], r[f"mirror_{route}"]).as_dict() for route in ROUTES}
        entry["readouts"] = {f"{kind}_{route}": [round(float(x), DECIMALS) for x in r[f"{kind}_{route}"]]
                             for kind in KINDS for route in ROUTES}
        per_level[str(int(s_jit))] = entry
        rows += [{"figure": fid, "s_jit": int(s_jit), "route": route, **entry[route]} for route in ROUTES]
    return fid, per_level, rows


def build(model, levels=None, n_each=N_EACH, size=IMAGE_SIZE, seed=SEED, workers=None, figures=None):
    """Build the bank of one imprecision model -> (bank, calibration rows). `figures` limits the figure list (a quick
    look); `workers` = None uses every core, 1 builds in this process."""
    if model not in IMPRECISION_MODELS:
        raise ValueError(f"model must be one of {IMPRECISION_MODELS}")
    levels = LEVELS[model] if levels is None else tuple(levels)
    ids = stimuli.usable_ids()
    children = dict(zip(ids, np.random.default_rng(seed).spawn(len(ids))))
    ids = ids if figures is None else ids[:figures]
    tasks = [(fid, children[fid], levels, n_each, size, model) for fid in ids]
    bank = {"meta": {"imprecision": model, "levels": [int(s) for s in levels], "figures": ids,
                     "excluded": sorted(stimuli.excluded_ids()), "n_each": n_each, "image_size": size,
                     "seed": seed, "decimals": DECIMALS},
            "levels": {str(int(s)): {} for s in levels}}
    rows = []
    if workers == 1:
        results = map(_build_figure, tasks)
        ex = None
    else:
        ex = ProcessPoolExecutor(max_workers=workers, initializer=_init_worker)
        results = ex.map(_build_figure, tasks)
    try:
        for i, (fid, per_level, figure_rows) in enumerate(results, 1):
            for level, entry in per_level.items():
                bank["levels"][level][fid] = entry
            rows += figure_rows
            print(f"  [{i:>2}/{len(ids)}] {fid}", flush=True)
    finally:
        if ex is not None:
            ex.shutdown()
    return bank, rows


def save(bank, path):
    """Write a bank as JSON (floats as their shortest exact text, so loading gives the same numbers)."""
    write_json(bank, path, compact=True)


def load(model_or_path):
    """A bank by imprecision model name ('vertical', 'random') or path."""
    path = path_for(model_or_path) if model_or_path in IMPRECISION_MODELS else Path(model_or_path)
    return json.loads(Path(path).read_text(encoding="utf-8"))


def write_calibration_csv(rows, path):
    """One row per figure, level and route: the calibration constants."""
    cols = ["figure", "s_jit", "route", "d_prime", "delta_mu", "sigma", "c", "d_prime_auc"]
    buf = io.StringIO()
    w = csv.DictWriter(buf, fieldnames=cols, lineterminator="\n")
    w.writeheader()
    w.writerows({k: r[k] for k in cols} for r in rows)
    write_text(path, buf.getvalue())
