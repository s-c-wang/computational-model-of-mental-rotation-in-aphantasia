"""
verify_heavy.py -- recompute a slice of every heavy step from scratch and compare it with the shipped results, value
for value (about half an hour on 8 cores, against about 10 hours for the full run):

    the 1000 simulated experiments at s_jit 25        all of them (the comparison stage, every participant)
    the search's screen at s_jit 25                   its first 64 settings
    the partition at s_jit 25                         its first 32 settings, 500 participants per group
    the ablation                                      its first 8 settings
    the drift form, with and without the anchor       its first 4 settings

    python tools/verify_heavy.py [--workers 8]
"""
import argparse
import json
import os
import subprocess
import sys
import tempfile
import time
from pathlib import Path

import numpy as np
import pandas as pd

from mrmodel import banks, experiments, search
from mrmodel.files import read_csv, write_csv
from mrmodel.paths import RESULTS
from mrmodel.population import Setting

ROOT = Path(__file__).resolve().parents[1]


def same_rows(label, new, old, key):
    """Every value of `new`'s rows equals the shipped rows with the same key (exact; NaN equals NaN)."""
    old = old.set_index(key).loc[new.set_index(key).index]
    new = new.set_index(key)[old.columns]
    a, b = new.to_numpy(object), old.to_numpy(object)
    equal = (a == b) | (pd.isna(a) & pd.isna(b))
    print(f"  {'identical' if equal.all() else 'DIFFERENT'}  {label}: {len(new)} rows x {len(old.columns)} columns",
          flush=True)
    return bool(equal.all())


def main():
    ap = argparse.ArgumentParser(description=__doc__.strip().splitlines()[0])
    ap.add_argument("--workers", type=int, default=None)
    args = ap.parse_args()
    ok = []
    bank_path = banks.path_for("vertical")
    t = time.time()

    chosen = json.loads((RESULTS / "selection" / "vertical_s25.json").read_text(encoding="utf-8"))
    raw = experiments.simulate(bank_path, 25, Setting.from_params(chosen["params"]), 1000, args.workers)
    z = np.load(RESULTS / "experiments" / "vertical_s25_raw.npz")
    same = all(np.array_equal(np.stack([r[g][j] for r in raw]), z[f"{v}_{g}"], equal_nan=True)
               for g in ("aphantasia", "control") for j, v in enumerate(("rt", "acc")))
    print(f"  {'identical' if same else 'DIFFERENT'}  the 1000 experiments' comparison stage ({time.time() - t:.0f} s)",
          flush=True)
    ok.append(same)

    with tempfile.TemporaryDirectory() as tmp:
        tmp = Path(tmp)
        # the screens: written and read back as the pipeline does, so the comparison is of the files' values
        for label, n, m, seed, shipped in (("the search's screen", 64, 30, 0, RESULTS / "search" / "vertical" / "stage1_s25.csv"),
                                           ("the partition", 32, 500, 1, RESULTS / "partition" / "vertical_s25.csv")):
            df = search.screen(bank_path, 25, n, m, seed=seed, workers=args.workers)
            write_csv(df, tmp / "screen.csv")
            new, old = read_csv(tmp / "screen.csv"), read_csv(shipped)
            ok.append(same_rows(f"{label}, first {n} settings ({time.time() - t:.0f} s)", new,
                                old[[c for c in new.columns]], "setting"))

        # the ablation and the drift form: their scripts, on a copy of the inputs they read
        for sub in ("partition", "selection", "banks"):
            (tmp / "results" / sub).mkdir(parents=True)
        for f in ("partition/vertical_s25.csv", "banks/vertical.json"):
            (tmp / "results" / f).write_bytes((RESULTS / f).read_bytes())
        env = {**os.environ, "MRMODEL_RESULTS": str(tmp / "results"), "PYTHONIOENCODING": "utf-8"}
        workers = ["--workers", str(args.workers)] if args.workers else []
        runs = (("09_ablation.py", ["--settings", "8"], "ablation/vertical_s25.csv", ["setting", "variant"]),
                ("10_drift_form.py", ["--settings", "4"], "drift_form/vertical_s25.csv", ["setting", "k"]),
                ("10_drift_form.py", ["--settings", "4", "--no-anchor"], "drift_form/vertical_s25_noanchor.csv",
                 ["setting", "k"]))
        for script, extra, out, key in runs:
            subprocess.run([sys.executable, str(ROOT / "analyses" / script), *extra, *workers], env=env, check=True,
                           capture_output=True)
            new, old = read_csv(tmp / "results" / out), read_csv(RESULTS / out)
            ok.append(same_rows(f"{out} ({time.time() - t:.0f} s)", new, old[[c for c in new.columns if c in old]], key))
    print(f"\n{'ALL SLICES IDENTICAL' if all(ok) else 'SOME SLICES DIFFER'} ({time.time() - t:.0f} s)")
    sys.exit(0 if all(ok) else 1)


if __name__ == "__main__":
    main()
