"""
verify_heavy.py -- recompute a slice of every heavy step from scratch and compare it with the shipped results, value
for value (about half an hour on 8 cores, against about a day for the full run):

    the 1000 simulated experiments at s_jit 25        all of them (the comparison stage, every participant)
    the search's screen at s_jit 25                   the first 32 settings of the original box and of the added range
    the partition at s_jit 25                         the first 16 of each part, 500 participants per group
    the ablation                                      the first 4 settings of each part of the partition
    the drift form, with and without the anchor       its first 4 settings

    python tools/verify_heavy.py [--workers 8] [--rtol 1e-9]

Values are compared exactly. On a machine other than the one that produced the results, correlations and p-values can
differ in their last bits; --rtol 1e-9 accepts such differences (|a - b| <= rtol * (1 + |b|)).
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

from mrmodel import banks, compare, experiments, partition, search
from mrmodel.files import read_csv, write_csv
from mrmodel.paths import RESULTS
from mrmodel.population import Setting

ROOT = Path(__file__).resolve().parents[1]


def verdict(same, diff):
    return ("identical" if diff == 0 else f"equal to rtol (largest difference {diff:.1e})") if same else "DIFFERENT"


def same_rows(label, new, old, key, rtol):
    """Every column and value of `new`'s rows is in the shipped rows with the same key (to rtol; NaN equals NaN)."""
    missing = [c for c in new.columns if c not in old.columns]
    if missing:
        print(f"  DIFFERENT  {label}: the shipped table lacks the columns {missing}", flush=True)
        return False
    new = new.set_index(key)
    old = old.set_index(key).loc[new.index][new.columns]
    same, diff = compare.tables_close(new, old, rtol)
    print(f"  {verdict(same, diff)}  {label}: {len(new)} rows x {len(old.columns)} columns", flush=True)
    return same


def first_of_each_part(box, n_part, k):
    return box[:k] + box[n_part:n_part + k]


def subset_csv(src, dst, ids):
    """The shipped table's header and the rows of these setting ids, as they are written (so they read back alike)."""
    lines = Path(src).read_text(encoding="utf-8").splitlines(keepends=True)
    col = lines[0].rstrip("\r\n").split(",").index("setting")
    keep = [ln for ln in lines[1:] if int(float(ln.split(",")[col])) in ids]
    Path(dst).write_text(lines[0] + "".join(keep), encoding="utf-8", newline="")


def main():
    ap = argparse.ArgumentParser(description=__doc__.strip().splitlines()[0])
    ap.add_argument("--workers", type=int, default=None)
    ap.add_argument("--rtol", type=float, default=0.0,
                    help="accept numbers that differ by up to rtol * (1 + |value|), for another machine (default: 0)")
    args = ap.parse_args()
    ok = []
    bank_path = banks.path_for("vertical")
    t = time.time()

    chosen = json.loads((RESULTS / "selection" / "vertical_s25.json").read_text(encoding="utf-8"))
    raw = experiments.simulate(bank_path, 25, Setting.from_params(chosen["params"]), 1000, args.workers)
    z = np.load(RESULTS / "experiments" / "vertical_s25_raw.npz")
    checks = [compare.arrays_close(np.stack([r[g][j] for r in raw]), z[f"{v}_{g}"], args.rtol)
              for g in ("aphantasia", "control") for j, v in enumerate(("rt", "acc"))]
    same, diff = all(c for c, _ in checks), max(d for _, d in checks)
    print(f"  {verdict(same, diff)}  the 1000 experiments' comparison stage ({time.time() - t:.0f} s)", flush=True)
    ok.append(same)

    with tempfile.TemporaryDirectory() as tmp:
        tmp = Path(tmp)
        # the screens: written and read back as the pipeline does, so the comparison is of the files' values
        search_box = search.box(search.N_SCREEN, search.SEED, search.ADDED_SEED)
        partition_box = search.box(partition.N_SETTINGS, partition.SEED, partition.ADDED_SEED)
        screens = (("the search's screen", first_of_each_part(search_box, search.N_SCREEN, 32),
                    search.M_SCREEN, search.SEED, RESULTS / "search" / "vertical" / "stage1_s25.csv"),
                   ("the partition", first_of_each_part(partition_box, partition.N_SETTINGS, 16),
                    partition.M, partition.SEED, RESULTS / "partition" / "vertical_s25.csv"))
        for label, settings, m, seed, shipped in screens:
            df = search.screen(bank_path, 25, settings, m, seed=seed, workers=args.workers)
            write_csv(df, tmp / "screen.csv")
            new, old = read_csv(tmp / "screen.csv"), read_csv(shipped)
            ok.append(same_rows(f"{label}, settings {df.setting.min()}-{df.setting.max()} "
                                f"({len(df)}; {time.time() - t:.0f} s)", new, old, "setting",
                                args.rtol))

        # the ablation and the drift form: their scripts, on a copy of the inputs they read (the partition's first 4
        # settings of each part)
        for sub in ("partition", "banks"):
            (tmp / "results" / sub).mkdir(parents=True)
        n = partition.N_SETTINGS
        subset_csv(RESULTS / "partition" / "vertical_s25.csv", tmp / "results" / "partition" / "vertical_s25.csv",
                   set(range(4)) | set(range(n, n + 4)))
        (tmp / "results" / "banks" / "vertical.json").write_bytes((RESULTS / "banks" / "vertical.json").read_bytes())
        env = {**os.environ, "MRMODEL_RESULTS": str(tmp / "results"), "PYTHONIOENCODING": "utf-8"}
        env["PYTHONPATH"] = os.pathsep.join(filter(None, [str(ROOT / "src"), env.get("PYTHONPATH")]))
        workers = ["--workers", str(args.workers)] if args.workers else []
        runs = (("09_ablation.py", [], "ablation/vertical_s25.csv", ["setting", "variant"]),
                ("10_drift_form.py", ["--settings", "4"], "drift_form/vertical_s25.csv", ["setting", "k"]),
                ("10_drift_form.py", ["--settings", "4", "--no-anchor"], "drift_form/vertical_s25_noanchor.csv",
                 ["setting", "k"]))
        for script, extra, out, key in runs:
            subprocess.run([sys.executable, str(ROOT / "analyses" / script), *extra, *workers], env=env, check=True,
                           capture_output=True)
            new, old = read_csv(tmp / "results" / out), read_csv(RESULTS / out)
            ok.append(same_rows(f"{out}, settings {[int(i) for i in sorted(new.setting.unique())]} "
                                f"({time.time() - t:.0f} s)", new,
                                old, key, args.rtol))
    done = "ALL SLICES IDENTICAL" if args.rtol == 0 else f"ALL SLICES EQUAL TO RTOL {args.rtol:g}"
    print(f"\n{done if all(ok) else 'SOME SLICES DIFFER'} ({time.time() - t:.0f} s)")
    if not all(ok) and args.rtol == 0:
        print("(On a computer other than the one that produced the results, correlations and p-values can differ in "
              "their last digits; --rtol 1e-9 accepts such differences.)")
    sys.exit(0 if all(ok) else 1)


if __name__ == "__main__":
    main()
