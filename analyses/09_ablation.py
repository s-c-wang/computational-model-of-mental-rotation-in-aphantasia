"""
09_ablation.py -- where the within-group correlations come from (Results: the ablation table; about 4.5 h on 8 cores):
across the 2048 settings of the s_jit 25 partition, each source of individual differences removed in turn (its
spread at 0, everyone at the population's actual mean), 500 participants per group.

Writes results/ablation/vertical_s25.csv (one row per setting and variant) and vertical_s25.txt (the table).

    python analyses/09_ablation.py [--workers 8] [--settings N]
    python analyses/09_ablation.py --report-only
"""
import argparse
import time
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import pandas as pd

from mrmodel import ablation, banks
from mrmodel.files import read_csv, read_csv_frozen, write_csv, write_text
from mrmodel.paths import RESULTS
from mrmodel.population import PARAMETERS

LEVEL = 25
OUT = RESULTS / "ablation"


def wide(long):
    """One row per setting and variant (in the table's order): r and b of each group (NaN where a variant does not
    apply to a group)."""
    w = long.pivot_table(index=["setting", "variant"], columns="group", values=["r", "b"])
    w.columns = [f"{s}_{'aph' if g == 'aphantasia' else 'ctl'}" for s, g in w.columns]
    w = w.reset_index()
    w["order"] = w.variant.map({name: i for i, (name, _, _) in enumerate(ablation.VARIANTS)})
    return w.sort_values(["setting", "order"])[["setting", "variant", "r_aph", "r_ctl", "b_aph", "b_ctl"]]


def _q(x):
    x = pd.Series(x).dropna()
    return f"{x.median():+.2f} [{x.quantile(.1):+.2f}, {x.quantile(.9):+.2f}]"


def report(df, m):
    n = df.setting.nunique()
    L = [f"Ablation across the partition: {n} settings, M = {m} per group, comparison stage, Pearson r over 100-150 "
         "deg; median [10th, 90th percentile] across settings. A removed source of individual differences has spread 0 "
         "and everyone at the population's actual mean.", ""]
    full = df[df.variant == "all"].set_index("setting")
    for group, col in (("aphantasia", "r_aph"), ("control", "r_ctl")):
        L.append(f"{group}:")
        for name, _, groups in ablation.VARIANTS:
            if group not in groups:
                continue
            v = df[df.variant == name].set_index("setting")[col]
            line = f"   {name:40s} r {_q(v)}"
            if name != "all":
                d = v - full[col].loc[v.index]
                flip = (np.sign(v) != np.sign(full[col].loc[v.index])).mean()
                line += f"   change {_q(d)}   sign differs from all in {flip:.1%}"
            L.append(line)
        L.append("")
    return "\n".join(L)


def main():
    ap = argparse.ArgumentParser(description=__doc__.strip().splitlines()[0])
    ap.add_argument("--workers", type=int, default=None)
    ap.add_argument("--settings", type=int, default=None, help="only the first N settings (a quick look)")
    ap.add_argument("--report-only", action="store_true")
    args = ap.parse_args()
    path = OUT / f"vertical_s{LEVEL}.csv"
    if not args.report_only:
        part = read_csv_frozen(RESULTS / "partition" / f"vertical_s{LEVEL}.csv").sort_values("setting")
        part = part.iloc[:args.settings] if args.settings else part
        tasks = ablation.tasks(part)
        print(f"[ablation] {len(part)} settings, {len(tasks)} simulations of {ablation.M} participants ...", flush=True)
        t = time.time()
        rows = []
        with ProcessPoolExecutor(max_workers=args.workers, initializer=ablation._init,
                                 initargs=(str(banks.path_for("vertical")), LEVEL)) as ex:
            for i, (sid, variant, group, r, b) in enumerate(ex.map(ablation.task, tasks, chunksize=4), 1):
                rows.append({"setting": sid, "variant": variant, "group": group, "r": r, "b": b})
                if i % 500 == 0:
                    print(f"   {i}/{len(tasks)} ({time.time() - t:.0f} s)", flush=True)
        write_csv(wide(pd.DataFrame(rows)).merge(part[["setting"] + list(PARAMETERS)], on="setting"), path)
    text = report(read_csv(path), ablation.M)
    write_text(OUT / f"vertical_s{LEVEL}.txt", text)
    print(text)


if __name__ == "__main__":
    main()
