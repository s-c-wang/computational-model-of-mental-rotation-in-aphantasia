"""
04_partition.py -- the parameter space partition (Results: robustness; about 2.5 h per level on 8 cores) at the vertical
axis, s_jit 25 (the 94.0%) and 30, and the random axis at the difficulty-matched 19 and 24: 2048 settings per level,
1024 over the original box and 1024 over the added range (partition.py).

Writes, per level, results/partition/<model>_s<level>.csv (every setting: parameters, criteria, derived columns) with
_report.txt, _sensitivity.csv and _checks.txt; and the comparisons vertical_s25_vs_random_s19.txt and
vertical_s30_vs_random_s24.txt (pass rates and the correlation between the sensitivity matrices).

    python analyses/04_partition.py [--workers 8]
    python analyses/04_partition.py --report-only          the reports from the saved partitions (seconds)
"""
import argparse

from mrmodel import banks, partition, search
from mrmodel.files import read_csv, write_csv, write_text
from mrmodel.paths import RESULTS

OUT = RESULTS / "partition"
RUNS = (("vertical", 25), ("vertical", 30), ("random", 19), ("random", 24))
COMPARISONS = ((("vertical", 25), ("random", 19)), (("vertical", 30), ("random", 24)))


def main():
    ap = argparse.ArgumentParser(description=__doc__.strip().splitlines()[0])
    ap.add_argument("--workers", type=int, default=None)
    ap.add_argument("--report-only", action="store_true")
    args = ap.parse_args()
    loaded = {}
    for model, level in RUNS:
        base = OUT / f"{model}_s{level}"
        if not args.report_only:
            print(f"[{model} s_jit {level}] {2 * partition.N_SETTINGS} settings x {partition.M} per group ...",
                  flush=True)
            df = search.screen(banks.path_for(model), level,
                               search.box(partition.N_SETTINGS, partition.SEED, partition.ADDED_SEED), partition.M,
                               seed=partition.SEED, workers=args.workers)
            write_csv(partition.add_derived(df), f"{base}.csv")
        d = read_csv(f"{base}.csv")
        text, sens = partition.report(d, model, level, partition.M)
        checks = partition.checks(d, model, level)
        write_text(f"{base}_report.txt", text)
        write_csv(sens, f"{base}_sensitivity.csv", index=True)
        write_text(f"{base}_checks.txt", checks)
        loaded[(model, level)] = (d, sens)
        print(text.splitlines()[2])
    for a, b in COMPARISONS:
        text = partition.compare(*loaded[a], *loaded[b], f"{b[0]} s_jit {b[1]}")
        write_text(OUT / f"{a[0]}_s{a[1]}_vs_{b[0]}_s{b[1]}.txt", f"[{a[0]} s_jit {a[1]}] {text}")
        print(f"[{a[0]} s_jit {a[1]}] {text}")


if __name__ == "__main__":
    main()
