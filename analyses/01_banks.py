"""
01_banks.py -- the readout banks of both imprecision models (Method: the comparison stage's readouts and their
calibration; about an hour per model on 8 cores).

The banks the paper used are shipped in results/banks/. By default this script rebuilds them into results/banks/rebuilt/
and reports how the rebuild compares with the shipped banks: the visual route's images come from a software renderer
whose last bits can differ across platforms and library versions, so a rebuild elsewhere may differ slightly.
--replace writes the shipped files instead. Either way, it prints the calibration summary the paper quotes.

    python analyses/01_banks.py [vertical random] [--workers 8] [--replace]
"""
import argparse

import numpy as np

from mrmodel import banks


def compare(new, old):
    """(number of readouts, number that differ, largest difference) between two banks."""
    n = diff = 0
    worst = 0.0
    for level, figures in old["levels"].items():
        for fid, e in figures.items():
            for key, values in e["readouts"].items():
                a, b = np.asarray(new["levels"][level][fid]["readouts"][key]), np.asarray(values)
                n += a.size
                diff += int((a != b).sum())
                worst = max(worst, float(np.abs(a - b).max()))
    return n, diff, worst


def calibration_summary(bank):
    """Per level: the median d' of each route across figures, and the median and smallest per-figure ratio."""
    lines = []
    for level, figures in bank["levels"].items():
        ds = np.array([e["spatial"]["d_prime"] for e in figures.values()])
        dv = np.array([e["visual"]["d_prime"] for e in figures.values()])
        lines.append(f"  s_jit {level:>2}: median d' spatial {np.median(ds):.2f}, visual {np.median(dv):.2f}; "
                     f"ratio median {np.median(ds / dv):.2f}, smallest {np.min(ds / dv):.2f}")
    return "\n".join(lines)


def main():
    ap = argparse.ArgumentParser(description=__doc__.strip().splitlines()[0])
    ap.add_argument("models", nargs="*", default=list(banks.LEVELS), choices=list(banks.LEVELS))
    ap.add_argument("--workers", type=int, default=None)
    ap.add_argument("--replace", action="store_true", help="write the shipped banks in results/banks/")
    args = ap.parse_args()
    out_dir = banks.BANK_DIR if args.replace else banks.BANK_DIR / "rebuilt"
    for model in args.models:
        print(f"[{model}] building {len(banks.LEVELS[model])} levels x 42 figures x {2 * banks.N_EACH} trials",
              flush=True)
        bank, rows = banks.build(model, workers=args.workers)
        old_path = banks.path_for(model)
        if not args.replace and old_path.exists():
            n, diff, worst = compare(bank, banks.load(old_path))
            print(f"[{model}] against the shipped bank: {diff} of {n} readouts differ (largest difference {worst:.4g})")
        banks.save(bank, out_dir / f"{model}.json")
        banks.write_calibration_csv(rows, out_dir / f"calibration_{model}.csv")
        print(f"[{model}] calibration:\n{calibration_summary(bank)}\n[{model}] wrote {out_dir}", flush=True)


if __name__ == "__main__":
    main()
