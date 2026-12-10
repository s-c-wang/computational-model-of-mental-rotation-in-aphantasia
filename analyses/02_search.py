"""
02_search.py -- the three-stage search at the paper's two vertical-axis levels, s_jit 25 and 30 (Method: the search;
about 2 h at 25 deg and 3.5 h at 30 on 8 cores), over the whole parameter box: the original box's 8192 settings and
the added range's 8192 (search.py). Writes results/search/vertical/{stage1,stage2,pool}_s<level>.csv and
summary_s<level>.txt (the screen's pass rate over the whole box and over each part, and where the shortlist came
from).

    python analyses/02_search.py [--levels 25 30] [--workers 8]
    python analyses/02_search.py --report-only            the summaries from the saved tables (seconds)
    python analyses/02_search.py --n-settings 64 --out results/search/quick     (a quick look; not the paper's run)
"""
import argparse
from pathlib import Path

from mrmodel import search
from mrmodel.files import read_csv, write_text
from mrmodel.paths import RESULTS


def main():
    ap = argparse.ArgumentParser(description=__doc__.strip().splitlines()[0])
    ap.add_argument("--levels", type=int, nargs="+", default=list(search.LEVELS))
    ap.add_argument("--workers", type=int, default=None)
    ap.add_argument("--n-settings", type=int, default=search.N_SCREEN, help="settings in each part of the box")
    ap.add_argument("--out", type=Path, default=RESULTS / "search" / "vertical")
    ap.add_argument("--report-only", action="store_true")
    args = ap.parse_args()
    for level in args.levels:
        if args.report_only:
            stage1, pool = (read_csv(args.out / f"{table}_s{level}.csv") for table in ("stage1", "pool"))
            text = search.summary(stage1, pool, "vertical", level, args.n_settings)
            write_text(args.out / f"summary_s{level}.txt", text)
            print(text)
        else:
            search.run_level("vertical", level, args.out, n_settings=args.n_settings, workers=args.workers)


if __name__ == "__main__":
    main()
