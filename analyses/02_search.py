"""
02_search.py -- the three-stage search at the paper's two vertical-axis levels, s_jit 25 and 30 (Method: the search;
about 1 h per level on 8 cores). Writes results/search/vertical/{stage1,stage2,pool}_s<level>.csv.

    python analyses/02_search.py [--levels 25 30] [--workers 8]
    python analyses/02_search.py --n-settings 64 --out results/search/quick     (a quick look; not the paper's run)
"""
import argparse
from pathlib import Path

from mrmodel import search
from mrmodel.paths import RESULTS


def main():
    ap = argparse.ArgumentParser(description=__doc__.strip().splitlines()[0])
    ap.add_argument("--levels", type=int, nargs="+", default=list(search.LEVELS["vertical"]))
    ap.add_argument("--workers", type=int, default=None)
    ap.add_argument("--n-settings", type=int, default=search.N_SCREEN)
    ap.add_argument("--out", type=Path, default=RESULTS / "search" / "vertical")
    args = ap.parse_args()
    for level in args.levels:
        search.run_level("vertical", level, args.out, n_settings=args.n_settings, workers=args.workers)


if __name__ == "__main__":
    main()
