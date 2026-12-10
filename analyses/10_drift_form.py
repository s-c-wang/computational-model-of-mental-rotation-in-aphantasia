"""
10_drift_form.py -- the drift-form family v = z / d~^k * d_ref^(k - 1), k from -2 to 2 (Appendix: drift form; about
1.5 h per run on 8 cores), on the first 256 settings of the s_jit 25 partition (all in the original box), 500
participants per group; and the same without the anchor (--no-anchor). The model is k = 0.

Writes results/drift_form/vertical_s25[_noanchor].csv (one row per setting and k) and .txt (the table).

    python analyses/10_drift_form.py [--no-anchor] [--workers 8]
    python analyses/10_drift_form.py --report-only [--no-anchor]
"""
import argparse
import time
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import pandas as pd

from mrmodel import banks, drift_form
from mrmodel.files import read_csv, read_csv_frozen, write_csv, write_text
from mrmodel.model import DRIFT_EXPONENT
from mrmodel.paths import RESULTS

LEVEL = 25
OUT = RESULTS / "drift_form"


def _wilson_pct(p, n, z=1.96):
    """The 95% Wilson interval of a share p of n, in percent."""
    den = 1 + z * z / n
    mid = (p + z * z / (2 * n)) / den
    half = z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / den
    return 100 * (mid - half), 100 * (mid + half)


def report(df, partition, d_ref, anchor):
    n, m = df.setting.nunique(), drift_form.M
    form = (f"v = z / d~^k * d_ref^(k-1) (d_ref = {d_ref:.2f}, the median spatial d' at s_jit {LEVEL})" if anchor else
            f"v = z / d~^k, without the anchor (every k agrees at d' = 1; = the anchored form with all drifts x "
            f"{d_ref:.2f}^(1-k))")
    L = [f"Drift form {form}; {n} partition settings, M = {m} per group, comparison stage, 100-150 deg.",
         "signs: aphantasia slower, more accurate, r < 0 in aphantasia, r > 0 in controls (Pearson).", "",
         f"  {'k':>5} | {'all four signs':>22} | {'aph slower':>10} {'aph more acc':>12} {'aph r<0':>8} "
         f"{'ctl r>0':>8} | median RT gap, acc gap, r_aph, r_ctl"]
    for k, g in df.groupby("k"):
        s = pd.DataFrame({"slow": g.rt_gap > 0, "acc": g.acc_gap > 0, "ra": g.r_aph < 0, "rc": g.r_ctl > 0})
        allf = s.all(axis=1).mean()
        lo, hi = _wilson_pct(allf, len(g))
        L.append(f"  {k:>5.1f} | {100 * allf:5.1f}% [{lo:4.1f}, {hi:5.1f}] | {100 * s.slow.mean():9.1f}% "
                 f"{100 * s.acc.mean():11.1f}% {100 * s.ra.mean():7.1f}% {100 * s.rc.mean():7.1f}% | "
                 f"{g.rt_gap.median():+6.0f} ms  {g.acc_gap.median():+.3f}  {g.r_aph.median():+.2f}  "
                 f"{g.r_ctl.median():+.2f}")
    if "rt_aph" in df:
        L += ["", "  group medians across settings (mean correct RT in ms, accuracy):",
              f"  {'k':>5} | {'RT aph':>7} {'RT ctl':>7} | {'acc aph':>7} {'acc ctl':>7}"]
        for k, g in df.groupby("k"):
            L.append(f"  {k:>5.1f} | {g.rt_aph.median():7.0f} {g.rt_ctl.median():7.0f} | "
                     f"{g.acc_aph.median():7.3f} {g.acc_ctl.median():7.3f}")
    if anchor:      # the model's own form is the anchored k = DRIFT_EXPONENT: a like-for-like check of the partition
        km = df[df.k == DRIFT_EXPONENT].merge(partition[["setting", "all_signs"]], on="setting")
        sm = (km.rt_gap > 0) & (km.acc_gap > 0) & (km.r_aph < 0) & (km.r_ctl > 0)
        L.append(f"\ncheck, k = {DRIFT_EXPONENT:g} (the model) against the partition run on the same settings: "
                 f"all four signs in {100 * sm.mean():.1f}% here, {100 * km.all_signs.mean():.1f}% in the partition; "
                 f"same verdict in {100 * (sm == km.all_signs.astype(bool)).mean():.1f}% of settings")
    return "\n".join(L)


def main():
    ap = argparse.ArgumentParser(description=__doc__.strip().splitlines()[0])
    ap.add_argument("--no-anchor", action="store_true")
    ap.add_argument("--workers", type=int, default=None)
    ap.add_argument("--settings", type=int, default=drift_form.N_SETTINGS)
    ap.add_argument("--report-only", action="store_true")
    args = ap.parse_args()
    anchor = not args.no_anchor
    path = OUT / f"vertical_s{LEVEL}{'' if anchor else '_noanchor'}.csv"
    partition = read_csv_frozen(RESULTS / "partition" / f"vertical_s{LEVEL}.csv")
    bank_path = banks.path_for("vertical")
    d_ref = drift_form.d_ref(banks.load(bank_path), LEVEL)
    if not args.report_only:
        tasks = drift_form.tasks(partition, anchor, args.settings)
        print(f"[drift form] {args.settings} settings x {len(drift_form.K_GRID)} k = {len(tasks)} tasks; d_ref "
              f"{d_ref:.2f}{'' if anchor else ', no anchor'}", flush=True)
        t = time.time()
        rows = []
        with ProcessPoolExecutor(max_workers=args.workers, initializer=drift_form._init,
                                 initargs=(str(bank_path), LEVEL)) as ex:
            for i, row in enumerate(ex.map(drift_form.task, tasks, chunksize=2), 1):
                rows.append(row)
                if i % 200 == 0:
                    print(f"   {i}/{len(tasks)} ({time.time() - t:.0f} s)", flush=True)
        write_csv(pd.DataFrame(rows), path)
    text = report(read_csv(path), partition, d_ref, anchor)
    write_text(OUT / f"{path.stem}.txt", text)
    print(text)


if __name__ == "__main__":
    main()
