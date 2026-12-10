"""
08_rotation_stage_checks.py -- three checks of the shared rotation stage (Model: the rotation stage; under a minute).

  1. The error factor k(theta) weights 100 and 150 deg a little differently, so it can move the window correlations:
     for each of the 1000 simulated experiments, the change from the comparison stage alone to the rotation stage
     without speed differences (no_speed_spread), and whether the sign changes.
  2. One independent factor each for the rotation time and the time outside the comparison stage: in Kay et al.'s data,
     r(RT at 0 deg, slope of RT over the other angles), which disjoint conditions keep free of shared measurement noise.
  3. No trial-to-trial variability in rotation time: how much would Provost & Heathcote's (2015) estimate (SD 0.33 s at
     180 deg, variance proportional to angle; and three times that) add to the between-participant SD of window RT?

Writes results/rotation_stage_checks/vertical_s25.txt.

    python analyses/08_rotation_stage_checks.py
"""
import numpy as np
import pandas as pd

from mrmodel import experiments, kay_data, rotation_stage
from mrmodel.files import read_csv, write_text
from mrmodel.paths import RESULTS

LEVEL = 25
OUT = RESULTS / "rotation_stage_checks"


def main():
    tag = f"vertical_s{LEVEL}"
    raw = experiments.load_raw(RESULTS / "experiments" / f"{tag}_raw.npz")
    rep = read_csv(RESULTS / "experiments" / f"{tag}_replicates.csv")
    rot = rep[rep.setting == "no_speed_spread"].set_index("rep")
    comp = pd.DataFrame([experiments.experiment_stats(r) for r in raw])
    L = [f"[{tag}] checks of the rotation stage", "",
         f"1. The error factor's effect on the window correlations ({len(raw)} experiments; the rotation stage without "
         "speed differences against the comparison stage alone):"]
    for st in ("spearman_aph", "pearson_ctl"):
        d = (rot[st].to_numpy() - comp[st].to_numpy())
        flips = (np.sign(rot[st].to_numpy()) != np.sign(comp[st].to_numpy())).mean()
        L.append(f"   {st}: median |change| {np.median(np.abs(d)):.4f}, mean {np.mean(np.abs(d)):.4f}, max "
                 f"{np.max(np.abs(d)):.4f}; sign changed in {100 * flips:.1f}% of experiments")
    df = kay_data.load()
    a = kay_data.arrays(df)
    L += ["", "2. In Kay et al.'s data: r(RT at 0 deg, slope of RT over 50-150 deg)   [Spearman]   r(intercept, slope)"]
    for g in a:
        s = rotation_stage.rt0_slope_correlation(a[g][0])
        L.append(f"   {g:10s} n = {len(a[g][0]):3d}:  {s['r_rt0_slope']:+.3f}  [{s['r_rt0_slope_spearman']:+.3f}]   "
                 f"{s['r_intercept_slope']:+.3f}")
    kay = kay_data.summary(df)
    L += ["", f"3. Trial-to-trial rotation time (SD {rotation_stage.PH_SD_180} s at 180 deg, variance proportional to "
          "angle), added to the between-participant SD of window RT:"]
    for g in a:
        parts = [f"   {g:10s} Kay window SD {kay['groups'][g]['win_rt_sd']:.0f} ms"]
        for mult in (1, 3):
            added, new, pct = rotation_stage.trial_variability(kay, g, mult)
            parts.append(f"{mult}x: +{added:.0f} ms per mean -> SD {new:.0f} (+{pct:.2f}%)")
        L.append(";  ".join(parts))
    text = "\n".join(L)
    write_text(OUT / f"{tag}.txt", text)
    print(text)


if __name__ == "__main__":
    main()
