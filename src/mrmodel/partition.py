"""
partition.py -- parameter space partitioning (Pitt, Kim, Navarro & Myung, 2006): which qualitative patterns the model
produces across its whole search box.

The partition is the search's screen (search.screen) on a fresh pair of scrambled Sobol designs over the whole box
(search.py): 1024 settings over the original box (seed 1; ids 0-1023) and 1024 over the added range, the spread of
unreliability from 5 to 10 (seed 3; ids 1024-2047), with 500 simulated participants per group, so each setting's sign
pattern is close to its asymptotic one. The report gives the share of settings showing all four of Kay et al.'s signs
(95% Wilson interval), over the whole box and over each part, how often each of the 16 sign patterns occurs, each
sign on its own, the settings with one between-participant spread
near zero, the RT-gap angle profile, the b frontier, and the sensitivity matrix: Spearman's correlation, across the
settings, of each parameter with each of the four sign margins, the two b, and the two angle-slope differences.
checks() adds the numbers the paper quotes that the report does not print.
"""
import numpy as np
import pandas as pd
from scipy.stats import spearmanr

from . import criteria, kay_data
from .population import PARAMETERS
from .stats import wilson

N_SETTINGS, M, SEED, ADDED_SEED = 1024, 500, 1, 3          # N_SETTINGS in each part of the box
SIGN_LABELS = ("aph slower", "aph more accurate", "aph r < 0", "ctl r > 0")
SLICES = ("ability_sd", "unreliability_sd", "reliance_sd")
SENSITIVITY = ("rt_gap", "acc_gap", "minus_r_aph", "r_ctl", "b_aph", "b_ctl", "rt_slope_gap", "acc_slope_gap")
KAY_GAP0_RATIO = kay_data.KAY_RT_GAP_0 / kay_data.KAY_RT_GAP   # Kay et al.'s RT gap at 0 deg / in the window
# the first search box (2026-07-08), centered on hand-tuned settings; the box was widened twice around it
CENTER_RANGES = {"ability_mean": (1.0, 3.0), "ability_sd": (0.2, 2.5), "reliance_mean": (0.0, 1.2),
                 "reliance_sd": (0.1, 1.0), "unreliability_mean": (1.0, 4.0), "unreliability_sd": (0.0, 2.0)}


def add_derived(df):
    """The sign pattern ('+' where a sign holds, in the order of criteria.SIGNS), b relative to the RT gap, and the RT
    gap at 0 deg relative to the window's."""
    d = df.copy()
    signs = d[list(criteria.SIGNS)] > 0
    d["pattern"] = signs.apply(lambda r: "".join("+" if v else "-" for v in r), axis=1)
    d["b_ctl_over_gap"] = d["b_ctl"] / d["rt_gap"]
    d["b_aph_over_gap"] = d["b_aph"] / d["rt_gap"]
    g = {a: d[f"rt_aph_{a}"] - d[f"rt_ctl_{a}"] for a in (0, 50, 100, 150)}
    d["gap0_ratio"] = g[0] / ((g[100] + g[150]) / 2)
    return d


def sensitivity(d):
    """Spearman's rho of each parameter with each SENSITIVITY column, across the settings."""
    return pd.DataFrame({c: [spearmanr(d[p], d[c], nan_policy="omit").statistic for p in PARAMETERS]
                         for c in SENSITIVITY}, index=list(PARAMETERS))


def report(d, model, s_jit, m):
    """The partition's report (text) and its sensitivity matrix, from the table of every setting."""
    lines = []
    A = lines.append
    n, k = len(d), int(d["all_signs"].sum())
    lo, hi = wilson(k, n)
    A(f"PARAMETER SPACE PARTITION  imprecision={model}  s_jit={s_jit}  settings={n}  M={m}/group")
    A(f"\nAll four of Kay's signs: {k}/{n} = {k / n:.1%}  (95% CI {lo:.1%}-{hi:.1%})")
    orig = d["setting"].to_numpy() < N_SETTINGS
    if orig.any() and not orig.all():
        for label, part in (("the original box (the spread of unreliability up to 5):", orig),
                            ("the added range (that spread from 5 to 10):", ~orig)):
            kp_, np_ = int(d["all_signs"].to_numpy(bool)[part].sum()), int(part.sum())
            lo_, hi_ = wilson(kp_, np_)
            A(f"  {label:57s} {kp_}/{np_} = {kp_ / np_:.1%}  (95% CI {lo_:.1%}-{hi_:.1%})")
    A("\nPartition over the 16 sign patterns  (" + ", ".join(SIGN_LABELS) + "; + = holds):")
    for pat, cnt in d["pattern"].value_counts().items():
        A(f"  {pat}   {cnt:5d}  {cnt / n:6.1%}")
    A("\nEach sign on its own:")
    for s, lab in zip(criteria.SIGNS, SIGN_LABELS):
        A(f"  {lab:18s} {float((d[s] > 0).mean()):6.1%}")
    A("\nSlices (one between-participant spread near zero, < 0.5) -- share showing all four signs:")
    for p in SLICES:
        sl = d[d[p] < 0.5]
        if len(sl):
            each = ", ".join(f"{lab} {float((sl[s] > 0).mean()):.0%}" for s, lab in zip(criteria.SIGNS, SIGN_LABELS))
            A(f"  {p:16s} < 0.5: n={len(sl):4d}  all four {float(sl['all_signs'].mean()):6.1%}   ({each})")
    kp = d[d["all_signs"]]
    if len(kp):
        q = kp["gap0_ratio"].quantile([0.1, 0.5, 0.9])
        A(f"\nRT-gap angle profile among Kay-pattern settings: gap(0)/gap(100-150) median {q[0.5]:.2f} "
          f"(10-90%: {q[0.1]:.2f}-{q[0.9]:.2f}); Kay {KAY_GAP0_RATIO:.2f}; "
          f"share <= 0.5: {float((kp['gap0_ratio'] <= 0.5).mean()):.1%}")
        A("\nb frontier (b = r * SD(RT), ms) among Kay-pattern settings:")
        for col, kay in (("b_aph", kay_data.KAY_B_APH), ("b_ctl", kay_data.KAY_B_CTL), ("rt_gap", kay_data.KAY_RT_GAP)):
            q = kp[col].quantile([0.1, 0.5, 0.9])
            A(f"  {col:9s} median {q[0.5]:+7.0f}  (10-90%: {q[0.1]:+.0f} to {q[0.9]:+.0f}; "
              f"min {kp[col].min():+.0f}, max {kp[col].max():+.0f})   Kay {kay:+.0f}")
        q = kp["b_ctl_over_gap"].quantile([0.5, 0.9])
        A(f"  b_ctl / RT gap: median {q[0.5]:.2f}, 90th pct {q[0.9]:.2f}, max {kp['b_ctl_over_gap'].max():.2f}"
          f"   Kay {kay_data.KAY_B_CTL / kay_data.KAY_RT_GAP:.2f}")
        inband = kp[(kp["band_b_aph"] > 0) & (kp["band_b_ctl"] > 0)]
        A(f"  settings with BOTH b inside Kay +/- 2 SE: {len(inband)}/{len(kp)}"
          f"; with b_ctl inside: {int((kp['band_b_ctl'] > 0).sum())}")
    sens = sensitivity(d)
    A("\nSensitivity (Spearman rho, parameter x margin, all settings):")
    A(sens.round(2).to_string())
    return "\n".join(lines), sens


def checks(d, model, s_jit):
    """The partition's numbers the paper quotes that report() does not print."""
    ok = d["all_signs"].astype(bool)
    k = len(PARAMETERS)
    L = [f"[{model} s_jit {s_jit}] {len(d)} settings", ""]
    outside = sum(((d[p] < CENTER_RANGES[p][0]) | (d[p] > CENTER_RANGES[p][1])).astype(int) for p in PARAMETERS)
    L.append(f"1. Center independence (parameters outside the first, hand-centered box; {k} searched):")
    for n_out in range(k + 1):
        m = outside == n_out
        if m.any():
            L.append(f"   {n_out} outside: n = {m.sum():4d}, all four signs {ok[m].mean():6.1%}")
    far, near = outside >= k - 1, outside <= 2
    L.append(f"   far ({k - 1} or {k} of {k} outside): n = {far.sum()}, all four signs {ok[far].mean():.1%}")
    L.append(f"   near (at most 2 outside):        n = {near.sum()}, all four signs {ok[near].mean():.1%}")
    L.append("")
    lack = d[(d.rt_gap <= 0) | (d.acc_gap <= 0)]
    L.append(f"2. Settings lacking a group difference: {len(lack)}")
    for _, r in lack.iterrows():
        L.append(f"   #{int(r.setting)}: " + ", ".join(f"{p} {r[p]:.2f}" for p in PARAMETERS)
                 + f" -> RT gap {r.rt_gap:+.0f} ms, accuracy gap {r.acc_gap:+.3f}")
    L.append("")
    w = criteria.BAND_SE
    lo_a, hi_a = kay_data.KAY_B_APH - w * kay_data.KAY_B_APH_SE, kay_data.KAY_B_APH + w * kay_data.KAY_B_APH_SE
    lo_c, hi_c = kay_data.KAY_B_CTL - w * kay_data.KAY_B_CTL_SE, kay_data.KAY_B_CTL + w * kay_data.KAY_B_CTL_SE
    both = d[ok & d.b_aph.between(lo_a, hi_a) & d.b_ctl.between(lo_c, hi_c)]
    L.append(f"3. Kay-pattern settings with both b within Kay +/- 2 SE (aph [{lo_a:.0f}, {hi_a:.0f}], ctl [{lo_c:.0f}, "
             f"{hi_c:.0f}] ms): {len(both)} of {ok.sum()}")
    if len(both):
        L.append(f"   their b_ctl: median {both.b_ctl.median():+.0f} (range {both.b_ctl.min():+.0f} to "
                 f"{both.b_ctl.max():+.0f}); b_aph median {both.b_aph.median():+.0f}; RT gap median "
                 f"{both.rt_gap.median():.0f} ms (Kay {kay_data.KAY_RT_GAP:.0f})")
    L.append("")
    no_aph, no_ctl = d[d.minus_r_aph <= 0], d[d.r_ctl <= 0]
    L.append(f"4. Settings without the aphantasia correlation (r >= 0): {len(no_aph)}"
             + (f"; their ability_sd at most {no_aph.ability_sd.max():.2f}" if len(no_aph) else ""))
    L.append(f"   Settings without the controls' correlation (r <= 0): {len(no_ctl)}"
             + (f"; their unreliability_mean at least {no_ctl.unreliability_mean.min():.2f}" if len(no_ctl) else ""))
    return "\n".join(L)


def compare(d, sens, d2, sens2, label2):
    """Another partition's pass rate, and the correlation between the two sensitivity matrices."""
    rows = [p for p in PARAMETERS if sens.loc[p].notna().all() and sens2.loc[p].notna().all()]
    cols = list(SENSITIVITY)
    a, b = sens.loc[rows, cols].to_numpy().ravel(), sens2.loc[rows, cols].to_numpy().ravel()
    return (f"Against {label2}: all four signs {d['all_signs'].mean():.1%} vs {d2['all_signs'].mean():.1%}; "
            f"sensitivity matrices ({len(rows)} parameters x {len(cols)} signatures) correlate "
            f"r = {np.corrcoef(a, b)[0, 1]:.3f}")
