"""
06_kay_tests.py -- Kay et al.'s tests of the group differences on their data (a check against what they report) and on
each of the 1000 simulated experiments (kay_speed_spread), whether each experiment reproduces each of their outcomes,
and the size tests (Results: Tables 4 and 5; under a minute).

Writes results/kay_tests/vertical_s25_tests.csv (every statistic and outcome per experiment), _size_tests.csv and
_report.txt.

    python analyses/06_kay_tests.py
"""
import json

import numpy as np
import pandas as pd

from mrmodel import experiments, kay_data, kay_tests
from mrmodel.files import read_csv_frozen, write_csv, write_text
from mrmodel.paths import RESULTS

LEVEL = 25
OUT = RESULTS / "kay_tests"
ALPHA = kay_tests.ALPHA


def _p(p):
    return "<.001" if p < .001 else f"{p:.3f}"


def size_tests(df, kay_row, rep, kay):
    """The size test for every statistic of the paper's Tables 4 (from the replicates) and 5 (from the tests)."""
    rows = []

    def add(table, name, sim, obs):
        sim = np.asarray(sim, float)
        rows.append({"table": table, "statistic": name, "kay": float(obs), "model_median": float(np.nanmedian(sim)),
                     "model_lo95": float(np.nanquantile(sim, .025)), "model_hi95": float(np.nanquantile(sim, .975)),
                     "p": kay_tests.size_p(sim, obs)})

    add("kay-comparison", "RT difference, all angles", df.rt_diff_all, kay_row["rt_diff_all"])
    add("kay-comparison", "RT difference, 100-150", rep.rt_gap, kay["rt_gap"])
    add("kay-comparison", "accuracy difference, all angles", df.acc_diff_all, kay_row["acc_diff_all"])
    add("kay-comparison", "accuracy difference, 100-150", rep.acc_gap, kay["acc_gap"])
    add("kay-comparison", "aphantasia r, Spearman", rep.spearman_aph, kay["spearman_aph"])
    add("kay-comparison", "controls r, Pearson", rep.pearson_ctl, kay["pearson_ctl"])
    add("kay-comparison", "aphantasia b", rep.b_aph, kay["b_aph"])
    add("kay-comparison", "controls b", rep.b_ctl, kay["b_ctl"])
    for dv in ("rt", "acc"):
        for eff in ("group", "angle", "interaction"):
            add("kay-tests", f"{dv} {eff} F", df[f"{dv}_{eff}_F"], kay_row[f"{dv}_{eff}_F"])
        for ang in kay_data.ANGLES:
            add("kay-tests", f"{dv} d at {ang}", df[f"{dv}_d_{ang}"], kay_row[f"{dv}_d_{ang}"])
    return pd.DataFrame(rows)


def main():
    tag = f"vertical_s{LEVEL}"
    a = kay_data.arrays(kay_data.load())
    kay_row = kay_tests.all_tests(a["aphantasia"][0], a["control"][0], a["aphantasia"][1], a["control"][1])
    L = [f"[{tag}] Kay et al.'s (2024) tests of the group differences, applied to each simulated experiment", "",
         "Check on Kay et al.'s data (recomputed | reported):"]
    for dv in ("rt", "acc"):
        rep = kay_data.KAY_REPORTED[dv]
        for eff in ("group", "angle", "interaction"):
            F, eta = rep[eff]
            L.append(f"   {dv:3s} {eff:11s} F {kay_row[f'{dv}_{eff}_F']:7.2f} | {F:7.2f}   partial eta2 "
                     f"{kay_row[f'{dv}_{eff}_eta']:.2f} | {eta:.2f}   p {_p(kay_row[f'{dv}_{eff}_p'])}")
        L.append(f"   {dv:3s} by angle    d " + "  ".join(f"{kay_row[f'{dv}_d_{a}']:+.2f}|{r:.2f}" for a, r in
                 zip(kay_data.ANGLES, rep["by_angle_d"])) + "   Bonferroni p " + "  ".join(
                 f"{_p(kay_row[f'{dv}_p_{a}'])}|{r}" for a, r in zip(kay_data.ANGLES, rep["by_angle_p"])))
        L.append(f"   {dv:3s} difference over all angles {kay_row[f'{dv}_diff_all']:+.3f}")
    L.append("")

    record = json.loads((RESULTS / "experiments" / f"{tag}_rotation_stage.json").read_text(encoding="utf-8"))
    c = record["rotation_stage"]
    raw = experiments.load_raw(RESULTS / "experiments" / f"{tag}_raw.npz")
    rows = []
    for i, r in enumerate(raw):
        obs = experiments.observe_experiment(r, c, i)
        rows.append({"rep": i, **kay_tests.all_tests(obs["aphantasia"][0], obs["control"][0], obs["aphantasia"][1],
                                                     obs["control"][1])})
    df = pd.DataFrame(rows)
    outcomes = kay_tests.outcomes(kay_row)
    for test, outcome in outcomes:
        df[f"repro_{test}"] = [kay_tests.reproduces(r, test, outcome, kay_row) for r in df.to_dict("records")]
    write_csv(df, OUT / f"{tag}_tests.csv")

    q = lambda x: f"{np.median(x):+.3f} [{np.quantile(x, .025):+.3f}, {np.quantile(x, .975):+.3f}]"
    L.append(f"{len(raw)} simulated experiments (kay_speed_spread). Reproduces = same outcome as Kay's at alpha = "
             f"{ALPHA} (significant in Kay's direction, or not significant where Kay's was not).")
    for dv, label in (("rt", "RT"), ("acc", "accuracy")):
        L.append(f"\n{label}:")
        x = df[f"{dv}_diff_all"]
        L.append(f"   group difference over all angles: model {q(x)}; Kay {kay_row[f'{dv}_diff_all']:+.3f} "
                 f"(at the {100 * (x < kay_row[f'{dv}_diff_all']).mean():.1f}th percentile)")
        for eff in ("group", "angle", "interaction"):
            test = f"{dv}_{eff}"
            outcome = dict(outcomes)[test]
            L.append(f"   {eff:11s} Kay F {kay_row[f'{test}_F']:7.2f} ({outcome})   model F {q(df[f'{test}_F'])}   "
                     f"partial eta2 {np.median(df[f'{test}_eta']):.2f} (Kay {kay_row[f'{test}_eta']:.2f})   "
                     f"significant in {(df[f'{test}_p'] < ALPHA).mean():.1%}   reproduces Kay in "
                     f"{df[f'repro_{test}'].mean():.1%}")
        for ang in kay_data.ANGLES:
            test = f"{dv}_at_{ang}"
            outcome = dict(outcomes)[test]
            L.append(f"   at {ang:3d} deg  Kay d {kay_row[f'{dv}_d_{ang}']:+.2f} ({outcome:4s})   model d "
                     f"{q(df[f'{dv}_d_{ang}'])}   difference {np.median(df[f'{dv}_diff_{ang}']):+.3f} (Kay "
                     f"{kay_row[f'{dv}_diff_{ang}']:+.3f})   reproduces Kay in {df[f'repro_{test}'].mean():.1%}")
        L.append(f"   difference larger at 150 than at 0 deg: model in {(df[f'{dv}_slope_diff'] > 0).mean():.1%} "
                 f"(Kay: {kay_row[f'{dv}_slope_diff']:+.3f})")
    allc = [c for c in df.columns if c.startswith("repro_")]
    L.append(f"\nAll {len(allc)} outcomes reproduced at once in {df[allc].all(axis=1).mean():.1%} of experiments.")

    rep = read_csv_frozen(RESULTS / "experiments" / f"{tag}_replicates.csv")
    rep = rep[rep.setting == "kay_speed_spread"]
    summ = read_csv_frozen(RESULTS / "experiments" / f"{tag}_summary.csv")
    kay = summ[summ.setting == "kay_speed_spread"].set_index("statistic")["kay"]
    sz = size_tests(df, kay_row, rep, kay)
    write_csv(sz, OUT / f"{tag}_size_tests.csv")
    L.append("\nSize tests (two-sided Monte Carlo p of Kay's value among the simulated experiments; p < .05 rejects "
             "the model on that statistic; the smallest possible p is .002):")
    for r in sz.itertuples():
        L.append(f"   {r.statistic:32s} Kay {r.kay:+9.3f}   model {r.model_median:+9.3f} [{r.model_lo95:+.3f}, "
                 f"{r.model_hi95:+.3f}]   p {r.p:.3f}" + ("   REJECTED" if r.p < ALPHA else ""))
    text = "\n".join(L)
    write_text(OUT / f"{tag}_report.txt", text)
    print(text)


if __name__ == "__main__":
    main()
