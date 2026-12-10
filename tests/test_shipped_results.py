"""
The shipped results are the code's: small slices of each simulation step, recomputed from scratch, equal the shipped
values; the parameter box and the drift's constant are as the paper states. (tools/verify_heavy.py checks larger
slices, about half an hour; tools/verify_rerun.py --compare checks a whole rerun, file for file.)

On the machine that produced the results the values are equal exactly. Elsewhere, correlations and p-values can differ
in their last bits (they go through numerical libraries whose kernels depend on the processor), so the
tests accept differences up to RTOL; run.py check and tools/verify_heavy.py compare exactly by default.

The first version's regression tests against the frozen code behind the November 2026 preprint are in git tag
v1-nov2026.
"""
import json

import numpy as np
import pytest

from mrmodel import banks, compare, drift_form, experiments, kay_data, model, partition, search, selection
from mrmodel.files import read_csv, read_csv_frozen, write_csv
from mrmodel.paths import RESULTS
from mrmodel.population import Setting

RTOL = 1e-9             # |a - b| <= RTOL * (1 + |b|); far below any precision the paper reports


def same_rows(new, old, key="setting"):
    """Every column and value of `new`'s rows is in the shipped rows with the same key (to RTOL; NaN equals NaN)."""
    if any(c not in old.columns for c in new.columns):
        return False
    new = new.set_index(key)
    return compare.tables_close(new, old.set_index(key).loc[new.index][new.columns], RTOL)[0]


def test_d_ref_is_the_median_spatial_discriminability():
    assert model.D_REF == drift_form.d_ref(banks.load("vertical"), 25)


def test_the_box_is_the_original_box_and_the_added_range():
    n = 64
    box = search.box(n, search.SEED, search.ADDED_SEED)
    assert [i for i, _ in box] == list(range(2 * n))
    assert [p for _, p in box[:n]] == search.design(n, search.SEED)            # the original box, as before
    for name, (lo, hi) in search.BOUNDS.items():
        lo2, hi2 = search.ADDED.get(name, (lo, hi))
        assert all(lo <= p[name] <= hi for _, p in box[:n])
        assert all(lo2 <= p[name] <= hi2 for _, p in box[n:])
    assert search.ADDED == {"unreliability_sd": (5.0, 10.0)} and search.BOUNDS["unreliability_sd"] == (0.0, 5.0)


@pytest.mark.parametrize("table, n_part, m, seed, added_seed", [
    ("search/vertical/stage1_s25.csv", search.N_SCREEN, search.M_SCREEN, search.SEED, search.ADDED_SEED),
    ("partition/vertical_s25.csv", partition.N_SETTINGS, partition.M, partition.SEED, partition.ADDED_SEED)])
def test_screens_reproduce_the_shipped_rows(tmp_path, table, n_part, m, seed, added_seed):
    box = search.box(n_part, seed, added_seed)
    df = search.screen(banks.path_for("vertical"), 25, [box[1], box[n_part + 1]], m, seed=seed, workers=2)
    write_csv(df, tmp_path / "screen.csv")                       # written and read back as the pipeline does
    assert same_rows(read_csv(tmp_path / "screen.csv"), read_csv(RESULTS / table))


def test_experiments_reproduce_the_shipped_simulation():
    chosen = json.loads((RESULTS / "selection" / "vertical_s25.json").read_text(encoding="utf-8"))
    raw = experiments.simulate(banks.path_for("vertical"), 25, Setting.from_params(chosen["params"]), 2, workers=2)
    shipped = np.load(RESULTS / "experiments" / "vertical_s25_raw.npz")
    for g in ("aphantasia", "control"):
        for j, v in enumerate(("rt", "acc")):
            assert compare.arrays_close(np.stack([r[g][j] for r in raw]), shipped[f"{v}_{g}"][:2], RTOL)[0]


@pytest.mark.skipif(not kay_data.KAY_XLSX.exists(), reason="needs Kay et al.'s data (DATA.md)")
@pytest.mark.parametrize("level", [25, 30])
def test_the_selection_rule_picks_the_shipped_setting(level):
    scored = selection.score(read_csv_frozen(RESULTS / "search" / "vertical" / f"pool_s{level}.csv"),
                             kay_data.summary(kay_data.load()))
    chosen = json.loads((RESULTS / "selection" / f"vertical_s{level}.json").read_text(encoding="utf-8"))
    assert int(scored.iloc[0].setting) == chosen["setting"]
    assert compare.arrays_close([float(scored.iloc[0].score)], [chosen["score"]], RTOL)[0]
    assert chosen["drift"]["k"] == model.DRIFT_EXPONENT and chosen["box"] == search.BOX_RECORD
