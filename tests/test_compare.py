"""
compare.py, which the checks use: exact by default; with a tolerance, numbers may differ by up to rtol * (1 + |value|)
and nothing else may differ.
"""
import json

import numpy as np
import pandas as pd

from mrmodel.compare import arrays_close, files_close, tables_close
from mrmodel.files import write_csv


def test_exact_by_default():
    assert arrays_close([1.0, np.nan], [1.0, np.nan]) == (True, 0.0)
    assert not arrays_close([1.0], [np.nextafter(1.0, 2.0)])[0]


def test_the_tolerance_is_relative_for_large_values_and_absolute_for_small_ones():
    assert arrays_close([1000.0 * (1 + 1e-13)], [1000.0], 1e-12)[0]
    assert not arrays_close([1000.0 * (1 + 1e-11)], [1000.0], 1e-12)[0]
    assert arrays_close([1e-13], [0.0], 1e-12)[0]
    assert not arrays_close([np.nan], [0.0], 1e-12)[0]
    assert not arrays_close([np.inf], [1.0], 1e-12)[0]
    assert arrays_close([np.inf], [np.inf], 1e-12)[0]


def test_tables_compare_everything_but_numbers_exactly():
    a = pd.DataFrame({"x": [1.0, 2.0], "s": ["a", "b"]})
    assert tables_close(a, a.assign(x=[1.0 + 1e-15, 2.0]), 1e-12)[0]
    assert not tables_close(a, a.assign(s=["a", "c"]), 1e-12)[0]
    assert not tables_close(a, a[["s", "x"]], 1e-12)[0]                  # the same values, the columns reordered


def test_files(tmp_path):
    a = pd.DataFrame({"setting": [0, 1], "r": [0.25, -0.5]})
    write_csv(a, tmp_path / "a.csv")
    write_csv(a.assign(r=[np.nextafter(0.25, 1.0), -0.5]), tmp_path / "b.csv")
    assert files_close(tmp_path / "a.csv", tmp_path / "a.csv") == (True, 0.0)
    assert not files_close(tmp_path / "a.csv", tmp_path / "b.csv")[0]
    assert files_close(tmp_path / "a.csv", tmp_path / "b.csv", 1e-12)[0]
    (tmp_path / "a.json").write_text(json.dumps({"k": [1.0, "x"]}), encoding="utf-8")
    (tmp_path / "b.json").write_text(json.dumps({"k": [1.0 + 1e-15, "x"]}), encoding="utf-8")
    assert files_close(tmp_path / "a.json", tmp_path / "b.json", 1e-12)[0]
    (tmp_path / "a.txt").write_text("r = 0.25", encoding="utf-8")
    (tmp_path / "b.txt").write_text("r = 0.26", encoding="utf-8")
    assert not files_close(tmp_path / "a.txt", tmp_path / "b.txt", 1e-12)[0]   # text reports must be identical
    np.savez(tmp_path / "a.npz", rt=np.array([1.0, np.nan]))
    np.savez(tmp_path / "b.npz", rt=np.array([1.0 + 1e-15, np.nan]))
    assert files_close(tmp_path / "a.npz", tmp_path / "b.npz", 1e-12)[0]
