"""
compare.py -- compare recomputed results with the shipped ones, exactly or to a relative tolerance.

On the machine that produced the results every value is reproduced exactly (rtol = 0). On another machine, values
computed through numerical libraries can differ in their last bits: correlations go through a BLAS dot product whose
kernel depends on the processor, p-values through the platform's math library. With rtol > 0, two
numbers count as equal when |a - b| <= rtol * (1 + |b|); text, counts and every non-numeric value must still be equal.
"""
import json

import numpy as np
import pandas as pd

from .files import read_csv


def _numeric(a):
    return a.dtype.kind in "fiu"


def arrays_close(a, b, rtol=0.0):
    """(equal, largest difference) for two arrays of the same shape; NaN equals NaN. The difference is
    |a - b| / (1 + |b|): relative for large values, absolute for small ones."""
    a, b = np.asarray(a), np.asarray(b)
    if a.shape != b.shape:
        return False, float("inf")
    if not (_numeric(a) and _numeric(b)):
        same = (a == b) | (pd.isna(a) & pd.isna(b))
        return bool(np.all(same)), (0.0 if np.all(same) else float("inf"))
    a, b = a.astype(float), b.astype(float)
    same = (a == b) | (np.isnan(a) & np.isnan(b))
    with np.errstate(invalid="ignore"):                        # inf - inf, where the two are equal anyway
        diff = np.where(same, 0.0, np.abs(a - b))
    if np.isnan(diff).any():                                   # NaN on one side only
        return False, float("inf")
    scale = 1.0 + np.abs(np.where(same, 0.0, b))
    rel = float(np.max(diff / scale, initial=0.0))
    return bool(np.all(diff <= rtol * scale)), rel


def tables_close(new, old, rtol=0.0):
    """(equal, largest difference as in arrays_close) for two tables with the same columns, column by column."""
    if list(new.columns) != list(old.columns) or len(new) != len(old):
        return False, float("inf")
    worst, ok = 0.0, True
    for c in new.columns:
        a, b = new[c].to_numpy(), old[c].to_numpy()
        if _numeric(a) != _numeric(b):
            a, b = a.astype(object), b.astype(object)
        same, rel = arrays_close(a, b, rtol)
        ok &= same
        worst = max(worst, rel)
    return ok, worst


def _json_close(a, b, rtol):
    if isinstance(a, bool) or isinstance(b, bool) or isinstance(a, str) or a is None:
        return a == b, 0.0
    if isinstance(a, (int, float)) and isinstance(b, (int, float)):
        return arrays_close(np.array([a], float), np.array([b], float), rtol)
    if isinstance(a, dict) and isinstance(b, dict):
        if list(a) != list(b):
            return False, float("inf")
        pairs = [(a[k], b[k]) for k in a]
    elif isinstance(a, list) and isinstance(b, list):
        if len(a) != len(b):
            return False, float("inf")
        pairs = list(zip(a, b))
    else:
        return False, float("inf")
    worst, ok = 0.0, True
    for x, y in pairs:
        same, rel = _json_close(x, y, rtol)
        ok &= same
        worst = max(worst, rel)
    return ok, worst


def files_close(new, old, rtol=0.0):
    """(equal, largest difference as in arrays_close) for two result files: byte for byte, or, for CSV, JSON and NPZ
    files with rtol > 0, value for value. Text reports are compared byte for byte (their numbers are rounded)."""
    if new.read_bytes() == old.read_bytes():
        return True, 0.0
    if rtol <= 0:
        return False, float("inf")
    if new.suffix == ".csv":
        return tables_close(read_csv(new), read_csv(old), rtol)
    if new.suffix == ".json":
        return _json_close(json.loads(new.read_text(encoding="utf-8")), json.loads(old.read_text(encoding="utf-8")),
                           rtol)
    if new.suffix == ".npz":
        with np.load(new) as a, np.load(old) as b:
            if sorted(a.files) != sorted(b.files):
                return False, float("inf")
            results = [arrays_close(a[k], b[k], rtol) for k in a.files]
        return all(s for s, _ in results), max((r for _, r in results), default=0.0)
    return False, float("inf")
