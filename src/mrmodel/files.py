"""
files.py -- writing and reading the results.

Written the same way on every platform: UTF-8, LF line endings, and floats as their shortest exact text (Python's
repr), so a file read back exactly gives the same numbers and a rerun on another system gives the same bytes.

Reading back has one subtlety. pandas' default float parser is not exact: it can read a number one unit in the last
place off (0.9254583333333335 becomes 0.9254583333333336). read_csv reads exactly. read_csv_frozen reads the way the
paper's pipeline read its own tables back, with the default parser; the analyses use it wherever the paper's
computations took their inputs from a saved table -- the chosen setting's parameters (from the search's pool), the
ablation's and the drift form's settings (from the partition), the size tests and the detection rates (from the
simulated experiments), and the figures' example experiment -- so that they reproduce the paper's numbers bit for bit.
"""
import json
from pathlib import Path

import pandas as pd


def write_text(path, text):
    """UTF-8 text with LF line endings, ending in a newline."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text if text.endswith("\n") else text + "\n", encoding="utf-8", newline="\n")


def write_csv(df, path, index=False):
    """A table with LF line endings; floats as their shortest exact text."""
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(path, index=index, lineterminator="\n")


def write_json(obj, path, compact=False):
    """JSON, indented unless compact, written by write_text."""
    write_text(path, json.dumps(obj, separators=(",", ":")) if compact else json.dumps(obj, indent=2))


def read_csv(path, **kw):
    """A table, every float exactly as written."""
    return pd.read_csv(path, float_precision="round_trip", **kw)


def read_csv_frozen(path, **kw):
    """A table read as the paper's pipeline read it (see the module docstring)."""
    return pd.read_csv(path, **kw)
