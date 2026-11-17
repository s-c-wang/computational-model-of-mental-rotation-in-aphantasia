"""
Regression tests: every probe, run on the release package (release_probes.py), must reproduce the golden files that
the same computation (probes.py) gave on the frozen code behind the preprint, exactly. Run from the repository root:

    python -m pytest tests/regression

Probes that read Kay et al.'s data (probes.NEEDS_KAY) are skipped when the file is absent (see DATA.md).
"""
import json
from pathlib import Path

import pytest

from mrmodel import kay_data

from . import probes, release_probes

GOLDEN = Path(__file__).resolve().parent / "golden"


def mismatches(actual, expected, path="$"):
    """Every place two JSON values differ. Exact comparison; NaN equals NaN (outputs can contain NaN)."""
    if isinstance(expected, dict) and isinstance(actual, dict):
        if actual.keys() != expected.keys():
            return [f"{path}: keys {sorted(actual)} != {sorted(expected)}"]
        return [d for k in expected for d in mismatches(actual[k], expected[k], f"{path}.{k}")]
    if isinstance(expected, list) and isinstance(actual, list):
        if len(actual) != len(expected):
            return [f"{path}: length {len(actual)} != {len(expected)}"]
        return [d for i, (a, e) in enumerate(zip(actual, expected)) for d in mismatches(a, e, f"{path}[{i}]")]
    if isinstance(expected, float) and isinstance(actual, float) and expected != expected and actual != actual:
        return []
    return [] if (type(actual) is type(expected) and actual == expected) else [f"{path}: {actual!r} != {expected!r}"]


def test_every_probe_is_ported():
    assert set(release_probes.PROBES) == set(probes.PROBES)


@pytest.mark.parametrize("name", sorted(probes.PROBES))
def test_probe_matches_frozen_code(name):
    if name in probes.NEEDS_KAY and not kay_data.KAY_XLSX.exists():
        pytest.skip("needs Kay et al.'s data (DATA.md)")
    expected = json.loads((GOLDEN / f"{name}.json").read_text(encoding="utf-8"))
    fn = release_probes.PROBES[name]
    result = fn(expected) if name in release_probes.WITH_EXPECTED else fn()
    actual = json.loads(json.dumps(probes.plain(result), allow_nan=True))
    diffs = mismatches(actual, expected)
    assert not diffs, f"{len(diffs)} differences, first: {diffs[:5]}"
