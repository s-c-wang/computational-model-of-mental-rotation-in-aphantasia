"""
Kay et al.'s (2024) numbers the model is compared with: their sample after exclusions, the search's magnitude targets
(criteria.py), the within-group correlations, and the recomputation of their tests (kay_tests.py) against what they
report. Skipped without their data (see DATA.md).
"""
import pytest

from mrmodel import kay_data, kay_tests

pytestmark = pytest.mark.skipif(not kay_data.KAY_XLSX.exists(), reason="needs Kay et al.'s data (DATA.md)")


@pytest.fixture(scope="module")
def df():
    return kay_data.load()


@pytest.fixture(scope="module")
def kay(df):
    return kay_data.summary(df)


def test_sample(kay):
    assert {g: kay["groups"][g]["n"] for g in kay_data.GROUPS} == kay_data.KAY_N


def test_search_targets(kay):
    a, c = kay["groups"]["aphantasia"], kay["groups"]["control"]
    assert (round(kay["rt_gap"]), round(kay["rt_gap_se"])) == (kay_data.KAY_RT_GAP, kay_data.KAY_RT_GAP_SE)
    assert (round(a["b"]), round(a["b_se"])) == (kay_data.KAY_B_APH, kay_data.KAY_B_APH_SE)
    assert (round(c["b"]), round(c["b_se"])) == (kay_data.KAY_B_CTL, kay_data.KAY_B_CTL_SE)
    assert round(kay["acc_gap"], 3) == kay_data.KAY_ACC_GAP


def test_correlations(kay):
    a, c = kay["groups"]["aphantasia"], kay["groups"]["control"]
    assert round(a["spearman_r"], 2) == -0.33 and a["spearman_p"] < kay_data.ALPHA_KAY
    assert round(c["pearson_r"], 3) == 0.365 and c["pearson_p"] < kay_data.ALPHA_KAY


def test_tests_reproduce_their_report(df):
    a = kay_data.arrays(df)
    row = kay_tests.all_tests(a["aphantasia"][0], a["control"][0], a["aphantasia"][1], a["control"][1])
    for dv, reported in kay_data.KAY_REPORTED.items():
        assert tuple(round(row[f"{dv}_d_{ang}"], 2) for ang in kay_data.ANGLES) == reported["by_angle_d"]
        for ang, p in zip(kay_data.ANGLES, reported["by_angle_p"]):
            assert row[f"{dv}_p_{ang}"] < 0.001 if p == "<.001" else abs(row[f"{dv}_p_{ang}"] - p) <= 0.0005
        for eff in ("group", "angle", "interaction"):
            if (dv, eff) == ("rt", "angle"):        # their shared data give 501.9; they report 506.7 (kay_data.py)
                assert round(row[f"{dv}_{eff}_F"], 1) == 501.9
            else:
                assert abs(row[f"{dv}_{eff}_F"] / reported[eff][0] - 1) < 0.002
