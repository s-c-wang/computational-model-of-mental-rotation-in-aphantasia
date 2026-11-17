"""
criteria.py -- how a simulated pair of groups (population.simulate_group output) compares with Kay et al.'s pattern.

Every criterion is a signed margin: positive when it holds, by how much. All use each participant's mean over Kay's
window (100 and 150 deg) unless named otherwise.

The four signs (the qualitative pattern):
    rt_gap        aphantasia's mean RT minus the controls', ms                       > 0: aphantasia slower
    acc_gap       aphantasia's mean accuracy minus the controls'                     > 0: aphantasia more accurate
    minus_r_aph   minus Pearson's r(RT, accuracy) across aphantasic participants     > 0: r < 0
    r_ctl         Pearson's r(RT, accuracy) across controls                          > 0

Kay et al.'s magnitudes that the rotation stage cannot change (rotation_stage.py), each a band of +/- 2 standard
errors around Kay's estimate (the accuracy gap: +/- 0.05):
    band_rt_gap, band_b_aph, band_b_ctl, band_acc_gap    signed distance inside the band
where b = r(RT, accuracy) * SD(RT) is the part of the between-participant RT spread that tracks accuracy, in ms. The
targets are Kay et al.'s values as used by the paper's search; tests/test_kay.py checks them against the data.

Also recorded: b and SD(RT) per group, and the difference between the groups' slopes of group-mean RT and accuracy
over all four angles (rt_slope_gap, acc_slope_gap: aphantasia's slope minus the controls'), which enter the
partition's sensitivity matrix (partition.py).
"""
import numpy as np

from .stats import pearson, regline

WINDOW = (100, 150)               # Kay et al.'s correlation window
ANGLES = (0, 50, 100, 150)        # Kay et al.'s angles

KAY_RT_GAP, KAY_RT_GAP_SE = 513.0, 114.0         # ms, window RT gap (Welch SE)
KAY_B_APH, KAY_B_APH_SE = -198.0, 77.0           # ms
KAY_B_CTL, KAY_B_CTL_SE = +307.0, 74.0           # ms
KAY_ACC_GAP, ACC_GAP_TOL = 0.107, 0.05
BAND_SE = 2.0

SIGNS = ("rt_gap", "acc_gap", "minus_r_aph", "r_ctl")
BANDS = ("band_rt_gap", "band_b_aph", "band_b_ctl", "band_acc_gap")


def window_means(participants, angles=WINDOW):
    """Each participant's (RT, accuracy) averaged over `angles`."""
    rt = np.array([np.mean([s["by_angle"][a]["rt"] for a in angles]) for s in participants])
    acc = np.array([np.mean([s["by_angle"][a]["acc"] for a in angles]) for s in participants])
    return rt, acc


def _means_by_angle(participants, angles):
    rt = np.array([np.mean([s["by_angle"][a]["rt"] for s in participants]) for a in angles])
    acc = np.array([np.mean([s["by_angle"][a]["acc"] for s in participants]) for a in angles])
    return rt, acc


def group_means(aph, ctl, angles=ANGLES):
    """{rt_aph_<angle>, acc_aph_<angle>, rt_ctl_<angle>, acc_ctl_<angle>}: group means per angle (NaN-safe for RT: a
    participant with no correct trial in a cell has no mean correct RT)."""
    out = {}
    for tag, subs in (("aph", aph), ("ctl", ctl)):
        for a in angles:
            out[f"rt_{tag}_{a}"] = float(np.nanmean([s["by_angle"][a]["rt"] for s in subs]))
            out[f"acc_{tag}_{a}"] = float(np.mean([s["by_angle"][a]["acc"] for s in subs]))
    return out


def rt_sd(participants, angles=WINDOW):
    """The between-participant SD of window RT, ms."""
    rt, _ = window_means(participants, angles)
    rt = rt[np.isfinite(rt)]
    return float(rt.std(ddof=1)) if rt.size > 1 else float("nan")


def b(participants, angles=WINDOW):
    """b = r(RT, accuracy) * SD(RT), ms."""
    rt, acc = window_means(participants, angles)
    return float(pearson(rt, acc) * rt_sd(participants, angles))


def rt_gap(aph, ctl, angles=WINDOW):
    return float(window_means(aph, angles)[0].mean() - window_means(ctl, angles)[0].mean())


def acc_gap(aph, ctl, angles=WINDOW):
    return float(window_means(aph, angles)[1].mean() - window_means(ctl, angles)[1].mean())


def r(participants, angles=WINDOW):
    """Pearson's r(RT, accuracy) across participants, over `angles`."""
    rt, acc = window_means(participants, angles)
    return float(pearson(rt, acc))


def minus_r_aph(aph, angles=WINDOW):
    rt, acc = window_means(aph, angles)
    return float(-pearson(rt, acc))


def r_ctl(ctl, angles=WINDOW):
    return r(ctl, angles)


def _slope_gap(aph, ctl, angles, j):
    x = np.asarray(angles, float)
    return float(regline(x, _means_by_angle(aph, angles)[j])[0] - regline(x, _means_by_angle(ctl, angles)[j])[0])


def rt_slope_gap(aph, ctl, angles=ANGLES):
    return _slope_gap(aph, ctl, angles, 0)


def acc_slope_gap(aph, ctl, angles=ANGLES):
    return _slope_gap(aph, ctl, angles, 1)


def _band(x, lo, hi):
    """Signed distance inside [lo, hi]: positive inside (to the nearer edge), negative outside."""
    return float(min(x - lo, hi - x))


def _band_se(x, target, se):
    return _band(x, target - BAND_SE * se, target + BAND_SE * se)


def evaluate(aph, ctl, window=WINDOW, angles=ANGLES):
    """Every criterion for one simulated pair of groups."""
    return {
        "rt_gap": rt_gap(aph, ctl, window),
        "acc_gap": acc_gap(aph, ctl, window),
        "minus_r_aph": minus_r_aph(aph, window),
        "r_ctl": r_ctl(ctl, window),
        "rt_slope_gap": rt_slope_gap(aph, ctl, angles),
        "acc_slope_gap": acc_slope_gap(aph, ctl, angles),
        "band_rt_gap": _band_se(rt_gap(aph, ctl, window), KAY_RT_GAP, KAY_RT_GAP_SE),
        "band_b_aph": _band_se(b(aph, window), KAY_B_APH, KAY_B_APH_SE),
        "band_b_ctl": _band_se(b(ctl, window), KAY_B_CTL, KAY_B_CTL_SE),
        "band_acc_gap": _band(acc_gap(aph, ctl, window), KAY_ACC_GAP - ACC_GAP_TOL, KAY_ACC_GAP + ACC_GAP_TOL),
        "b_aph": b(aph, window),
        "b_ctl": b(ctl, window),
        "sd_rt_aph": rt_sd(aph, window),
        "sd_rt_ctl": rt_sd(ctl, window),
    }


def all_signs(margins):
    """All four of Kay et al.'s signs hold."""
    return all(margins[k] > 0 for k in SIGNS)


def band_hits(margins):
    """How many of the four magnitude bands the setting lands in."""
    return sum(1 for k in BANDS if margins[k] > 0)
