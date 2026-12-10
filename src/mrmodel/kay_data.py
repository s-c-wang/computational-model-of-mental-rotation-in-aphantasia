"""
kay_data.py -- Kay, Keogh & Pearson's (2024) Shepard-Metzler data, and the summary the model is compared against.

The file is the per-participant summary sheet of their OSF deposit: sex, age and VVIQ, then mean correct RT and
accuracy at 0/50/100/150 deg, one block per group; there are no trial-level data. It is not redistributed here (see
DATA.md for how to obtain it). load() applies Kay et al.'s exclusions (overall accuracy below 50%; VVIQ <= 32 for
aphantasia, > 32 for controls), giving their analyzed N of 91 and 107.

The within-group correlations are over each participant's mean of the 100 and 150 deg conditions (Kay et al.'s Fig. 4):
Spearman for aphantasia, Pearson for controls, each tested at alpha = .05 / 4.
"""
import numpy as np
import pandas as pd
from scipy import stats as sps

from .paths import DATA

KAY_XLSX = DATA / "external" / "kay2024" / "Shepard-Metzler Task Data.xlsx"
GROUPS = ("aphantasia", "control")
VVIQ_CUT = 32                     # <= 32 aphantasia, > 32 controls
ACC_DECIMALS = 9                  # accuracies are rounded before ranking, so equal accuracies stay tied

# ---- Kay et al.'s numbers that the code uses; tests/test_kay.py checks them against the data where it can ----------
# their design
ANGLES = (0, 50, 100, 150)        # deg
WINDOW = (100, 150)               # the angles of their within-group correlations
KAY_N = {"aphantasia": 91, "control": 107}      # participants after exclusions
KAY_FIGURES = 12                  # figures per participant, each once as 'same' and once as 'mirror' at each angle
ALPHA_KAY = 0.05 / 4              # their Bonferroni-corrected alpha for the correlations
# the search's targets (criteria.py): their values over the window, with standard errors
KAY_RT_GAP, KAY_RT_GAP_SE = 513.0, 114.0         # ms, aphantasia minus controls (Welch SE)
KAY_B_APH, KAY_B_APH_SE = -198.0, 80.0           # ms, b = r(RT, accuracy) * SD(RT)
KAY_B_CTL, KAY_B_CTL_SE = +307.0, 79.0           # ms
KAY_ACC_GAP = 0.107                              # aphantasia minus controls
KAY_RT_GAP_0 = 161.0                             # ms, the RT gap at 0 deg
# what they report for their tests (section 3.1): (F, partial eta^2) per effect; p and d per angle. Their shared data
# reproduce the d and p exactly, and the F within 0.2% except the RT angle effect's: 501.9 from the data, 506.7 reported
KAY_REPORTED = {
    "rt": {"group": (13.45, .06), "angle": (506.7, .72), "interaction": (14.64, .07),
           "by_angle_p": (1, 1, "<.001", "<.001"), "by_angle_d": (.22, .29, .62, .77)},
    "acc": {"group": (22.79, .10), "angle": (144.87, .43), "interaction": (4.89, .02),
            "by_angle_p": (.716, .002, "<.001", "<.001"), "by_angle_d": (.32, .58, .72, .71)},
}

_COLS = ["sex", "age", "vviq"] + [f"rt_{a}" for a in ANGLES] + [f"acc_{a}" for a in ANGLES]


def _block(raw, r0, r1, group):
    d = raw.iloc[r0:r1, :len(_COLS)].copy()
    d.columns = _COLS
    for c in _COLS[1:]:
        d[c] = pd.to_numeric(d[c], errors="coerce")
    d = d.dropna(subset=["vviq"] + [f"rt_{a}" for a in ANGLES] + [f"acc_{a}" for a in ANGLES])
    acc = [f"acc_{a}" for a in ANGLES]
    if d[acc].to_numpy().max() > 1.5:                   # stored as percentages
        d[acc] = d[acc] / 100.0
    d.insert(0, "group", group)
    return d


def load(path=KAY_XLSX, exclude=True):
    """One row per participant: group, sex, age, vviq, rt_<angle> (ms), acc_<angle> (proportion)."""
    raw = pd.read_excel(path, header=None)
    first = raw[0].astype(str).str.strip()
    ctl_row = int(np.flatnonzero(first.str.lower() == "control group")[0])
    aph = _block(raw, 3, ctl_row, "aphantasia")          # rows 0-2: the group's title and two header rows
    ctl = _block(raw, ctl_row + 3, len(raw), "control")
    df = pd.concat([aph, ctl], ignore_index=True)
    if exclude:
        overall = df[[f"acc_{a}" for a in ANGLES]].mean(axis=1)
        vviq_ok = np.where(df.group == "aphantasia", df.vviq <= VVIQ_CUT, df.vviq > VVIQ_CUT)
        df = df[(overall >= 0.5) & vviq_ok].reset_index(drop=True)
    return df


def window(df, angles=WINDOW):
    """Each participant's (RT, accuracy) over `angles`, the accuracy rounded to ACC_DECIMALS."""
    rt = df[[f"rt_{a}" for a in angles]].mean(axis=1).to_numpy()
    acc = np.round(df[[f"acc_{a}" for a in angles]].mean(axis=1).to_numpy(), ACC_DECIMALS)
    return rt, acc


def arrays(df):
    """{group: (RT, accuracy)}, each participants x angles."""
    return {g: (df[df.group == g][[f"rt_{a}" for a in ANGLES]].to_numpy(float),
                df[df.group == g][[f"acc_{a}" for a in ANGLES]].to_numpy(float)) for g in GROUPS}


def _slope(y):
    return float(np.polyfit(np.asarray(ANGLES, float), np.asarray(y, float), 1)[0])


def _se_b(r, sd, n):
    """The SE of b = r * SD for bivariate normal data (delta method, with the covariance of r and SD):
    SD * sqrt((1 - r^2 / 2) / (n - 1)). A simulation at Kay et al.'s r, SD and n gives the same values."""
    return float(sd * np.sqrt((1 - r ** 2 / 2) / (n - 1)))


def summary(df):
    """The group-level statistics the model is compared with (ms and proportions)."""
    out = {"angles": list(ANGLES), "window": list(WINDOW), "alpha": ALPHA_KAY, "groups": {}}
    for g in GROUPS:
        d = df[df.group == g]
        n = len(d)
        rt, acc = window(d)
        rp = sps.pearsonr(rt, acc)
        rs = sps.spearmanr(rt, acc)
        sd_rt, sd_acc = float(rt.std(ddof=1)), float(acc.std(ddof=1))
        means_rt = [float(d[f"rt_{a}"].mean()) for a in ANGLES]
        means_acc = [float(d[f"acc_{a}"].mean()) for a in ANGLES]
        out["groups"][g] = {
            "n": n,
            "rt_by_angle": means_rt,
            "acc_by_angle": means_acc,
            "rt_se_by_angle": [float(d[f"rt_{a}"].std(ddof=1) / np.sqrt(n)) for a in ANGLES],
            "acc_se_by_angle": [float(d[f"acc_{a}"].std(ddof=1) / np.sqrt(n)) for a in ANGLES],
            "rt_sd_by_angle": [float(d[f"rt_{a}"].std(ddof=1)) for a in ANGLES],
            "rt_slope": _slope(means_rt),
            "acc_slope": _slope(means_acc),
            "win_rt_mean": float(rt.mean()), "win_acc_mean": float(acc.mean()),
            "win_rt_sd": sd_rt, "win_acc_sd": sd_acc,
            "pearson_r": float(rp.statistic), "pearson_p": float(rp.pvalue),
            "spearman_r": float(rs.statistic), "spearman_p": float(rs.pvalue),
            "b": float(rp.statistic) * sd_rt,
            "b_se": _se_b(float(rp.statistic), sd_rt, n),
        }
    A, C = out["groups"]["aphantasia"], out["groups"]["control"]
    out["rt_gap"] = A["win_rt_mean"] - C["win_rt_mean"]
    out["rt_gap_se"] = float(np.sqrt(A["win_rt_sd"] ** 2 / A["n"] + C["win_rt_sd"] ** 2 / C["n"]))
    out["acc_gap"] = A["win_acc_mean"] - C["win_acc_mean"]
    out["acc_gap_se"] = float(np.sqrt(A["win_acc_sd"] ** 2 / A["n"] + C["win_acc_sd"] ** 2 / C["n"]))
    out["rt_gap_by_angle"] = [a - c for a, c in zip(A["rt_by_angle"], C["rt_by_angle"])]
    out["acc_gap_by_angle"] = [a - c for a, c in zip(A["acc_by_angle"], C["acc_by_angle"])]
    return out
