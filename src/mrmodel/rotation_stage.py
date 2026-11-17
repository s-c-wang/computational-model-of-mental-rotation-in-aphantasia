"""
rotation_stage.py -- the shared rotation stage: what the comparison stage leaves out, added to each simulated
participant's mean correct RT and accuracy at each angle, the same way for both groups.

    RT~(theta)  = RT(theta) + psi_j rho0 + phi_j rho theta
    acc~(theta) = 1 - k(theta) (1 - acc(theta)),        k(theta) = k0 + k1 theta

rho (ms/deg) is the time to rotate and rho0 (ms) the time spent outside the comparison stage; psi_j and phi_j are
participant j's own factors on these two times, drawn independently, each TN(1, s; [0, inf)) divided by its mean so
that it is exactly mean-one; k(theta) is the error factor, by which every participant's error rate at angle theta is
multiplied.

The constants come from Kay et al.'s group-level data only, never from the correlations:
    rho      the mean over the two groups of (Kay's slope of RT over angle - the comparison stage's)
    rho0     the mean over groups and angles of (Kay's RT - the comparison stage's RT - rho theta)
    k0, k1   least squares on Kay's 8 group-mean accuracies (2 groups x 4 angles); k0 in [0, 1], k1 in [0, 0.05]
    s_psi, s_phi   the TN scales whose between-participant RT SDs best match Kay's at 0 deg and in the 100-150 deg
             window (both groups; a grid of 0.01)
The paper reports the factors' SDs, sigma_psi = SD(psi) and sigma_phi = SD(phi).

Two consequences carry the paper's argument: the group differences in RT pass through unchanged (rho, rho0 are shared
and psi, phi mean-one), and so does b = r(RT, accuracy) SD(RT), which psi and phi only dilute by adding RT spread
unrelated to accuracy. The accuracy difference at each angle is the comparison stage's times k(theta) > 0.

The checks of the stage's two simplifications (one independent factor each for rho and rho0; no trial-to-trial
rotation-time variability) are at the end.
"""
import numpy as np
from scipy import stats as sps
from scipy.optimize import least_squares

from .stats import trunc_normal

K_BOUNDS = ((0.0, 1.0), (0.0, 0.05))            # k0, k1
K_START = (0.5, 0.003)
SPREAD_GRID = np.round(np.arange(0.0, 2.0001, 0.01), 4)


def _tn(s):
    return sps.truncnorm(a=-1.0 / s, b=np.inf, loc=1.0, scale=s)


def tn_mean(s):
    """The mean of TN(1, s; [0, inf)) (1 for s <= 0)."""
    return 1.0 if s <= 0 else float(_tn(s).mean())


def factor_sd(s):
    """The SD of a mean-one factor of TN scale s: SD(TN(1, s)) / mean(TN(1, s))."""
    return 0.0 if s <= 0 else float(np.sqrt(_tn(s).var()) / _tn(s).mean())


def draw_factors(n, s, rng):
    """n mean-one factors: TN(1, s; [0, inf)) / its mean (all exactly 1 for s <= 0, without drawing)."""
    psi = np.ones(n) if s <= 0 else np.atleast_1d(trunc_normal(1.0, s, 0.0, rng, size=n))
    return psi / tn_mean(s)


def error_factor(angles, k0, k1):
    """k(theta) = k0 + k1 theta."""
    return k0 + k1 * np.asarray(angles, float)


def observed_accuracy(acc, angles, k0, k1):
    """acc~ = 1 - k(theta) (1 - acc), clipped to [0, 1]."""
    return np.clip(1.0 - error_factor(angles, k0, k1) * (1.0 - np.asarray(acc, float)), 0.0, 1.0)


def observe(rt, acc, angles, c, s_psi, s_phi, rng_psi, rng_phi):
    """One group's comparison-stage RT and accuracy (participants x angles) through the rotation stage with constants
    `c` (rho, rho0, k0, k1) and factor scales s_psi, s_phi -> (RT~, acc~)."""
    angles = np.asarray(angles, float)
    psi = draw_factors(rt.shape[0], s_psi, rng_psi)[:, None]
    phi = draw_factors(rt.shape[0], s_phi, rng_phi)[:, None]
    return rt + psi * c["rho0"] + phi * c["rho"] * angles, observed_accuracy(acc, angles, c["k0"], c["k1"])


def _slope(angles, y):
    return float(np.polyfit(np.asarray(angles, float), np.asarray(y, float), 1)[0])


def fit_constants(model_rt, model_acc, kay, angles):
    """rho, rho0, k0, k1 from group means: model_rt / model_acc = {group: the comparison stage's group means at
    `angles`, over the simulated experiments}; kay = kay_data.summary(). Also acc_rmse, the root-mean-square misfit
    over Kay's 8 group-mean accuracies."""
    th = np.asarray(angles, float)
    rho = float(np.mean([_slope(th, kay["groups"][g]["rt_by_angle"]) - _slope(th, model_rt[g]) for g in model_rt]))
    rho0 = float(np.mean([np.mean(np.asarray(kay["groups"][g]["rt_by_angle"]) - np.asarray(model_rt[g]) - rho * th)
                          for g in model_rt]))

    def resid(k0, k1):
        return np.concatenate([observed_accuracy(model_acc[g], th, k0, k1)
                               - np.asarray(kay["groups"][g]["acc_by_angle"]) for g in model_acc])
    fit = least_squares(lambda p: resid(*p), x0=list(K_START),
                        bounds=([b[0] for b in K_BOUNDS], [b[1] for b in K_BOUNDS]))
    k0, k1 = map(float, fit.x)
    return {"rho": rho, "rho0": rho0, "k0": k0, "k1": k1, "acc_rmse": float(np.sqrt(np.mean(resid(k0, k1) ** 2)))}


def fit_spreads(raw_var, kay, rho, rho0, window=(100, 150)):
    """The TN scales (s_psi, s_phi), one pair for both groups, whose between-participant RT SDs best match Kay's at
    0 deg and in the window (least squares over the four). raw_var = {group: (variance of the comparison stage's RT at
    0 deg, variance of its window mean)}. The observed variance at 0 deg is the raw one + SD(psi)^2 rho0^2, in the
    window also + SD(phi)^2 (rho mean(window))^2. Returns (s_psi, s_phi, {group: (fitted SD at 0 deg, in the window)})."""
    v = np.array([factor_sd(s) ** 2 for s in SPREAD_GRID])
    cw = rho * float(np.mean(window))
    loss = np.zeros((SPREAD_GRID.size, SPREAD_GRID.size))
    for g, (v0, vw) in raw_var.items():
        base = rho0 ** 2 * v[:, None]
        sd0 = np.sqrt(v0 + base)
        sdw = np.sqrt(vw + base + cw ** 2 * v[None, :])
        loss += (sd0 - kay["groups"][g]["rt_sd_by_angle"][0]) ** 2 + (sdw - kay["groups"][g]["win_rt_sd"]) ** 2
    i, j = np.unravel_index(int(np.argmin(loss)), loss.shape)
    fitted = {g: (float(np.sqrt(v0 + rho0 ** 2 * v[i])), float(np.sqrt(vw + rho0 ** 2 * v[i] + cw ** 2 * v[j])))
              for g, (v0, vw) in raw_var.items()}
    return float(SPREAD_GRID[i]), float(SPREAD_GRID[j]), fitted


# ------------------------------------------------------------------------------------- checks of the simplifications
PH_SD_180 = 0.33                  # s: rotation-time SD at 180 deg (Provost & Heathcote, 2015)
TRIALS_PER_ANGLE = 24             # Kay et al.'s design: 12 figures x same / mirror


def rt0_slope_correlation(rt, angles=(0, 50, 100, 150)):
    """For participants x angles mean RTs: r(RT at 0 deg, slope of RT over the other angles) -- Pearson and Spearman --
    and r(intercept, slope) of one fit over all angles. The first uses disjoint conditions, so shared measurement noise
    cannot bias it; the second is biased negative by it."""
    ang = np.asarray(angles, float)
    rt = rt[~np.isnan(rt).any(axis=1)]
    slope_rest = np.polyfit(ang[1:], rt[:, 1:].T, 1)[0]
    slope_all, icpt = np.polyfit(ang, rt.T, 1)
    return {"r_rt0_slope": sps.pearsonr(rt[:, 0], slope_rest).statistic,
            "r_rt0_slope_spearman": sps.spearmanr(rt[:, 0], slope_rest).statistic,
            "r_intercept_slope": sps.pearsonr(icpt, slope_all).statistic}


def trial_variability(kay, group, mult=1.0, window=(100, 150)):
    """How much trial-to-trial rotation-time variability (SD mult x 0.33 s at 180 deg, variance proportional to angle;
    Provost & Heathcote, 2015) would add to the between-participant SD of the window mean RT, given Kay et al.'s
    accuracy (the number of correct trials per angle) -> (added SD, new SD, percent increase)."""
    g = kay["groups"][group]
    acc = dict(zip(kay["angles"], g["acc_by_angle"]))
    n = {a: TRIALS_PER_ANGLE * acc[a] for a in window}
    var = np.mean([(mult * PH_SD_180 * 1000) ** 2 * (a / 180) / n[a] for a in window]) / len(window)
    added = np.sqrt(var)
    new = np.hypot(g["win_rt_sd"], added)
    return float(added), float(new), float(100 * (new / g["win_rt_sd"] - 1))
