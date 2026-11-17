"""
detection.py -- how often an experiment of Kay et al.'s size detects the within-group correlations (significant in
Kay's directions: aphantasia Spearman r < 0, controls Pearson r > 0).

    power()               the chance for a true correlation r and sample size n (Fisher z), used by the selection rule
                          (selection.py) with r = b / Kay et al.'s SD(RT)
    model_rates()         the share of simulated experiments that detect each and both (experiments.py's replicates)
    kay_replications()    the benchmark: replications drawn from Kay et al.'s own participants (bootstrap within each
                          group, 5000 studies, seed 1)
"""
import numpy as np
from scipy import stats as sps

from . import kay_data

B, SEED = 5000, 1


def power(r, n, alpha=kay_data.ALPHA_KAY):
    """P(a sample of n shows a significant positive Pearson r, two-sided alpha) when the true correlation is r."""
    t = sps.t.ppf(1 - alpha / 2, n - 2)
    r_crit = t / np.sqrt(t ** 2 + n - 2)
    return float(1 - sps.norm.cdf((np.arctanh(r_crit) - np.arctanh(r)) * np.sqrt(n - 3)))


def model_rates(replicates, alpha):
    """(aphantasia, controls, both): the share of experiments (rows with spearman_aph, spearman_p_aph, pearson_ctl,
    pearson_p_ctl) that detect each correlation at `alpha`."""
    a = (replicates.spearman_aph < 0) & (replicates.spearman_p_aph < alpha)
    c = (replicates.pearson_ctl > 0) & (replicates.pearson_p_ctl < alpha)
    return float(a.mean()), float(c.mean()), float((a & c).mean())


def kay_replications(df, alpha=kay_data.ALPHA_KAY, B=B, seed=SEED):
    """(aphantasia, controls, both): the share of B studies, each resampling Kay et al.'s participants with
    replacement within each group, that detect each correlation at `alpha`."""
    ra, aa = kay_data.window(df[df.group == "aphantasia"])
    rc, ac = kay_data.window(df[df.group == "control"])
    rng = np.random.default_rng(seed)
    a_ok = c_ok = both = 0
    for _ in range(B):
        ia, ic = rng.integers(0, len(ra), len(ra)), rng.integers(0, len(rc), len(rc))
        s, p = sps.spearmanr(ra[ia], aa[ia]), sps.pearsonr(rc[ic], ac[ic])
        x = s.statistic < 0 and s.pvalue < alpha
        y = p.statistic > 0 and p.pvalue < alpha
        a_ok += x
        c_ok += y
        both += x and y
    return a_ok / B, c_ok / B, both / B
