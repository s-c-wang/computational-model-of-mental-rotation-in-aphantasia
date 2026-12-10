"""
calibration.py -- a route's same/mirror readouts summarized as the four numbers its drift needs.

    delta_mu  mean(mirror) - mean(same)                   the separation of the two kinds of trial
    sigma     sqrt((var(same) + var(mirror)) / 2)         the pooled within-kind SD
    d_prime   delta_mu / sigma
    c         the criterion that maximizes balanced accuracy, 0.5 (P(same < c) + P(mirror > c)), over a grid of 512
              thresholds; the median of the thresholds within half a trial's worth of the maximum. The readouts are
              skewed and unequally variable, so the midpoint would not be optimal.

d_prime_auc, sqrt(2) * Phi^-1(AUC), is recorded as a check on the Gaussian d' and is not used by the model.
"""
from dataclasses import asdict, dataclass

import numpy as np
from scipy.stats import norm


@dataclass
class RouteCalibration:
    """One route's calibration at one level (the module docstring defines each number)."""
    delta_mu: float
    sigma: float
    c: float
    d_prime: float
    d_prime_auc: float

    def as_dict(self):
        return asdict(self)


def auc(d_same, d_mirror):
    """P(a mirror readout exceeds a same readout), ties counting half."""
    ds = np.asarray(d_same, float)[:, None]
    dm = np.asarray(d_mirror, float)[None, :]
    return float((dm > ds).mean() + 0.5 * (dm == ds).mean())


def _threshold_grid(d_same, d_mirror, n):
    ds = np.asarray(d_same, float); dm = np.asarray(d_mirror, float)
    lo = min(ds.min(), dm.min()); hi = max(ds.max(), dm.max())
    pad = 0.02 * (hi - lo + 1e-9)
    cs = np.linspace(lo - pad, hi + pad, n)
    fa = np.array([(ds > c).mean() for c in cs])
    hit = np.array([(dm > c).mean() for c in cs])
    return cs, fa, hit


def accuracy_max_criterion(d_same, d_mirror, n=512):
    """The criterion c maximizing balanced accuracy (see the module docstring)."""
    cs, fa, hit = _threshold_grid(d_same, d_mirror, n)
    acc = 0.5 * ((1.0 - fa) + hit)
    tol = 0.5 / min(len(d_same), len(d_mirror))
    best = acc >= acc.max() - tol
    return float(np.median(cs[best]))


def calibrate(d_same, d_mirror):
    """One route's readouts on 'same' and on 'mirror' trials -> RouteCalibration."""
    d_same = np.asarray(d_same, float); d_mirror = np.asarray(d_mirror, float)
    delta_mu = float(d_mirror.mean() - d_same.mean())
    sigma = float(np.sqrt(0.5 * (d_same.var() + d_mirror.var())))
    c = accuracy_max_criterion(d_same, d_mirror)
    d_prime = delta_mu / sigma if sigma > 1e-12 else float("inf")
    a = min(max(auc(d_same, d_mirror), 1e-6), 1 - 1e-6)
    return RouteCalibration(delta_mu=delta_mu, sigma=sigma, c=c, d_prime=d_prime,
                            d_prime_auc=float(np.sqrt(2.0) * norm.ppf(a)))
