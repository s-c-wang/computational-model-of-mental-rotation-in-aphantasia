"""stats.py -- small statistical helpers (numpy only)."""
import numpy as np


def pearson(x, y):
    """Pearson's r, dropping pairs with a missing value; NaN with fewer than 3 pairs or a constant variable."""
    x = np.asarray(x, float); y = np.asarray(y, float)
    m = np.isfinite(x) & np.isfinite(y)
    x, y = x[m], y[m]
    if x.size < 3:
        return float("nan")
    xc, yc = x - x.mean(), y - y.mean()
    sxx, syy = float(xc @ xc), float(yc @ yc)
    if sxx <= 0 or syy <= 0:
        return float("nan")
    return float((xc @ yc) / np.sqrt(sxx * syy))


def regline(x, y):
    """Least-squares (slope, intercept) of y on x, dropping pairs with a missing value; NaN if undefined."""
    x = np.asarray(x, float); y = np.asarray(y, float)
    m = np.isfinite(x) & np.isfinite(y)
    x, y = x[m], y[m]
    if x.size < 2:
        return float("nan"), float("nan")
    mx, my = x.mean(), y.mean()
    sxx = float(((x - mx) ** 2).sum())
    if sxx <= 0:
        return float("nan"), float("nan")
    b = float(((x - mx) * (y - my)).sum() / sxx)
    return b, float(my - b * mx)


def trunc_normal(mean, sd, lo, rng, size=None):
    """Draws from N(mean, sd) truncated below at lo, by rejection (one number, or an array of `size`). sd <= 0 gives
    max(mean, lo) without drawing."""
    if sd <= 0:
        val = max(float(mean), float(lo))
        return val if size is None else np.full(size, val)
    n = 1 if size is None else int(np.prod(np.atleast_1d(size)))
    out = np.empty(n)
    filled = 0
    while filled < n:
        draw = rng.normal(mean, sd, n - filled)
        keep = draw[draw >= lo]
        out[filled:filled + keep.size] = keep
        filled += keep.size
    return float(out[0]) if size is None else out.reshape(size)


def wilson(k, n, z=1.96):
    """The 95% Wilson score interval for a proportion k / n."""
    if n == 0:
        return float("nan"), float("nan")
    p = k / n
    den = 1 + z * z / n
    c = (p + z * z / (2 * n)) / den
    h = z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / den
    return float(c - h), float(c + h)
