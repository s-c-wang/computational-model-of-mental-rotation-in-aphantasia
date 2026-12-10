"""
readouts.py -- the comparison stage's readouts: one trial aligns the probe figure to the reference, perturbs the
alignment, and reads both routes' dissimilarities off the same perturbed figure.

    alignment    the best rotation about the vertical (world z) axis brings the probe into register with the
                 reference -- the one axis G&K's and Kay et al.'s rotations use. A 'same' probe aligns exactly; a
                 mirror probe keeps a residual.
    imprecision  one small rigid rotation by an angle ~ N(0, s_jit) degrees, about the vertical axis (the "vertical"
                 imprecision model, the paper's) or about a uniformly random axis (the "random" model, a robustness
                 check).
    readouts     f_spatial: the posed cube centers, each figure centered and scaled to unit RMS radius, compared cube
                            by cube (RMS of the difference).
                 f_visual:  the two rendered images, each blurred by a Gaussian of SD 1 pixel, compared pixel by
                            pixel (RMS of the difference).
"""
import numpy as np
from scipy import ndimage

IMPRECISION_MODELS = ("vertical", "random") # vertical is the one reported in the paper


def rotation_z(deg):
    """Rotation by `deg` degrees about the vertical (z) axis."""
    t = np.deg2rad(deg); c, s = np.cos(t), np.sin(t)
    return np.array([[c, -s, 0], [s, c, 0], [0, 0, 1]])


def _rms(a):
    return float(np.sqrt((np.asarray(a, float) ** 2).mean()))


def _center_scale(x):
    """A point cloud centered on its centroid and scaled to unit RMS radius (orientation untouched)."""
    xc = np.asarray(x, float); xc = xc - xc.mean(0)
    s = np.sqrt((xc ** 2).sum() / len(xc)) + 1e-12
    return xc / s


def f_spatial(points, ref_points):
    """The spatial route's dissimilarity: posed cube centers compared cube by cube."""
    return _rms(_center_scale(points) - _center_scale(ref_points))


def f_visual(image, ref_image):
    """The visual route's dissimilarity: rendered images compared pixel by pixel after a 1-px Gaussian blur."""
    a = ndimage.gaussian_filter(np.asarray(image, float), 1.0)
    b = ndimage.gaussian_filter(np.asarray(ref_image, float), 1.0)
    return _rms(a - b)


def yaw_align(points, ref_points):
    """The rotation about the vertical axis that best aligns `points` to `ref_points` (least squares about their
    centroids): phi = atan2(sum(px qy - py qx), sum(px qx + py qy))."""
    P = np.asarray(points, float); Q = np.asarray(ref_points, float)
    p, q = P - P.mean(0), Q - Q.mean(0)
    cos_term = float(np.sum(p[:, 0] * q[:, 0] + p[:, 1] * q[:, 1]))
    sin_term = float(np.sum(p[:, 0] * q[:, 1] - p[:, 1] * q[:, 0]))
    return rotation_z(float(np.degrees(np.arctan2(sin_term, cos_term))))


def perturbation(s_jit, rng, model):
    """One imprecise alignment: a rotation by an angle ~ N(0, s_jit) degrees about the vertical axis ("vertical") or
    about a uniformly random axis ("random", Rodrigues' formula)."""
    angle = rng.normal(0.0, s_jit)
    if model == "vertical":
        return rotation_z(angle)
    if model != "random":
        raise ValueError(f"model must be one of {IMPRECISION_MODELS}")
    axis = rng.normal(size=3)
    n = np.linalg.norm(axis)
    if n < 1e-12:
        return np.eye(3)
    axis = axis / n
    t = np.deg2rad(angle); c, s = np.cos(t), np.sin(t)
    x, y, z = axis
    K = np.array([[0, -z, y], [z, 0, -x], [-y, x, 0]])
    return np.eye(3) + s * K + (1.0 - c) * (K @ K)


def reference(figure, size):
    """What every trial of a figure is compared with: its cube centers and its image."""
    return {"points": figure.points, "image": figure.image(size)}


def trial(figure, mirror, kind, s_jit, size, rng, ref, model):
    """One trial: (f_spatial, f_visual) for a 'same' or 'mirror' probe, aligned and perturbed."""
    probe = figure if kind == "same" else mirror
    R = yaw_align(probe.points, figure.points)
    perturbed = probe.posed(perturbation(s_jit, rng, model) @ R @ probe.pose)
    return f_spatial(perturbed.points, ref["points"]), f_visual(perturbed.image(size), ref["image"])


def readout_trials(figure, mirror, s_jit, n_each, size, rng, model):
    """n_each 'same' trials, then n_each 'mirror' trials -> {same_spatial, same_visual, mirror_spatial,
    mirror_visual}, index-paired: entry i of a route pair comes from the same trial."""
    ref = reference(figure, size)
    out = {}
    for kind in ("same", "mirror"):
        pairs = [trial(figure, mirror, kind, s_jit, size, rng, ref, model) for _ in range(n_each)]
        out[f"{kind}_spatial"] = np.asarray([p[0] for p in pairs], float)
        out[f"{kind}_visual"] = np.asarray([p[1] for p in pairs], float)
    return out
