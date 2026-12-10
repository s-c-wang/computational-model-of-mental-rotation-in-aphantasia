"""
model.py -- one trial's decision in the comparison stage: each route's readout becomes evidence, the evidence a drift
rate, the drifts combine, and a diffusion process turns the combined drift into a choice and a decision time.

For a route with calibration (delta_mu, sigma, c, d'; calibration.py), a readout f gives the evidence
z = (f - c) / delta_mu, about -1/2 on a typical 'same' trial and +1/2 on a typical 'mirror' trial. The drift is the
evidence taken at face value, divided by one constant, D_REF, the same for every route, figure and participant:

    spatial route   v_S = (g z_mean + z_noise) / D_REF    z_mean = sign(z) / 2, z_noise = z - z_mean
    visual route    v_V = z_V / D_REF                     f_V read with added noise (unreliability kappa)
    combined        v = v_S + alpha v_V                   aphantasia: no visual route (alpha = 0)

No route is weighted by its reliability: every route drives the decision equally strongly on average, and a less
discriminable route only varies more from trial to trial (its evidence's SD is 1 / d~, with d~_S = d'_S and
d~_V = d'_V / kappa). g is the participant's ability: it scales the class-mean part of the spatial evidence, signed by
the participant's own reading (the sign of z), not by the correct answer. kappa >= 1 is the unreliability of the
participant's visual route: it widens the visual readout's within-kind SD from sigma to kappa * sigma (mean
unchanged) and so divides the route's d' by kappa. alpha >= 0 is the participant's reliance on the visual route.

D_REF is the median d' of the spatial route at s_jit 25 on the vertical axis (tests/test_model.py checks it against
the readout bank); it sets the overall level of drift. The drift-form analysis (analyses/10_drift_form.py) varies the
form, v = z / d~^k * D_REF^(k - 1). The model is k = 0 (DRIFT_EXPONENT, DRIFT_SCALE). The paper's first version (git
tag v1-nov2026) used k = 1, v = z / d~, where a less discriminable route drives a larger drift on average.

The decision: a diffusion process starts at a/2 between 0 ('same') and a ('mirror') and moves by
v dt + s sqrt(dt) N(0, 1) per step of dt seconds; at the deadline it chooses the side of the start point it is on.
"""
import numpy as np

D_REF = 2.8999002189295906                       # the median d' of the spatial route at s_jit 25, vertical axis
DRIFT_EXPONENT = 0.0                             # the drift form v = z / d~^k * D_REF^(k - 1): the model is k = 0
DRIFT_SCALE = D_REF ** (DRIFT_EXPONENT - 1.0)    # = 1 / D_REF, computed as drift_form.scale computes it
DRIFT_RECORD = {"form": "v = z / d~^k * d_ref^(k - 1)", "k": DRIFT_EXPONENT, "d_ref": D_REF, "scale": DRIFT_SCALE}


def drift_spatial(f, cal, d, ability, exponent=DRIFT_EXPONENT, scale=DRIFT_SCALE):
    """The spatial route's drift for readout f, with the route's calibration `cal` and effective d' `d`."""
    z_mean = 0.5 * np.sign(f - cal["c"])
    z_noise = (f - cal["c"]) / cal["delta_mu"] - z_mean
    return float((ability * z_mean + z_noise) / d ** exponent * scale)


def drift_visual(f, cal, d, exponent=DRIFT_EXPONENT, scale=DRIFT_SCALE):
    """The visual route's drift for readout f, with the route's calibration `cal` and effective d' `d`."""
    return float((f - cal["c"]) / cal["delta_mu"] / d ** exponent * scale)


def read_visual(f, sigma, unreliability, rng):
    """The visual readout as read with unreliability kappa: N(0, sigma^2 (kappa^2 - 1)) added, which widens the
    within-kind SD from sigma to kappa * sigma. No draw when kappa = 1."""
    added_var = sigma ** 2 * (unreliability ** 2 - 1.0)
    if added_var <= 0.0:
        return float(f)
    return float(f + rng.normal(0.0, np.sqrt(added_var)))


def diffuse(v, a, s, dt, max_t, rng):
    """One diffusion process -> (decision time in s, chose 'mirror')."""
    x = 0.5 * a
    sd = s * np.sqrt(dt)
    n_max = int(max_t / dt)
    for step in range(1, n_max + 1):
        x += v * dt + sd * rng.standard_normal()
        if x >= a:
            return step * dt, True
        if x <= 0.0:
            return step * dt, False
    return max_t, bool(x > 0.5 * a)
