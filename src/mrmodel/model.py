"""
model.py -- one trial's decision in the comparison stage: each route's readout becomes evidence, the evidence a drift
rate, the drifts combine, and a diffusion process turns the combined drift into a choice and a decision time.

For a route with calibration (delta_mu, sigma, c, d'; calibration.py), a readout f gives the evidence
z = (f - c) / delta_mu, about -1/2 on a typical 'same' trial and +1/2 on a typical 'mirror' trial. The drift divides
the evidence by the route's effective discriminability d~:

    spatial route   v_S = (g z_mean + z_noise) / d~_S     z_mean = sign(z) / 2, z_noise = z - z_mean, d~_S = d'_S
    visual route    v_V = z_V / d~_V                      d~_V = d'_V / kappa, f_V read with added noise
    combined        v = v_S + alpha v_V                   aphantasia: no visual route (alpha = 0)

g is the participant's ability: it scales the class-mean part of the spatial evidence, signed by the participant's
own reading (the sign of z), not by the correct answer. kappa >= 1 is the unreliability of the participant's visual
route: it widens the visual readout's within-kind SD from sigma to kappa * sigma (mean unchanged) and so divides the
route's d' by kappa. alpha >= 0 is the participant's reliance on the visual route.

The drift-form analysis (analyses/10_drift_form.py) replaces 1 / d~ by scale / d~^exponent, with
scale = d_ref^(exponent - 1). The model is exponent = 1, scale = 1, where the expressions are exactly the ones above.

The decision: a diffusion process starts at a/2 between 0 ('same') and a ('mirror') and moves by v dt + s sqrt(dt) N(0, 1)
per step of dt seconds; at the deadline it chooses the side of the start point it is on.
"""
import numpy as np


def drift_spatial(f, cal, d, ability, exponent=1.0, scale=1.0):
    """The spatial route's drift for readout f, with the route's calibration `cal` and effective d' `d`."""
    z_mean = 0.5 * np.sign(f - cal["c"])
    z_noise = (f - cal["c"]) / cal["delta_mu"] - z_mean
    return float((ability * z_mean + z_noise) / d ** exponent * scale)


def drift_visual(f, cal, d, exponent=1.0, scale=1.0):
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
