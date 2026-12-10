"""The model's stated properties (model.py, population.py, stats.py, rotation_stage.py), checked directly."""
import numpy as np

from mrmodel import model, population, rotation_stage, stats

CAL = {"c": 0.25, "delta_mu": 0.2}


def test_the_drift_is_the_evidence_at_face_value():
    """k = 0: the drift is the evidence divided by D_REF, whatever the route's discriminability d."""
    for f in np.linspace(0.0, 0.6, 61):
        z = (f - CAL["c"]) / CAL["delta_mu"]
        for d in (0.5, 2.0, 5.0):
            assert np.isclose(model.drift_spatial(f, CAL, d, ability=1.0), z / model.D_REF, rtol=0, atol=1e-12)
            assert np.isclose(model.drift_visual(f, CAL, d), z / model.D_REF, rtol=0, atol=1e-12)


def test_the_first_versions_drift_form():
    """k = 1 (the paper's first version, git tag v1-nov2026): the evidence divided by the route's discriminability."""
    z = (0.4 - CAL["c"]) / CAL["delta_mu"]
    assert np.isclose(model.drift_visual(0.4, CAL, 2.0, exponent=1.0, scale=1.0), z / 2.0, rtol=0, atol=1e-12)


def test_settings_default_to_the_model():
    s = population.Setting.from_params(dict.fromkeys(population.PARAMETERS, 1.0))
    assert s.drift_exponent == 0.0 and s.drift_scale == model.D_REF ** -1.0 == 1 / model.D_REF


def test_ability_scales_the_class_mean_not_the_scatter():
    f1, f2 = 0.40, 0.42                                     # two readings on the same side of the criterion
    for g in (0.5, 1.0, 4.0):
        step = model.drift_spatial(f2, CAL, 2.0, g) - model.drift_spatial(f1, CAL, 2.0, g)
        assert np.isclose(step, (f2 - f1) / CAL["delta_mu"] / model.D_REF)
    assert model.drift_spatial(0.40, CAL, 2.0, 4.0) > model.drift_spatial(0.40, CAL, 2.0, 1.0) > 0


def test_visual_noise_only_with_unreliability():
    rng = np.random.default_rng(0)
    before = rng.bit_generator.state
    assert model.read_visual(0.3, 0.05, 1.0, rng) == 0.3 and rng.bit_generator.state == before
    xs = np.array([model.read_visual(0.3, 0.05, 3.0, rng) for _ in range(20000)])
    assert abs(xs.mean() - 0.3) < 0.003 and abs(xs.std() - 0.05 * np.sqrt(8)) < 0.003   # SD to kappa * sigma


def test_diffusion():
    t, mirror = model.diffuse(200.0, 2.4, 1.0, 0.003, 8.0, np.random.default_rng(1))
    assert mirror and t < 0.05                              # a strong positive drift: 'mirror', fast
    t, mirror = model.diffuse(0.0, 2.4, 0.0, 0.003, 0.03, np.random.default_rng(1))
    assert t == 0.03 and not mirror                         # no drift, no noise: the deadline


def test_no_spread_draws_nothing():
    rng = np.random.default_rng(2)
    before = rng.bit_generator.state
    assert stats.trunc_normal(0.3, 0.0, 1.0, rng) == 1.0 and rng.bit_generator.state == before
    assert (rotation_stage.draw_factors(5, 0.0, rng) == 1.0).all() and rng.bit_generator.state == before


def test_speed_factors_are_mean_one():
    x = rotation_stage.draw_factors(200000, 0.96, np.random.default_rng(3))
    assert abs(x.mean() - 1) < 0.01 and (x >= 0).all() and abs(x.std() - rotation_stage.factor_sd(0.96)) < 0.01


def test_error_factor_keeps_the_ceiling_and_the_sign_of_differences():
    angles = np.array([0, 50, 100, 150])
    acc = np.array([[1.0, 0.9, 0.8, 0.7], [0.95, 0.85, 0.7, 0.6]])
    out = rotation_stage.observed_accuracy(acc, angles, 0.333, 0.00417)
    assert out[0, 0] == 1.0 and (out <= 1).all() and (out >= acc).all()
    assert (np.sign(out[0] - out[1]) == np.sign(acc[0] - acc[1])).all()
