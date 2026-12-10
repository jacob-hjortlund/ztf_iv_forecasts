import logging

import numpy as np
import pytest

from lightcurvelynx.base_models import FunctionNode
from lightcurvelynx.math_nodes.np_random import NumpyRandomFunc
from lightcurvelynx.models.caustics_lens_system import CausticsStrongLensSystem
from ztf_iv_forecasts.lens_system import FlaggedCausticsStrongLensSystem, build_lens_nodes
from ztf_iv_forecasts.magnification_bound import system_bound


def _nodes(**kwargs):
    zs = NumpyRandomFunc("uniform", low=0.3, high=1.5, outputs=["redshift"], node_label="source_z")
    return build_lens_nodes(zs.redshift, **kwargs)


def test_sigma_draws_respect_the_tilt():
    rng = np.random.default_rng(0)
    tilted = _nodes(tilt_sigma=True).sigma.sample_parameters(num_samples=20000, rng_info=rng)["sigma"]["sigma_vd"]
    plain = _nodes(tilt_sigma=False).sigma.sample_parameters(num_samples=20000, rng_info=rng)["sigma"]["sigma_vd"]
    assert tilted.min() >= 50.0 and tilted.max() <= 400.0
    assert tilted.mean() == pytest.approx(185.0, abs=3.0)
    assert plain.mean() == pytest.approx(101.4, abs=2.0)


@pytest.mark.slow
def test_the_lens_graph_survives_pickling_without_warnings():
    import warnings
    import cloudpickle
    # Built outside the block: constructing the caustics cosmology raises the upstream
    # DeprecationWarning that pyproject.toml filters; the pickling round trip itself must be clean.
    system = _nodes().system
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        clone = cloudpickle.loads(cloudpickle.dumps(system))
    got = clone.sample_parameters(num_samples=1, rng_info=np.random.default_rng(0))
    want = system.sample_parameters(num_samples=1, rng_info=np.random.default_rng(0))
    assert not got["system"]["failed"] and got["system"]["num_images"] >= 2
    assert got["sigma"]["sigma_vd"] == want["sigma"]["sigma_vd"] and got["system"]["area"] == want["system"]["area"]


@pytest.mark.slow
def test_population_draws_are_valid_lens_systems():
    state = _nodes().system.sample_parameters(num_samples=5, rng_info=np.random.default_rng(1))
    s = state["system"]
    assert not s["failed"].any() and np.all(s["area"] > 0)
    assert np.all((s["num_images"] >= 2) & (s["num_images"] <= 5))
    assert s["macro_magnifications"].shape == (5, 5)
    assert np.all(state["lens_z"]["lens_redshift"] < state["source_z"]["redshift"])
    assert np.all(state["mesh"]["min_img_sep"] <= 1e-2)


def _fixed_system(z_l=0.3, **kwargs):
    """A flagged system for a round lens with fixed parameters: Einstein radius 1 arcsec, z_s = 1."""
    import caustics
    from ztf_iv_forecasts.cosmology import caustics_cosmology
    cosmo = caustics_cosmology()
    lens = caustics.SinglePlane(cosmology=cosmo, name="lens", lenses=[
        caustics.SIE(cosmology=cosmo, name="sie", x0=0.0, y0=0.0, s=0.0),
        caustics.ExternalShear(cosmology=cosmo, name="shear", x0=0.0, y0=0.0)])
    return FlaggedCausticsStrongLensSystem(
        lens, z_s=1.0, fov=5.0, init_res=32, min_img_sep=1e-2, max_images=5, node_label="system",
        lens_parameters={"lens.z_l": z_l, "sie.q": 0.999, "sie.phi": 0.0, "sie.Rein": 1.0,
                         "shear.gamma_1": 0.0, "shear.gamma_2": 0.0}, **kwargs)


@pytest.mark.slow
def test_round_lens_cross_section_is_the_einstein_disc():
    area = _fixed_system().sample_parameters(num_samples=1, rng_info=np.random.default_rng(2))["system"]["area"]
    assert area == pytest.approx(np.pi, rel=0.03)


def test_a_bad_input_to_the_lens_system_still_raises():
    with pytest.raises(ValueError, match="must be less than z_s"):            # the lens behind the source
        _fixed_system(z_l=1.2).sample_parameters(num_samples=1, rng_info=np.random.default_rng(0))
    mu_max = NumpyRandomFunc("uniform", low=2.0, high=3.0, outputs=["mu_max"], node_label="mu_max")
    inverted = _fixed_system(mu_min=10.0, mu_max=mu_max.mu_max)              # linked, so checked per system
    with pytest.raises(ValueError, match="must be greater than mu_min"):
        inverted.sample_parameters(num_samples=1, rng_info=np.random.default_rng(0))


@pytest.fixture(scope="module")
def clean_systems():
    return _nodes().system.sample_parameters(num_samples=3, rng_info=np.random.default_rng(3))["system"]


@pytest.mark.slow
@pytest.mark.parametrize("error", [RuntimeError, ValueError, IndexError])
def test_a_solver_failure_of_any_type_is_flagged_and_leaves_other_systems_unchanged(
        error, clean_systems, monkeypatch, caplog):
    original, calls = CausticsStrongLensSystem._solve_system, {"n": 0}

    def flaky(self, lens, values, rng, device, system_index):
        calls["n"] += 1
        if calls["n"] == 2:
            raise error("the mesh did not close")
        return original(self, lens, values, rng, device, system_index)

    monkeypatch.setattr(CausticsStrongLensSystem, "_solve_system", flaky)
    got = _nodes().system.sample_parameters(num_samples=3, rng_info=np.random.default_rng(3))["system"]
    assert got["failed"].tolist() == [False, True, False]
    [record] = [r for r in caplog.records if r.name == "ztf_iv_forecasts.lens_system"]
    assert record.levelno == logging.WARNING
    assert record.getMessage() == f"Lens system 1 failed and is flagged: {error.__name__}: the mesh did not close"
    assert got["num_images"][1] == 0 and np.all(got["macro_magnifications"][1] == 0.0)
    assert np.isnan(got["area"][1]) and np.all(np.isnan(got["time_delays"][1]))
    for i in (0, 2):
        assert got["area"][i] == clean_systems["area"][i]
        np.testing.assert_array_equal(got["macro_magnifications"][i], clean_systems["macro_magnifications"][i])


def _three_peaks(u):
    """Stand-in unlensed peak magnitudes in g, r and i, from one uniform draw on [17, 27)."""
    return u, u + 0.3, u + 0.6


def test_a_bounded_lens_system_takes_its_minimum_from_the_unlensed_peaks():
    zs = NumpyRandomFunc("uniform", low=0.3, high=1.5, outputs=["redshift"], node_label="source_z")
    u = NumpyRandomFunc("uniform", low=17.0, high=27.0, outputs=["u"], node_label="peak_u")
    peaks = FunctionNode(_three_peaks, u=u.u, outputs=["peak_mag_g", "peak_mag_r", "peak_mag_i"], node_label="unlensed")
    nodes = build_lens_nodes(zs.redshift, unlensed_peaks=peaks)
    assert nodes.system.setters["mu_min"].dependency is nodes.mu_bound
    assert nodes.system.setters["estimate_mc_area"].dependency is nodes.mu_bound
    state = nodes.mu_bound.sample_parameters(num_samples=2000, rng_info=np.random.default_rng(0))   # no lens solve
    bound = state["mu_bound"]
    want = system_bound(state["unlensed"]["peak_mag_g"], state["unlensed"]["peak_mag_r"], state["unlensed"]["peak_mag_i"],
                        state["lens_z"]["lens_redshift"])
    np.testing.assert_array_equal(bound["mu_need"], want[0])
    np.testing.assert_array_equal(bound["mu_min"], want[1])
    np.testing.assert_array_equal(bound["estimate_mc_area"], np.isfinite(want[1]))
    assert 0 < np.isnan(bound["mu_min"]).sum() < 2000 and np.nanmax(bound["mu_min"]) == 30.0   # both modes, capped


def test_an_unbounded_lens_system_leaves_the_minimum_unset():
    nodes = _nodes()
    assert nodes.mu_bound is None
    assert nodes.system.setters["mu_min"].value is None and nodes.system.setters["estimate_mc_area"].value is False


def test_the_margin_reaches_the_bound_node():
    zs = NumpyRandomFunc("uniform", low=0.3, high=1.5, outputs=["redshift"], node_label="source_z")
    u = NumpyRandomFunc("uniform", low=17.0, high=27.0, outputs=["u"], node_label="peak_u")
    peaks = FunctionNode(_three_peaks, u=u.u, outputs=["peak_mag_g", "peak_mag_r", "peak_mag_i"], node_label="unlensed")
    nodes = build_lens_nodes(zs.redshift, unlensed_peaks=peaks, mu_margin_mag=0.75)
    state = nodes.mu_bound.sample_parameters(num_samples=500, rng_info=np.random.default_rng(0))
    want = system_bound(state["unlensed"]["peak_mag_g"], state["unlensed"]["peak_mag_r"], state["unlensed"]["peak_mag_i"],
                        state["lens_z"]["lens_redshift"], mu_margin_mag=0.75)
    np.testing.assert_array_equal(state["mu_bound"]["mu_min"], want[1])
    wider = build_lens_nodes(zs.redshift, unlensed_peaks=peaks, mu_margin_mag=1.5).mu_bound.sample_parameters(
        num_samples=500, rng_info=np.random.default_rng(0))
    assert np.isfinite(state["mu_bound"]["mu_min"]).sum() > np.isfinite(wider["mu_bound"]["mu_min"]).sum()
