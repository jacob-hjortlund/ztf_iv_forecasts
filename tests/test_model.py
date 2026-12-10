import cloudpickle
import numpy as np
import pytest

from lightcurvelynx.simulate import simulate_lightcurves
from ztf_iv_forecasts.model import SN_CLASSES, Z_MAX_DEFAULT, Z_MIN, build_setup

KEYS = ["source_z.redshift", "explosion.t0", "sky.ra", "sky.dec", "mw_ebv.ebv", "lens_z.lens_redshift",
        "sigma.sigma_vd", "axis_ratio.q", "shear.gamma", "einstein_radius.Rein", "system.area",
        "system.failed", "system.num_images", "system.macro_magnifications", "system.time_delays"]


def test_classes_and_settings():
    from ztf_iv_forecasts.magnification_bound import bound_settings

    assert SN_CLASSES == ("Ia", "II", "IIb", "IIn", "Ib", "Ic", "Ic-BL")
    setup = build_setup("Ia", z_max=1.2, tilt_sigma=False, n_nights=900)
    assert setup.settings == {"sn_class": "Ia", "z_min": 0.01, "z_max": 1.2, "tilt_sigma": False,
                              "n_nights": 900, "rest_window": (-25.0, 110.0), "lf_model": "goldstein19",
                              "sampling": "mu_bounded"} | bound_settings()      # the bounded sampling by default
    caustic = build_setup("Ia", z_max=1.2, tilt_sigma=False, n_nights=900, mu_bounded=False)
    assert caustic.settings == {"sn_class": "Ia", "z_min": 0.01, "z_max": 1.2, "tilt_sigma": False,
                                "n_nights": 900, "rest_window": (-25.0, 110.0), "lf_model": "goldstein19",
                                "sampling": "caustic"}
    with pytest.raises(ValueError):
        build_setup("Ibn")


def _source_draws(setup, seed=3):
    state = setup.model.source_model.sample_parameters(num_samples=4, rng_info=np.random.default_rng(seed))
    return {key: np.asarray(value).tolist() for key, value in state.to_dict().items()}


def test_the_luminosity_function_model_is_checked_and_recorded():
    with pytest.raises(ValueError, match="li11"):
        build_setup("Ia", lf_model="li11")                              # checked for SN Ia too
    with pytest.raises(ValueError, match="li11"):
        build_setup("II", lf_model="li11")
    goldstein = build_setup("IIn", lf_model="goldstein19")
    assert goldstein.settings["lf_model"] == "goldstein19"
    assert "peak_mag_b.peak_mag_b" in _source_draws(goldstein)
    assert "peak_mag_b.peak_mag_b" not in _source_draws(build_setup("IIn", lf_model="vincenzi21"))
    assert "peak_mag_b.peak_mag_b" in _source_draws(build_setup("IIn"))          # the default is goldstein19
    # For SN Ia the model changes nothing but the record.
    ia = build_setup("Ia", lf_model="goldstein19")
    assert ia.settings["lf_model"] == "goldstein19"
    assert _source_draws(ia) == _source_draws(build_setup("Ia", lf_model="vincenzi21"))


def test_z_max_is_bounded_by_the_redshift_range_the_survey_is_built_for():
    for z_max in (0.0, Z_MIN, Z_MAX_DEFAULT + 0.01, float("nan")):
        with pytest.raises(ValueError, match="z_max"):
            build_setup("Ia", z_max=z_max)
    assert build_setup("Ia", z_max=Z_MAX_DEFAULT).settings["z_max"] == Z_MAX_DEFAULT
    assert build_setup("Ia", z_max=Z_MIN + 0.01).settings["z_max"] == Z_MIN + 0.01


@pytest.mark.slow
@pytest.mark.parametrize("sn_class,extra", [("Ia", ["stretch.x1", "colour.c"]),
                                           ("IIn", ["template.template_index", "host_av.av", "mag_shift.mag_shift"])])
def test_a_class_simulates_end_to_end(sn_class, extra):
    # The model and the sampling these draws were checked with.
    setup = build_setup(sn_class, z_max=0.8, lf_model="vincenzi21", mu_bounded=False)
    res = simulate_lightcurves(setup.model, 3, setup.survey, rest_time_window_offset=setup.rest_window,
                               rng=np.random.default_rng(0), progress_bar=False)
    assert len(res) == 3
    for _, row in res.iterrows():
        params = row["params"]
        assert all(key in params for key in KEYS + extra)
        flux = np.asarray(row["lightcurve"]["flux_perfect"], dtype=float)
        assert len(flux) > 100 and np.all(np.isfinite(flux)) and np.all(flux >= 0.0) and flux.max() > 0.0
        assert set(np.asarray(row["lightcurve"]["filter"], dtype=str)) == {"g", "r", "i"}
        assert params["lens_z.lens_redshift"] < params["source_z.redshift"]


@pytest.mark.slow
def test_milky_way_dust_dims_the_summed_flux():
    # The model and the sampling this draw was checked with.
    setup = build_setup("IIn", z_max=0.3, lf_model="vincenzi21", mu_bounded=False)
    state = setup.model.sample_parameters(num_samples=1, rng_info=np.random.default_rng(5))
    assert not state["system"]["failed"]
    times = state["explosion"]["t0"] + np.array([5.0, 20.0, 40.0])

    def flux(band):
        return np.ravel(setup.model.evaluate_bandfluxes(setup.survey.passbands, times, np.full(3, band), state))

    dusty = {band: flux(band) for band in "gri"}
    setup.model.obs_frame_effects.clear()
    clean = {band: flux(band) for band in "gri"}
    ebv = state["mw_ebv"]["ebv"]
    a = {band: -2.5 * np.log10(dusty[band] / clean[band]) for band in "gri"}
    assert np.all(clean["g"] > 0.0) and ebv > 0.0
    assert np.all(a["g"] > a["r"]) and np.all(a["r"] > a["i"]) and np.all(a["i"] > 0.0)
    assert np.median(a["g"]) / ebv == pytest.approx(3.7, abs=0.4)


@pytest.mark.slow
def test_the_model_survives_pickling_to_a_worker():
    setup = build_setup("Ia", mu_bounded=False)       # the caustic model; the bounded one has its own tests below
    clone = cloudpickle.loads(cloudpickle.dumps(setup.model))
    state = clone.sample_parameters(num_samples=2, rng_info=np.random.default_rng(1))
    assert state["system"]["area"].shape == (2,)


def test_a_bounded_setup_records_its_bound_and_wires_the_unlensed_peaks_into_the_lens():
    from ztf_iv_forecasts.magnification_bound import bound_settings

    setup = build_setup("IIn", mu_bounded=True)
    assert setup.settings["sampling"] == "mu_bounded"
    assert {key: setup.settings[key] for key in bound_settings()} == bound_settings()
    assert not set(bound_settings()) & set(build_setup("IIn", mu_bounded=False).settings)
    system = setup.model.setters["macro_magnifications"].dependency
    bound = system.setters["mu_min"].dependency
    state = bound.sample_parameters(num_samples=3, rng_info=np.random.default_rng(2))     # no lens solve
    assert {"unlensed", "mu_bound", "source", "lens_z"} <= set(state.states)
    assert np.all(np.isfinite(state["unlensed"]["peak_mag_r"]))
    caustic = build_setup("IIn", mu_bounded=False).model.setters["macro_magnifications"].dependency
    assert caustic.setters["mu_min"].value is None


@pytest.mark.slow
def test_the_bound_changes_only_the_source_positions_of_the_systems_drawn_in_a_region():
    """With one seed, a bounded and an unbounded model draw the same sources and lenses; the systems drawn in
    caustic mode are identical, and only those drawn in a magnification region differ, in the lens node."""
    def draw(mu_bounded):
        # A margin of 1.5 mag, with which this case was built: some systems in a region, some not.
        options = {"mu_bounded": True, "mu_margin_mag": 1.5} if mu_bounded else {"mu_bounded": False}
        state = build_setup("Ia", **options).model.sample_parameters(
            num_samples=6, rng_info=np.random.default_rng(3))
        return {key: np.asarray(value) for key, value in state.to_dict().items()}

    plain, bounded = draw(False), draw(True)
    region = np.isfinite(bounded["mu_bound.mu_min"].astype(float))
    assert 0 < region.sum() < 6
    for key, value in plain.items():
        if key == "system.mu_min" or key == "system.estimate_mc_area":   # the inputs the bound sets
            continue
        if key.startswith("system.") or key.startswith("lensed."):     # the lens node's outputs, and copies
            np.testing.assert_array_equal(bounded[key][~region], value[~region], err_msg=key)
        else:
            np.testing.assert_array_equal(bounded[key], value, err_msg=key)
    assert np.all(bounded["system.mc_area"][region] > 0) and np.all(np.isnan(bounded["system.mc_area"][~region]))


def _bound_draws(setup, seed=4):
    """The draws of a bounded setup up to its bound node (sources, lens redshift, unlensed peaks, mu_min),
    without a lens solve."""
    bound = setup.model.setters["macro_magnifications"].dependency.setters["mu_min"].dependency
    state = bound.sample_parameters(num_samples=3, rng_info=np.random.default_rng(seed))
    return {key: np.asarray(value).tolist() for key, value in state.to_dict().items()}


@pytest.mark.parametrize("sn_class,options", [("Ia", {"mu_bounded": True}),
                                              ("IIn", {"mu_bounded": True, "lf_model": "goldstein19"}),
                                              ("II", {"lf_model": "goldstein19", "mu_bounded": False})])
def test_a_setup_survives_the_pickles_that_carry_it_to_the_workers(sn_class, options):
    """Worker processes receive the model by the standard pickle; cloudpickle is checked as well."""
    import pickle

    setup = build_setup(sn_class, **options)
    for module in (pickle, cloudpickle):
        clone = pickle.loads(module.dumps(setup))
        assert clone.settings == setup.settings
        assert _source_draws(clone) == _source_draws(setup)
        if options.get("mu_bounded"):
            draws = _bound_draws(clone)
            np.testing.assert_equal(draws, _bound_draws(setup))
            assert "mu_bound.mu_min" in draws and "unlensed.peak_mag_r" in draws


def test_a_bounded_setup_takes_and_records_its_margin():
    setup = build_setup("Ia", mu_bounded=True, mu_margin_mag=0.75)
    assert setup.settings["mu_margin_mag"] == 0.75
    draws = _bound_draws(setup)
    from ztf_iv_forecasts.magnification_bound import bounded_mu_min

    np.testing.assert_array_equal(draws["mu_bound.mu_min"], bounded_mu_min(draws["mu_bound.mu_need"], mu_margin_mag=0.75))
    np.testing.assert_equal(_bound_draws(build_setup("Ia", mu_bounded=True, mu_margin_mag=0.5)),
                            _bound_draws(build_setup("Ia", mu_bounded=True)))
    assert build_setup("Ia", mu_bounded=True).settings["mu_margin_mag"] == 0.5    # the default


def test_a_margin_is_refused_without_the_bound_or_below_its_minimum():
    with pytest.raises(ValueError, match="mu_margin_mag.*mu_bounded"):
        build_setup("Ia", mu_bounded=False, mu_margin_mag=0.75)   # it would be silently unused
    with pytest.raises(ValueError, match="mu_margin_mag"):
        build_setup("Ia", mu_bounded=True, mu_margin_mag=0.4)
    assert "mu_margin_mag" not in build_setup("Ia", mu_bounded=False, mu_margin_mag=0.5).settings  # the default
    with pytest.raises(ValueError, match="mu_margin_mag.*mu_bounded"):
        build_setup("Ia", mu_bounded=False, mu_margin_mag=1.5)  # the old default is no longer the default
