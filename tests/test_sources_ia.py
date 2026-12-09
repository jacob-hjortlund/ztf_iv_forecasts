import astropy.units as u
import numpy as np
import pytest
import sncosmo

from lightcurvelynx.astro_utils.passbands import PassbandGroup
from lightcurvelynx.astro_utils.unit_utils import flam_to_fnu
from ztf_iv_forecasts.sources_ia import build_snia_source, snia_rate, stretch_from_draws, young_fraction


def test_rate():
    assert snia_rate(np.array([0.0, 1.0, 2.0])) == pytest.approx([2.35e4, 6.647e4, 5.427e4], rel=1e-3)
    assert snia_rate(np.array([1.0 - 1e-9]))[0] == pytest.approx(snia_rate(np.array([1.0]))[0], rel=1e-6)


def test_young_fraction_and_stretch_population():
    assert young_fraction(np.array([0.0, 1.0])) == pytest.approx([0.465, 0.858], abs=2e-3)
    rng = np.random.default_rng(0)
    n = 400_000
    for z, mean in ((0.0, -0.05), (1.0, 0.26)):
        x1 = stretch_from_draws(np.full(n, z), rng.uniform(size=n), rng.uniform(size=n), rng.normal(size=n))
        assert x1.mean() == pytest.approx(mean, abs=0.01)


def test_colour_population_and_no_separate_host_dust():
    src = build_snia_source(redshift=0.3, t0=60100.0, ra=150.0, dec=20.0)
    c = src.sample_parameters(num_samples=200_000, rng_info=np.random.default_rng(1))["colour"]["c"]
    assert c.mean() == pytest.approx(0.070, abs=0.002)
    assert c.std() == pytest.approx(0.158, abs=0.003)
    assert src.rest_frame_effects == []


def _bandflux(src, times, band, state):
    return np.ravel(src.evaluate_bandfluxes(PassbandGroup.from_preset("ZTF"), times, np.full(len(times), band), state))


def test_light_curve_matches_sncosmo_for_the_sampled_parameters():
    src = build_snia_source(redshift=0.3, t0=60100.0, ra=150.0, dec=20.0)
    state = src.sample_parameters(num_samples=1, rng_info=np.random.default_rng(2))
    p = state["source"]
    model = sncosmo.Model("salt3")
    model.set(z=0.3, t0=60100.0, x0=p["x0"], x1=p["x1"], c=p["c"])
    times = 60100.0 + np.array([-10.0, 0.0, 10.0, 25.0])
    for band in "gri":
        want = model.bandflux("ztf" + band, times, zp=31.4, zpsys="ab")
        assert _bandflux(src, times, band, state) == pytest.approx(want, rel=0.01)
    peak_r = 31.4 - 2.5 * np.log10(_bandflux(src, np.array([60100.0]), "r", state)[0])
    assert 19.0 < peak_r < 25.5      # an SN Ia at z = 0.3, for any stretch and colour drawn


def test_a_source_beyond_the_model_wavelength_range_stays_finite():
    src = build_snia_source(redshift=2.0, t0=60100.0, ra=150.0, dec=20.0)
    state = src.sample_parameters(num_samples=1, rng_info=np.random.default_rng(3))
    times = 60100.0 + np.linspace(-80.0, 400.0, 25)
    for band in "gri":
        # The source's band flux may dip below zero where SALT3 does (at -20 rest-frame days here);
        # the lensed model clips band fluxes at zero, see test_unresolved.py.
        assert np.all(np.isfinite(_bandflux(src, times, band, state)))


def test_negative_salt3_flux_densities_are_kept():
    src = build_snia_source(redshift=1e-6, t0=0.0, ra=150.0, dec=20.0)
    state = src.sample_parameters(num_samples=1, rng_info=np.random.default_rng(4))
    times, waves = np.array([-19.5, -15.0, 0.0, 30.0]), np.linspace(2100.0, 9000.0, 700)
    raw = sncosmo.Model("salt3")
    p = state["source"]
    raw.set(z=1e-6, t0=0.0, x0=p["x0"], x1=p["x1"], c=p["c"])
    want = flam_to_fnu(raw.flux(times, waves), waves, wave_unit=u.AA,
                       flam_unit=u.erg / u.s / u.cm**2 / u.AA, fnu_unit=u.nJy)
    assert want.min() < 0.0                              # the model does go negative
    sed = src.evaluate_sed(times, waves, state)
    assert np.all(sed[want < 0.0] < 0.0)
    np.testing.assert_allclose(sed, want, rtol=1e-9, atol=1e-9 * np.abs(want).max())
