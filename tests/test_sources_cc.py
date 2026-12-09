import functools

import astropy.units as u
import numpy as np
import pytest
import sncosmo

from lightcurvelynx.astro_utils.passbands import PassbandGroup
from lightcurvelynx.astro_utils.unit_utils import flam_to_fnu, fnu_to_flam
from ztf_iv_forecasts import sources_cc as cc
from ztf_iv_forecasts.cosmology import COSMO


def _bandflux(src, times, band, state):
    return np.ravel(src.evaluate_bandfluxes(PassbandGroup.from_preset("ZTF"), times, np.full(len(times), band), state))


def test_fractions_and_rate():
    assert sum(cc.CC_FRACTIONS.values()) == pytest.approx(1.0)
    assert cc.CC_FRACTIONS["II"] == pytest.approx(0.6496, abs=1e-4)
    total = sum(cc.cc_rate(np.array([0.0, 1.0]), k) for k in cc.CC_CLASSES)
    assert total == pytest.approx([1.01e5, 1.01e5 * 5.792], rel=1e-3)


def test_template_sets():
    counts = {k: len(cc.templates_for_class(k)) for k in cc.CC_CLASSES}
    assert counts == {"II": 22, "IIb": 11, "IIn": 6, "Ib": 13, "Ic": 7, "Ic-BL": 6}
    assert "v19-1999dn-corr" in cc.templates_for_class("Ib")
    assert all("1987a" not in name for k in cc.CC_CLASSES for name in cc.templates_for_class(k))


def test_host_dust_distribution():
    u = (np.arange(200_000) + 0.5) / 200_000
    av = cc.host_av_from_quantile(u)
    assert av.min() >= 0.0 and av.max() <= 3.0
    assert np.median(av) == pytest.approx(0.496, abs=0.005)
    assert av.mean() == pytest.approx(0.671, abs=0.005)
    assert cc.R_EXTINCTION_COEFF == pytest.approx(0.822, abs=0.003)


def test_outlier_templates_are_corrected():
    assert cc.native_peak_mag("v19-1993j-corr") == pytest.approx(-13.14 - 2.23, abs=0.02)
    assert cc.native_peak_mag("v19-2011bm-corr") == pytest.approx(-13.92 - 3.30, abs=0.02)


@pytest.mark.parametrize("sn_class", cc.CC_CLASSES)
def test_calibration_reproduces_the_luminosity_function(sn_class):
    cal = cc.calibrate_class(sn_class)
    assert cal.matched
    rng = np.random.default_rng(0)
    n = 400_000
    names = cc.templates_for_class(sn_class)
    native = np.array([cc.native_peak_mag(t) for t in names])[rng.integers(0, len(names), n)]
    peak = native + cal.offset + rng.normal(0.0, cal.smear, n) \
        + cc.R_EXTINCTION_COEFF * cc.host_av_from_quantile(rng.uniform(size=n))
    mean, rms = cc.LF_TARGETS[sn_class]
    assert peak.mean() == pytest.approx(mean, abs=0.02)
    assert peak.std() == pytest.approx(rms, abs=0.03)


def test_light_curve_matches_sncosmo_before_host_dust():
    src = cc.build_cc_source("IIn", redshift=0.2, t0=60100.0, ra=150.0, dec=20.0)
    state = src.sample_parameters(num_samples=1, rng_info=np.random.default_rng(1))
    p = state["source"]
    name = cc.templates_for_class("IIn")[int(p["template_index"])]
    model = sncosmo.Model(name)
    model.set(z=0.2, t0=60100.0)
    model.set_source_peakabsmag(sncosmo.get_source(name).peakmag("bessellr", "vega") + p["mag_shift"],
                                "bessellr", "vega", cosmo=COSMO)
    times = 60100.0 + np.array([0.0, 15.0, 40.0])
    src.rest_frame_effects.clear()        # compare the bare template; dust is tested separately
    for band in "gri":
        want = model.bandflux("ztf" + band, times, zp=31.4, zpsys="ab")
        assert _bandflux(src, times, band, state) == pytest.approx(want, rel=0.01)


@pytest.mark.parametrize("sn_class", ["II", "Ib"])
def test_the_source_emits_the_peak_absolute_magnitude_its_parameters_give(sn_class):
    """The peak rest-frame Bessell R (Vega) absolute magnitude of the light the assembled source emits,
    host dust included, against the template's calibrated peak plus its sampled offset plus A_R."""
    src = cc.build_cc_source(sn_class, redshift=0.1, t0=60100.0, ra=150.0, dec=20.0)
    src.set_apply_redshift(False)         # rest-frame light, so its magnitude minus distmod is absolute
    calibration = cc.calibrate_class(sn_class)
    band = sncosmo.get_bandpass("bessellr")
    wave = np.arange(band.minwave() - 100.0, band.maxwave() + 101.0, 10.0)
    flam_unit = u.erg / u.s / u.cm**2 / u.AA
    rng = np.random.default_rng(4)
    for _ in range(4):
        state = src.sample_parameters(num_samples=1, rng_info=rng)
        phase = np.arange(src.minphase(state), src.maxphase(state), 0.25)
        flam = fnu_to_flam(src.evaluate_sed(60100.0 + phase, wave, state), wave, wave_unit=u.AA,
                           fnu_unit=u.nJy, flam_unit=flam_unit)
        peak = sncosmo.TimeSeriesSource(phase, wave, flam).peakmag("bessellr", "vega")
        template = cc.templates_for_class(sn_class)[int(state["source"]["template_index"])]
        expected = (cc.native_peak_mag(template) + calibration.offset + state["smear"]["smear_draw"]
                    + cc.R_EXTINCTION_COEFF * state["host_av"]["av"])
        assert peak - state["source"]["distmod"] == pytest.approx(expected, abs=0.03)


@functools.cache
def _bare_source(sn_class):
    """The class's source without host dust, emitting rest-frame light (so its magnitudes minus distmod
    are absolute)."""
    src = cc.build_cc_source(sn_class, redshift=0.1, t0=60100.0, ra=150.0, dec=20.0)
    src.rest_frame_effects.clear()
    src.set_apply_redshift(False)
    return src


def _with_template(src, k):
    """The source's state with template k and no smear, so its offset is the calibrated one."""
    given = {"template": {"template_index": k}, "smear": {"smear_draw": 0.0}}
    return src.sample_parameters(given_args=given, num_samples=1, rng_info=np.random.default_rng(0))


def test_a_template_keeps_its_negative_flux_densities():
    name, phase, wave = "v19-2008fq-corr", np.array([21.3]), np.array([6510.0])
    src = _bare_source("IIn")
    state = _with_template(src, cc.templates_for_class("IIn").index(name))
    p = state["source"]
    flam = sncosmo.get_source(name).flux(phase, wave) * 10.0 ** (-0.4 * (p["distmod"] + p["mag_shift"]))
    want = flam_to_fnu(flam, wave, wave_unit=u.AA, flam_unit=u.erg / u.s / u.cm**2 / u.AA, fnu_unit=u.nJy)
    got = src.evaluate_sed(60100.0 + phase, wave, state)
    assert want[0, 0] < 0.0 and got[0, 0] == pytest.approx(want[0, 0], rel=1e-9)


# Its R-band light curve rings by about 0.2 mag within a day around the peak (its phase grid has
# near-duplicate nodes at 12.54 and 12.55 days), so sncosmo's peakmag, which native_peak_mag uses and
# which samples at about one-day steps, lands 0.14 mag fainter than the emitted peak. Listed in the
# fix report for a ruling; the tolerance is not loosened for it.
_RINGING = pytest.mark.xfail(strict=True, reason="rings near its peak: native_peak_mag is 0.14 mag fainter")
_TEMPLATES = [
    pytest.param(sn_class, k, name, id=name, marks=_RINGING if name == "v19-2006aj-corr" else ())
    for sn_class in cc.CC_CLASSES
    for k, name in enumerate(cc.templates_for_class(sn_class))
]


@pytest.mark.parametrize("sn_class,k,name", _TEMPLATES)
def test_every_template_emits_its_calibrated_peak_absolute_magnitude(sn_class, k, name):
    """With no host dust and no smear, the peak rest-frame Bessell R (Vega) absolute magnitude of the
    light the source emits is the template's native_peak_mag plus the class offset."""
    src = _bare_source(sn_class)
    state = _with_template(src, k)
    band = sncosmo.get_bandpass("bessellr")
    wave = np.arange(band.minwave() - 100.0, band.maxwave() + 101.0, 10.0)
    phase = np.arange(src.minphase(state), src.maxphase(state), 0.25)
    flam = fnu_to_flam(src.evaluate_sed(60100.0 + phase, wave, state), wave, wave_unit=u.AA, fnu_unit=u.nJy,
                       flam_unit=u.erg / u.s / u.cm**2 / u.AA)
    peak = sncosmo.TimeSeriesSource(phase, wave, flam).peakmag("bessellr", "vega") - state["source"]["distmod"]
    assert peak == pytest.approx(cc.native_peak_mag(name) + cc.calibrate_class(sn_class).offset, abs=0.02)


def test_host_dust_dims_the_source():
    src = cc.build_cc_source("II", redshift=0.1, t0=60100.0, ra=150.0, dec=20.0)
    state = src.sample_parameters(num_samples=1, rng_info=np.random.default_rng(2))
    assert len(src.rest_frame_effects) == 1 and state["host_ebv"]["ebv"] == pytest.approx(state["host_av"]["av"] / 3.1)
    dusty = _bandflux(src, np.array([60110.0]), "g", state)[0]
    src.rest_frame_effects.clear()
    assert 0.0 < dusty <= _bandflux(src, np.array([60110.0]), "g", state)[0]


@pytest.mark.parametrize("sn_class", cc.CC_CLASSES)
def test_a_source_beyond_the_template_wavelength_range_stays_finite(sn_class):
    src = cc.build_cc_source(sn_class, redshift=2.0, t0=60100.0, ra=150.0, dec=20.0)
    state = src.sample_parameters(num_samples=1, rng_info=np.random.default_rng(3))
    times = 60100.0 + np.linspace(-200.0, 900.0, 25)
    for band in "gri":
        assert np.all(np.isfinite(_bandflux(src, times, band, state)))
    # The templates' own flux densities dip below zero in places and are kept; the lensed model
    # clips band fluxes at zero instead.
    assert np.all(np.isfinite(src.evaluate_sed(times, np.linspace(3300.0, 32900.0, 2961), state)))
