import numpy as np
import pytest

from lightcurvelynx.astro_utils.passbands import PassbandGroup
from lightcurvelynx.math_nodes.np_random import NumpyRandomFunc
from ztf_iv_forecasts.conditions import CC_CLASSES, FILTERS, LF_MODELS
from ztf_iv_forecasts.noise import flux_to_mag
from ztf_iv_forecasts.sources_cc import build_cc_source
from ztf_iv_forecasts.sources_ia import build_snia_source
from ztf_iv_forecasts.survey import REST_WINDOW, T0_MAX, T0_MIN
from ztf_iv_forecasts.unlensed_peak import UnlensedPeakMags

PASSBANDS = PassbandGroup.from_preset("ZTF")
CASES = [("Ia", "vincenzi21")] + [(sn_class, lf_model) for sn_class in CC_CLASSES for lf_model in LF_MODELS]


def _peaks_and_truth(sn_class, lf_model, n, seed):
    """The node's unlensed peaks for n draws of the class (redshift uniform on [0.01, 2]), and the true
    peaks: those of the source's own band fluxes, evaluated through lightcurvelynx every 0.05 observer-frame
    days over the class's simulated window."""
    redshift = NumpyRandomFunc("uniform", low=0.01, high=2.0, outputs=["redshift"], node_label="source_z")
    t0 = NumpyRandomFunc("uniform", low=T0_MIN, high=T0_MAX, outputs=["t0"], node_label="explosion")
    params = {"redshift": redshift.redshift, "t0": t0.t0, "ra": 150.0, "dec": 20.0}
    source = build_snia_source(**params) if sn_class == "Ia" else build_cc_source(sn_class, lf_model=lf_model, **params)
    node = UnlensedPeakMags(source, PASSBANDS, REST_WINDOW[sn_class], node_label="unlensed")
    state = node.sample_parameters(num_samples=n, rng_info=np.random.default_rng(seed))
    peaks = np.stack([state["unlensed"][f"peak_mag_{f}"] for f in FILTERS], axis=1)
    truth = np.empty_like(peaks)
    start, stop = REST_WINDOW[sn_class]
    for i, single in enumerate(state):
        z, epoch = single["source"]["redshift"], single["source"]["t0"]
        times = np.arange(epoch + (1 + z) * start, epoch + (1 + z) * stop, 0.05)
        flux = source.evaluate_bandfluxes(PASSBANDS, np.tile(times, 3), np.repeat(FILTERS, len(times)), single)
        truth[i] = flux_to_mag(flux.reshape(len(FILTERS), -1).max(axis=1))
    return peaks, truth


@pytest.mark.slow
@pytest.mark.parametrize("sn_class,lf_model", CASES)
def test_the_unlensed_peaks_agree_with_the_sources_own_band_fluxes(sn_class, lf_model):
    """Within 0.1 mag of the truth, and never fainter than it by more than 0.1 mag, over 30 random draws.
    Marked slow for the fine grid of the truth: about 90 seconds for the 13 cases."""
    peaks, truth = _peaks_and_truth(sn_class, lf_model, n=30, seed=[7, CASES.index((sn_class, lf_model))])
    assert np.all(np.isfinite(truth))
    difference = peaks - truth                       # positive where the node's peak is fainter
    assert np.all(np.abs(difference) <= 0.1)
    assert np.all(difference <= 0.1)
    # How close they are in fact: the node evaluates the same fluxes every 0.05 rest-frame days.
    assert np.all(np.abs(difference) <= 0.01)


def test_a_single_draw_gives_scalars_and_a_source_without_flux_gives_infinite_magnitudes():
    source = build_snia_source(redshift=0.3, t0=60300.0, ra=150.0, dec=20.0)
    node = UnlensedPeakMags(source, PASSBANDS, REST_WINDOW["Ia"], node_label="unlensed")
    state = node.sample_parameters(num_samples=1, rng_info=np.random.default_rng(1))
    assert all(np.ndim(state["unlensed"][f"peak_mag_{f}"]) == 0 for f in FILTERS)
    assert 18.0 < state["unlensed"]["peak_mag_r"] < 26.0
    dark = build_snia_source(redshift=0.3, t0=60300.0, ra=150.0, dec=20.0)
    dark.set_parameter("x0", 0.0)                    # an amplitude of zero: no flux at all
    node = UnlensedPeakMags(dark, PASSBANDS, REST_WINDOW["Ia"], node_label="unlensed")
    state = node.sample_parameters(num_samples=2, rng_info=np.random.default_rng(1))
    assert all(np.all(np.isposinf(state["unlensed"][f"peak_mag_{f}"])) for f in FILTERS)
