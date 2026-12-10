import numpy as np
import pytest

from ztf_iv_forecasts.identify import Cuts, eps_spec, identify_batch, identify_one
from ztf_iv_forecasts.noise import mag_to_flux

FRACTION = np.array([0.30, 0.32, 0.34])
MU = 40.0                                  # lens distance modulus
BRIGHT, DIM = mag_to_flux(19.0), mag_to_flux(19.8)     # M = -21.0 and -20.2


def _lc(n_nights, per_filter):
    """Times and fluxes for n_nights; per_filter gives each filter's flux (or None for unobserved)."""
    times = np.arange(n_nights)[:, None] + FRACTION[None, :]
    flux = np.full((n_nights, 3), np.nan)
    for k, value in enumerate(per_filter):
        if value is not None:
            flux[:, k] = value
    return times, flux, np.where(np.isfinite(flux), 100.0, np.nan)


def test_all_four_conditions_must_hold_and_the_span_is_the_last_to_be_met():
    times, flux, sigma = _lc(10, (BRIGHT, BRIGHT, None))
    t_id, m_peak = identify_one(times, flux, sigma, MU)
    assert t_id == pytest.approx(5.30)          # fifth detection is on night 2, but the span reaches 5 d on night 5
    assert m_peak == pytest.approx(19.0)


def test_one_filter_is_never_enough():
    times, flux, sigma = _lc(30, (BRIGHT, None, None))
    assert np.isnan(identify_one(times, flux, sigma, MU)[0])


def test_the_magnitude_cut_needs_one_bright_detection_so_far():
    times, flux, sigma = _lc(10, (DIM, DIM, None))
    assert np.isnan(identify_one(times, flux, sigma, MU)[0])
    flux[1, 1] = BRIGHT                          # one bright epoch on night 1
    assert identify_one(times, flux, sigma, MU)[0] == pytest.approx(5.30)
    flux[1, 1], flux[8, 0] = DIM, BRIGHT         # the bright epoch comes late
    assert identify_one(times, flux, sigma, MU)[0] == pytest.approx(8.30)


def test_what_does_not_count_as_a_detection():
    times, flux, sigma = _lc(10, (BRIGHT, BRIGHT, None))
    sigma[:] = flux / 4.99                       # SNR just under 5 is not a detection
    assert identify_one(times, flux, sigma, MU) == pytest.approx((np.nan, np.inf), nan_ok=True)
    times, flux, sigma = _lc(10, (BRIGHT, BRIGHT, -BRIGHT))
    flux[0:3, 0] = 0.0                           # zero and negative fluxes are ignored
    t_id, m_peak = identify_one(times, flux, sigma, MU)
    assert t_id == pytest.approx(5.32) and m_peak == pytest.approx(19.0)


def test_no_observed_epoch_at_all():
    times, flux, sigma = _lc(10, (None, None, None))
    assert identify_one(times, flux, sigma, MU) == pytest.approx((np.nan, np.inf), nan_ok=True)
    t_id, m_peak = identify_batch(times, flux[None], sigma[None], np.array([MU]))
    assert np.isnan(t_id[0]) and np.isinf(m_peak[0])


def test_the_observed_peak_is_the_brightest_detection_even_after_identification():
    times, flux, sigma = _lc(12, (BRIGHT, BRIGHT, None))
    flux[10, 1] = mag_to_flux(18.2)
    t_id, m_peak = identify_one(times, flux, sigma, MU)
    assert t_id == pytest.approx(5.30) and m_peak == pytest.approx(18.2)


def test_the_batch_version_matches_the_reference():
    rng = np.random.default_rng(0)
    n_sys, n_nights = 300, 40
    times = 60000.0 + np.arange(n_nights)[:, None] + FRACTION[None, :]
    flux = mag_to_flux(rng.uniform(18.0, 22.5, (n_sys, n_nights, 3))) * rng.normal(1.0, 0.3, (n_sys, n_nights, 3))
    flux[rng.uniform(size=flux.shape) < rng.uniform(0.0, 1.0, (n_sys, 1, 1))] = np.nan
    sigma = np.where(np.isfinite(flux), 4000.0, np.nan)
    mu = rng.uniform(38.0, 42.0, n_sys)
    t_b, m_b = identify_batch(times, flux, sigma, mu)
    ref = np.array([identify_one(times, flux[i], sigma[i], mu[i]) for i in range(n_sys)])
    np.testing.assert_allclose(t_b, ref[:, 0], equal_nan=True)
    np.testing.assert_allclose(m_b, ref[:, 1])
    assert 20 < np.isfinite(t_b).sum() < 280     # the case mixes identified and unidentified systems


def test_the_batch_version_matches_the_reference_with_per_system_times():
    rng = np.random.default_rng(1)
    n_sys, n_nights = 300, 40
    night0 = rng.integers(59000, 61000, n_sys)   # each system has its own first night
    times = night0[:, None, None] + np.arange(n_nights)[None, :, None] + FRACTION[None, None, :]
    flux = mag_to_flux(rng.uniform(18.0, 22.5, (n_sys, n_nights, 3))) * rng.normal(1.0, 0.3, (n_sys, n_nights, 3))
    flux[rng.uniform(size=flux.shape) < rng.uniform(0.0, 1.0, (n_sys, 1, 1))] = np.nan
    sigma = np.where(np.isfinite(flux), 4000.0, np.nan)
    mu = rng.uniform(38.0, 42.0, n_sys)
    t_b, m_b = identify_batch(times, flux, sigma, mu)
    ref = np.array([identify_one(times[i], flux[i], sigma[i], mu[i]) for i in range(n_sys)])
    np.testing.assert_array_equal(t_b, ref[:, 0])   # exact agreement; NaNs compare equal
    np.testing.assert_array_equal(m_b, ref[:, 1])
    assert 20 < np.isfinite(t_b).sum() < 280     # the case mixes identified and unidentified systems


def test_empty_inputs_give_empty_or_unidentified_results():
    for n_nights in (0, 40):                     # no systems, with and without nights, for both shapes of times
        for times in (np.zeros((n_nights, 3)), np.zeros((0, n_nights, 3))):
            t_id, m_peak = identify_batch(times, np.zeros((0, n_nights, 3)), np.zeros((0, n_nights, 3)), np.zeros(0))
            assert t_id.shape == m_peak.shape == (0,)
    times, flux, sigma = _lc(0, (BRIGHT, BRIGHT, BRIGHT))     # no nights
    assert identify_one(times, flux, sigma, MU) == pytest.approx((np.nan, np.inf), nan_ok=True)
    for batch_times in (times, np.zeros((4, 0, 3))):
        t_id, m_peak = identify_batch(batch_times, np.zeros((4, 0, 3)), np.zeros((4, 0, 3)), np.full(4, MU))
        assert t_id.shape == m_peak.shape == (4,)
        assert np.isnan(t_id).all() and np.isposinf(m_peak).all()


def test_spectroscopic_selection():
    assert eps_spec(np.array([19.5, 18.5, np.inf])) == pytest.approx([0.5, 0.98901, 0.0], abs=1e-5)
    assert Cuts() == Cuts(5.0, 5, 2, 5.0, -20.5, 4.5, 19.5)


@pytest.mark.parametrize("span, identified", [(5 - 5e-7, True), (5 - 2e-6, False)])
def test_the_span_is_compared_with_a_tolerance_of_a_microday(span, identified):
    # g and r on nights 0 to 3, then g alone at `span` days after the first detection: the last epoch is
    # the only one that can meet the span.
    times = np.array([[n + 0.0, n + 0.02, n + 0.04] for n in range(4)] + [[span, span + 0.02, span + 0.04]])
    flux = np.full((5, 3), np.nan)
    flux[:4, :2] = BRIGHT
    flux[4, 0] = BRIGHT
    sigma = np.where(np.isfinite(flux), 100.0, np.nan)
    t_id = identify_one(times, flux, sigma, MU)[0]
    batch = identify_batch(times, flux[None], sigma[None], np.array([MU]))[0][0]
    if identified:
        assert t_id == batch == span
    else:
        assert np.isnan(t_id) and np.isnan(batch)
