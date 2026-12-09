import numpy as np
import pandas as pd
import pytest

from ztf_iv_forecasts.cosmology import distmod
from ztf_iv_forecasts.noise import mag_to_flux
from ztf_iv_forecasts.rates import ReducedSample, evaluate_strategy, weighted_quantile, weighted_quantile_se
from ztf_iv_forecasts.strategies import Strategy

SR = 0.3046174
NIGHTLY = Strategy((1, 1, 1), (1, 1, 1), False)


def _row(weight, mag, n_nights, *, kept=True, t_peak_offset=10.0, sn_class="Ia"):
    flux = [] if not kept else [float(mag_to_flux(mag))] * n_nights
    return {"sn_class": sn_class, "kept": kept, "weight": weight, "night0": 60300 if kept else -1,
            "flux_g": flux, "flux_r": flux, "flux_i": flux, "t_peak": 60300.0 + t_peak_offset, "z_lens": 0.3}


def _sample(*rows):
    return ReducedSample.from_frame(pd.DataFrame(list(rows)))


def test_from_frame_counts_every_row_and_pads_light_curves():
    s = _sample(_row(2.0, 15.0, 30), _row(3.0, 15.0, 12), _row(5.0, 15.0, 0, kept=False))
    assert s.n_total == 3 and s.flux.shape == (2, 30, 3) and s.flux.dtype == np.float32
    assert np.isnan(s.flux[1, 12:]).all() and np.isfinite(s.flux[1, :12]).all()
    assert s.weight.tolist() == [2.0, 3.0] and s.distmod_lens == pytest.approx(float(distmod(0.3)))
    with pytest.raises(ValueError):
        _sample(_row(1.0, 15.0, 5), _row(1.0, 15.0, 5, sn_class="IIn"))
    assert _sample(_row(5.0, 15.0, 0, kept=False)).flux.shape[0] == 0


def test_weighted_quantile():
    assert weighted_quantile(np.array([1.0, 2.0, 3.0]), np.array([1.0, 1.0, 2.0]), 0.5) == pytest.approx(2.5, abs=0.5)
    assert weighted_quantile(np.array([4.0]), np.array([2.0]), 0.16) == 4.0
    assert np.isnan(weighted_quantile(np.array([]), np.array([]), 0.5))
    assert np.isnan(weighted_quantile(np.array([1.0]), np.array([0.0]), 0.5))
    rng = np.random.default_rng(0)
    assert weighted_quantile_se(np.full(50, 3.0), np.ones(50), 0.5, rng) == 0.0
    assert np.isnan(weighted_quantile_se(np.array([]), np.array([]), 0.5, rng))
    spread = weighted_quantile_se(rng.normal(0.0, 1.0, 400), np.ones(400), 0.5, rng)
    assert 0.03 < spread < 0.12                  # about 1.25 / sqrt(400) for a median


def test_the_quantile_error_with_groups_resamples_whole_groups():
    rng = np.random.default_rng(5)
    values, weights = rng.normal(0.0, 1.0, 400), rng.exponential(1.0, 400)
    # Each value repeated 9 times, labelled by an arbitrary integer per original value, in shuffled order.
    shuffle = rng.permutation(3600)
    repeated, repeated_weights = np.repeat(values, 9)[shuffle], np.repeat(weights, 9)[shuffle]
    labels = np.repeat(1000 + 7 * np.arange(400), 9)[shuffle]
    for q in (0.16, 0.5, 0.84):
        alone = weighted_quantile_se(values, weights, q, rng, n_boot=1000)
        by_group = weighted_quantile_se(repeated, repeated_weights, q, rng, n_boot=1000, groups=labels)
        by_entry = weighted_quantile_se(repeated, repeated_weights, q, rng, n_boot=1000)
        assert by_group == pytest.approx(alone, rel=0.15)
        assert by_group > 1.5 * by_entry             # about sqrt(9) times larger


def test_the_lead_times_are_labelled_with_their_system():
    # Kept systems 0, 2 and 3 are identified in every realisation, 1 is too faint and the row not kept is no system.
    s = _sample(_row(1.0, 15.0, 30, t_peak_offset=8.0), _row(1.0, 27.0, 30), _row(1.0, 15.0, 30, t_peak_offset=12.0),
                _row(1.0, 15.0, 0, kept=False), _row(1.0, 15.0, 30, t_peak_offset=15.0))
    r = evaluate_strategy(s, NIGHTLY, np.random.default_rng(6), n_realisations=3, chunk_size=2)
    assert len(r.dt_groups) == len(r.dt_values) == 9 and np.issubdtype(r.dt_groups.dtype, np.integer)
    assert ((r.dt_groups >= 0) & (r.dt_groups < s.flux.shape[0])).all()
    for label, dt in ((0, 2.70), (2, 6.70), (3, 9.70)):     # identified on night 5.30 every time
        assert r.dt_values[r.dt_groups == label] == pytest.approx([dt] * 3, abs=1e-6)
    empty = evaluate_strategy(_sample(_row(5.0, 15.0, 0, kept=False)), NIGHTLY, np.random.default_rng(6))
    assert len(empty.dt_groups) == 0 and np.issubdtype(empty.dt_groups.dtype, np.integer)


def test_a_bright_system_is_identified_on_night_five():
    # one bright system, one too faint to detect, one without a light curve
    s = _sample(_row(2.0, 15.0, 30), _row(3.0, 27.0, 30), _row(5.0, 15.0, 0, kept=False))
    r = evaluate_strategy(s, NIGHTLY, np.random.default_rng(0), n_realisations=3)
    assert r.n_total == 3 and r.area_deg2 == 5000.0 and r.budget_used == pytest.approx(1.0) and r.uses_budget is True
    assert r.rate == pytest.approx(SR * 2.0 / 3.0, rel=1e-6)
    assert r.rate_se == pytest.approx(SR * 2.0 / 3.0, rel=1e-6)       # x = [2, 0, 0]
    assert r.ess == pytest.approx(1.0)
    assert r.rate_spec == pytest.approx(r.rate, rel=1e-6)             # m_peak = 15, far brighter than m_0
    assert r.rate_before_peak == pytest.approx(r.rate)
    assert r.yield_per_year == pytest.approx(r.rate * 5.0)
    assert (r.dt_q16, r.dt_q50, r.dt_q84) == pytest.approx((4.70, 4.70, 4.70), abs=1e-6)
    assert (r.dt_q16_se, r.dt_q50_se, r.dt_q84_se) == (0.0, 0.0, 0.0)
    assert len(r.dt_values) == 3 and r.dt_weights.sum() == pytest.approx(2.0 / 3.0)
    assert r.label == "g1x/1 r1x/1 i1x/1 shared" and r.sn_class == "Ia"


def test_identification_exactly_at_peak_is_not_before_peak():
    s = _sample(_row(2.0, 15.0, 30, t_peak_offset=5.30))
    r = evaluate_strategy(s, NIGHTLY, np.random.default_rng(0), n_realisations=2)
    assert r.rate > 0.0 and r.rate_before_peak == 0.0 and r.dt_q50 == pytest.approx(0.0, abs=1e-6)


def test_a_sparse_strategy_and_a_light_curve_too_short_to_identify():
    sparse = Strategy((7, 7, 7), (2, 2, 2), False)
    long = evaluate_strategy(_sample(_row(2.0, 15.0, 30)), sparse, np.random.default_rng(1), n_realisations=8)
    assert long.rate == pytest.approx(SR * 2.0) and long.area_deg2 == 17400.0
    assert -3.4 < long.dt_q50 < 2.7             # identified at the second visit, 7.32 to 13.32 nights in; peak at 10
    assert 0.0 <= long.rate_before_peak <= long.rate
    short = evaluate_strategy(_sample(_row(2.0, 15.0, 1)), sparse, np.random.default_rng(1), n_realisations=8)
    assert (short.rate, short.rate_se, short.ess, short.rate_spec) == (0.0, 0.0, 0.0, 0.0)
    assert np.isnan(short.dt_q50) and len(short.dt_values) == 0


def test_no_kept_system_and_a_brightness_shift():
    empty = evaluate_strategy(_sample(_row(5.0, 15.0, 0, kept=False)), NIGHTLY, np.random.default_rng(2))
    assert empty.rate == 0.0 and empty.rate_se == 0.0 and np.isnan(empty.dt_q16)
    s = _sample(_row(2.0, 15.0, 30))
    assert evaluate_strategy(s, NIGHTLY, np.random.default_rng(2), mag_shift=30.0).rate == 0.0
    assert evaluate_strategy(s, NIGHTLY, np.random.default_rng(2), mag_shift=0.5).rate > 0.0


def test_a_strategy_that_leaves_budget_unused_has_a_rate_but_no_yield():
    s = _sample(_row(2.0, 15.0, 40))
    sparse = evaluate_strategy(s, Strategy((4, 4, 4), (1, 1, 1), False), np.random.default_rng(4))
    assert sparse.rate == pytest.approx(SR * 2.0) and sparse.uses_budget is False
    assert sparse.budget_used == pytest.approx(0.87) and sparse.area_deg2 == 17400.0
    assert all(np.isnan(v) for v in (sparse.yield_per_year, sparse.yield_spec_per_year,
                                     sparse.yield_before_peak_per_year))
    n = 4 * 15000.0 / (3 * 17400.0)              # the exposure factor that fills the budget
    filled = evaluate_strategy(s, Strategy((4, 4, 4), (n, n, n), False), np.random.default_rng(4))
    assert filled.uses_budget is True and filled.area_deg2 == pytest.approx(17400.0)
    assert filled.yield_per_year == pytest.approx(filled.rate * 17.4)


def test_chunking_does_not_change_the_answer_for_a_bright_sample():
    s = _sample(*[_row(1.0 + i, 15.0, 20) for i in range(7)])
    a = evaluate_strategy(s, NIGHTLY, np.random.default_rng(3), chunk_size=2)
    b = evaluate_strategy(s, NIGHTLY, np.random.default_rng(3), chunk_size=100)
    assert a.rate == pytest.approx(b.rate) and a.dt_q50 == pytest.approx(b.dt_q50)
