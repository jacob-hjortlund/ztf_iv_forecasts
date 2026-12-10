import numpy as np
import pandas as pd
import pytest

from ztf_iv_forecasts.cosmology import distmod
from ztf_iv_forecasts.noise import mag_to_flux
from ztf_iv_forecasts.rates import (
    ReducedSample,
    evaluate_strategy,
    paired_ratio,
    weighted_quantile,
    weighted_quantile_errors,
    weighted_quantile_se,
)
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


def test_a_quantile_error_needs_two_groups_with_positive_weight():
    rng = np.random.default_rng(1)
    values = np.array([1.0, 2.0, 3.0, 4.0])
    assert np.isnan(weighted_quantile_se(values[:1], np.ones(1), 0.5, rng))
    assert np.isnan(weighted_quantile_se(values, np.array([0.0, 2.0, 0.0, 0.0]), 0.5, rng))
    assert weighted_quantile_se(values[1:3], np.array([2.0, 1.0]), 0.5, rng) > 0.0
    one_group, two_groups = np.array([7, 7, 7, 7]), np.array([7, 7, 7, 8])
    assert np.isnan(weighted_quantile_se(values, np.ones(4), 0.5, rng, groups=one_group))
    assert np.isnan(weighted_quantile_se(values, np.array([1.0, 1.0, 1.0, 0.0]), 0.5, rng, groups=two_groups))
    assert weighted_quantile_se(values, np.ones(4), 0.5, rng, groups=two_groups) > 0.0
    assert weighted_quantile_errors(values, np.ones(4), (0.16, 0.84), rng, groups=one_group) == pytest.approx(
        [np.nan, np.nan], nan_ok=True)


def test_the_errors_of_several_quantiles_come_from_one_set_of_resamplings():
    rng = np.random.default_rng(2)
    values, weights, groups = rng.normal(0.0, 1.0, 300), rng.exponential(1.0, 300), rng.integers(0, 60, 300)
    errors = weighted_quantile_errors(values, weights, (0.16, 0.5, 0.5, 0.84), np.random.default_rng(9), groups=groups)
    assert len(errors) == 4 and errors[1] == errors[2] > 0.0       # the same resamplings for every quantile
    for q, error in zip((0.16, 0.5, 0.84), (errors[0], errors[1], errors[3])):
        assert error == weighted_quantile_se(values, weights, q, np.random.default_rng(9), groups=groups)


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


def _padded(x, n):
    return np.concatenate([x, np.zeros(n - len(x))])


def test_the_paired_ratio_is_the_delta_method_over_all_systems_of_every_class():
    rng = np.random.default_rng(4)
    n_totals, rows, references = [40, 25, 9], [], []
    for n in n_totals:                            # half of each class's systems kept, some contributing nothing
        y = rng.exponential(1.0, n // 2) * (rng.uniform(size=n // 2) < 0.7)
        x = y * rng.uniform(0.5, 1.5, n // 2) + 0.3 * (rng.uniform(size=n // 2) < 0.2)
        rows.append(x / n)
        references.append(y / n)
    ratio, se = paired_ratio(rows, references, n_totals)
    # The textbook form: per class, the mean and the variance (ddof=1) of x - R y over all its systems.
    xs = [_padded(r * n, n) for r, n in zip(rows, n_totals)]
    ys = [_padded(r * n, n) for r, n in zip(references, n_totals)]
    b = sum(y.mean() for y in ys)
    expected = sum(x.mean() for x in xs) / b
    variance = sum(np.var(x - expected * y, ddof=1) / len(x) for x, y in zip(xs, ys))
    assert (ratio, se) == pytest.approx((expected, np.sqrt(variance) / b), rel=1e-12)
    one, zero = paired_ratio(rows[:1], references[:1], n_totals[:1]), paired_ratio(references, references, n_totals)
    assert one == pytest.approx((xs[0].mean() / ys[0].mean(), np.std(xs[0] - one[0] * ys[0], ddof=1) / np.sqrt(40)
                                 / ys[0].mean()), rel=1e-12)
    assert zero == (1.0, 0.0)
    assert np.isnan(paired_ratio(rows, [np.zeros_like(r) for r in references], n_totals)).all()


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
    # One identified system: its lead-time quantiles have no error that the sample can estimate.
    assert np.isnan([r.dt_q16_se, r.dt_q50_se, r.dt_q84_se]).all()
    assert len(r.dt_values) == 3 and r.dt_weights.sum() == pytest.approx(2.0 / 3.0)
    assert r.label == "g1x/1 r1x/1 i1x/1 shared" and r.sn_class == "Ia"
    assert (r.ess_spec, r.ess_before_peak, r.n_identified, r.top_share) == pytest.approx((1.0, 1.0, 1, 1.0))
    assert r.yield_per_year_se == pytest.approx(r.rate_se * 5.0)
    assert r.yield_before_peak_per_year_se == pytest.approx(r.rate_before_peak_se * 5.0)


def test_every_rate_comes_with_its_effective_sample_size_and_the_share_of_its_largest_system():
    # Two bright systems, the heavier one identified after its peak, one too faint, one not kept.
    s = _sample(_row(2.0, 15.0, 30), _row(6.0, 15.0, 30, t_peak_offset=3.0), _row(3.0, 27.0, 30),
                _row(5.0, 15.0, 0, kept=False))
    r = evaluate_strategy(s, NIGHTLY, np.random.default_rng(0), n_realisations=2)
    assert r.rate == pytest.approx(SR * 8.0 / 4.0, rel=1e-6)
    assert r.ess == pytest.approx(64.0 / 40.0) and r.ess_spec == pytest.approx(64.0 / 40.0, rel=1e-6)
    assert r.ess_before_peak == pytest.approx(1.0) and r.rate_before_peak == pytest.approx(SR * 2.0 / 4.0)
    assert r.n_identified == 2 and r.top_share == pytest.approx(0.75)
    for name in ("yield_per_year", "yield_spec_per_year", "yield_before_peak_per_year"):
        rate = name.replace("yield", "rate").replace("_per_year", "")
        assert getattr(r, f"{name}_se") == pytest.approx(getattr(r, f"{rate}_se") * 5.0)
    sparse = evaluate_strategy(s, Strategy((4, 4, 4), (1, 1, 1), False), np.random.default_rng(0))
    assert not sparse.uses_budget and sparse.rate_se > 0.0
    assert np.isnan([sparse.yield_per_year_se, sparse.yield_spec_per_year_se, sparse.yield_before_peak_per_year_se]).all()
    none = evaluate_strategy(s, NIGHTLY, np.random.default_rng(0), mag_shift=30.0)
    assert none.rate == 0.0 and none.n_identified == 0 and np.isnan(none.top_share)
    assert (none.ess, none.ess_spec, none.ess_before_peak) == (0.0, 0.0, 0.0)


def test_the_lead_time_errors_bootstrap_over_systems_not_realisations():
    # Every seventh night: one system's lead time depends on its phase, which each realisation draws anew.
    weekly = Strategy((7, 7, 7), (1, 1, 1), False)
    one = evaluate_strategy(_sample(_row(1.0, 15.0, 40)), weekly, np.random.default_rng(3), n_realisations=12)
    assert one.dt_q16 < one.dt_q84 and np.isnan([one.dt_q16_se, one.dt_q50_se, one.dt_q84_se]).all()
    # Resampled as twelve independent entries, the same lead times would have a positive error.
    assert weighted_quantile_se(one.dt_values, one.dt_weights, 0.5, np.random.default_rng(3)) > 0.0
    two = evaluate_strategy(_sample(_row(1.0, 15.0, 40), _row(1.0, 15.0, 40, t_peak_offset=20.0)), weekly,
                            np.random.default_rng(3), n_realisations=12)
    assert np.isfinite([two.dt_q16_se, two.dt_q50_se, two.dt_q84_se]).all() and two.dt_q50_se > 0.0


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


def test_arguments_that_cannot_give_an_answer_are_refused():
    s = _sample(_row(2.0, 15.0, 30))
    for bad in ({"n_realisations": 0}, {"n_realisations": -2}, {"chunk_size": 0}):
        with pytest.raises(ValueError, match=next(iter(bad))):
            evaluate_strategy(s, NIGHTLY, np.random.default_rng(0), **bad)
    rng = np.random.default_rng(0)
    with pytest.raises(ValueError, match="shape"):
        weighted_quantile(np.ones(3), np.ones(4), 0.5)
    with pytest.raises(ValueError, match="shape"):
        weighted_quantile_se(np.ones(3), np.ones(4), 0.5, rng)
    with pytest.raises(ValueError, match="shape"):
        weighted_quantile_errors(np.ones(3), np.ones(3), (0.5,), rng, groups=np.zeros(2))


def test_systems_are_evaluated_five_hundred_at_a_time_by_default():
    s = _sample(*[_row(1.0 + i, 20.3, 20) for i in range(600)])
    rate_spec = [evaluate_strategy(s, NIGHTLY, np.random.default_rng(1), n_realisations=1, **size).rate_spec
                 for size in ({}, {"chunk_size": 500}, {"chunk_size": 5000})]
    assert rate_spec[0] == rate_spec[1] != rate_spec[2]          # the chunks fix the order of the draws
