import numpy as np
import pandas as pd
import pytest

from ztf_iv_forecasts.conditions import (
    AB_ZP_NJY,
    DEPTH_5SIGMA,
    FILTERS,
    GAIN,
    NIGHT_FRACTION,
    SR_PER_1000_DEG2,
    ZERO_POINT,
)
from ztf_iv_forecasts.cosmology import distmod
from ztf_iv_forecasts.identify import Cuts, identify_one
from ztf_iv_forecasts.noise import mag_to_flux
from ztf_iv_forecasts.rates import (
    ReducedSample,
    evaluate_strategy,
    paired_ratio,
    weighted_quantile,
    weighted_quantile_errors,
    weighted_quantile_se,
)
from ztf_iv_forecasts.strategies import PHASE_PERIOD, Strategy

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
    assert np.isnan([sparse.yield_per_year_se, sparse.yield_spec_per_year_se,
                     sparse.yield_before_peak_per_year_se]).all()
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


def _replay(sample, strategy, rng, n_realisations, mag_shift, chunk_size, cuts):
    """evaluate_strategy written out again: the same draws, the plain reference identify_one per system and
    realisation with `cuts`, the noise and the observing rule from their definitions, and textbook estimators."""
    depth = np.array([DEPTH_5SIGMA[f] for f in FILTERS])
    zero_point = np.array([ZERO_POINT[f] for f in FILTERS])
    sky, per_electron = 10 ** (-0.4 * (depth - AB_ZP_NJY)) / 5.0, 10 ** (-0.4 * (zero_point - AB_ZP_NJY)) / GAIN
    fraction = np.array([NIGHT_FRACTION[f] for f in FILTERS])
    offsets = (0, 1, 2) if strategy.staggered else (0, 0, 0)
    n_kept, n_nights = sample.flux.shape[:2]
    identified, spectroscopic, before_peak = np.zeros(n_kept), np.zeros(n_kept), np.zeros(n_kept)
    spec_before_peak = np.zeros(n_kept)
    dt, dt_weight, dt_eps = [], [], []
    for start in range(0, n_kept, chunk_size):
        systems = range(start, min(start + chunk_size, n_kept))
        for _ in range(n_realisations):
            phase = rng.integers(0, PHASE_PERIOD, size=len(systems))
            noise = rng.standard_normal((len(systems), n_nights, 3))
            for j, i in enumerate(systems):
                true = sample.flux[i].astype(float) * 10 ** (-0.4 * mag_shift)
                sigma = np.sqrt((sky**2 + np.clip(true, 0, None) * per_electron) / np.asarray(strategy.exposures))
                flux = true + sigma * noise[j]
                nights = sample.night0[i] + np.arange(n_nights)
                for k in range(3):
                    unseen = (nights - phase[j] - offsets[k]) % strategy.cadence[k] != 0
                    flux[unseen, k] = sigma[unseen, k] = np.nan
                t_identify, m_peak = identify_one(nights[:, None] + fraction, flux, sigma, sample.distmod_lens[i], cuts)
                if np.isfinite(t_identify):
                    eps = 1.0 / (1.0 + np.exp(4.5 * (m_peak - 19.5)))
                    identified[i] += 1
                    spectroscopic[i] += eps
                    before_peak[i] += sample.t_peak[i] - t_identify > 0
                    spec_before_peak[i] += eps if sample.t_peak[i] - t_identify > 0 else 0.0
                    dt.append(sample.t_peak[i] - t_identify)
                    dt_weight.append(sample.weight[i])
                    dt_eps.append(eps)
    out, n = {}, sample.n_total
    for name, count in (("rate", identified), ("rate_spec", spectroscopic), ("rate_before_peak", before_peak),
                        ("rate_spec_before_peak", spec_before_peak)):
        x = _padded(sample.weight * count / n_realisations, n)
        out[name], out[f"{name}_se"] = SR_PER_1000_DEG2 * x.mean(), SR_PER_1000_DEG2 * x.std(ddof=1) / np.sqrt(n)
        out[name.replace("rate", "ess")] = x.sum() ** 2 / (x**2).sum()
        area = strategy.area() / 1000 if strategy.is_kept() else np.nan
        yield_name = name.replace("rate", "yield") + "_per_year"
        out[yield_name], out[f"{yield_name}_se"] = out[name] * area, out[f"{name}_se"] * area
    x = sample.weight * identified
    out["n_identified"], out["top_share"] = int((identified > 0).sum()), x.max() / x.sum()
    for q in (16, 50, 84):
        out[f"dt_q{q}"] = np.quantile(dt, q / 100, weights=dt_weight, method="inverted_cdf")
        out[f"dt_spec_q{q}"] = np.quantile(dt, q / 100, weights=np.multiply(dt_weight, dt_eps), method="inverted_cdf")
    out["dt_eps"] = np.array(dt_eps)
    out["partly"] = int(((identified > 0) & (identified < n_realisations)).sum())
    return out


def test_evaluate_strategy_agrees_with_a_brute_force_replay_on_the_reference_identification():
    rng = np.random.default_rng(11)
    rows = []
    for i in range(40):                          # systems near the threshold, of every length, with gaps
        n_nights, peak, peak_mag = int(rng.integers(8, 70)), rng.uniform(0.0, 40.0), rng.uniform(19.3, 21.0)
        curves = {}
        for f in FILTERS:
            mags = peak_mag + rng.uniform(-0.2, 0.2) + 0.006 * (np.arange(n_nights) - peak) ** 2
            flux = mag_to_flux(mags)
            flux[rng.uniform(size=n_nights) < 0.15] = np.nan
            curves[f"flux_{f}"] = flux.tolist()
        rows.append({"sn_class": "Ia", "kept": True, "weight": rng.exponential(1.0),
                     "night0": 60300 + int(rng.integers(0, 30)), **curves, "t_peak": 60300.0 + rng.uniform(5, 60),
                     "z_lens": rng.uniform(0.2, 0.6)})
    rows += [{"sn_class": "Ia", "kept": False, "weight": 1.0, "night0": -1, "flux_g": [], "flux_r": [], "flux_i": [],
              "t_peak": 60310.0, "z_lens": 0.3}] * 25
    sample = ReducedSample.from_frame(pd.DataFrame(rows))
    # One detection brighter than the cut (the rule before min_brighter_than_cut existed): the case was built for
    # it, and with it identification is neither rare nor certain, which the checks below need; the test is about
    # the agreement of the two implementations, which every value of the field must give.
    cuts = Cuts(min_brighter_than_cut=1)
    for strategy, seed, n_realisations, shift, chunk in ((Strategy((3, 3, 3), (1, 1, 1), False), 1, 3, 0.0, 500),
                                                         (Strategy((2, 3, 1), (1.5, 1, 2), True), 2, 2, 0.3, 16)):
        got = evaluate_strategy(sample, strategy, np.random.default_rng(seed), n_realisations=n_realisations,
                                mag_shift=shift, chunk_size=chunk, cuts=cuts)
        want = _replay(sample, strategy, np.random.default_rng(seed), n_realisations, shift, chunk, cuts)
        assert want["n_identified"] >= 10 and want["partly"] >= 2      # the case is not trivial
        assert 0.05 < want["rate_spec"] / want["rate"] < 0.95
        assert 0.0 < want["rate_spec_before_peak"] < min(want["rate_spec"], want["rate_before_peak"])
        assert want["dt_spec_q50"] != want["dt_q50"] or want["dt_spec_q84"] != want["dt_q84"]
        for name, value in want.items():
            if name != "partly":
                assert getattr(got, name) == pytest.approx(value, rel=1e-9, abs=1e-12), name


# The spectroscopic before-peak rate and the lead times of the spectroscopic sample.


def test_the_spectroscopic_before_peak_rate_weights_each_entry_identified_before_peak_by_its_efficiency(monkeypatch):
    # Identified on night 5.30: a bright system after its peak, a faint and heavy one 9.7 days before it (its small
    # efficiency moves the spectroscopic sample's median to the next), one 4.7 days before, one too faint, one not kept.
    s = _sample(_row(1.0, 19.0, 30, t_peak_offset=3.0), _row(3.0, 20.2, 30, t_peak_offset=15.0),
                _row(1.0, 19.4, 30, t_peak_offset=10.0), _row(3.0, 27.0, 30), _row(5.0, 15.0, 0, kept=False))
    calls = []

    def spy(values, weights, qs, rng, n_boot=100, groups=None):
        before = rng.bit_generator.state
        errors = weighted_quantile_errors(values, weights, qs, rng, n_boot, groups)
        calls.append({"weights": weights, "groups": groups, "before": before, "after": rng.bit_generator.state})
        return errors

    monkeypatch.setattr("ztf_iv_forecasts.rates.weighted_quantile_errors", spy)
    r = evaluate_strategy(s, NIGHTLY, np.random.default_rng(7), n_realisations=4)
    n_kept, n_total = s.flux.shape[0], s.n_total
    assert len(r.dt_eps) == len(r.dt_values) == 12 and r.dt_eps.dtype == float
    assert ((r.dt_eps > 0.0) & (r.dt_eps <= 1.0)).all() and np.ptp(r.dt_eps) > 0.5
    before_peak = r.dt_values > 0
    assert 0.0 < before_peak.mean() < 1.0
    # The rate, its error and its effective sample size from each system's x = weight * (sum of eps before peak) / R.
    x = np.bincount(r.dt_groups[before_peak], weights=(r.dt_weights * r.dt_eps)[before_peak] * n_total,
                    minlength=n_kept)
    x = _padded(x, n_total)
    assert r.rate_spec_before_peak == pytest.approx(SR_PER_1000_DEG2 * x.mean(), rel=1e-12)
    assert r.rate_spec_before_peak_se == pytest.approx(SR_PER_1000_DEG2 * x.std(ddof=1) / np.sqrt(n_total), rel=1e-12)
    assert r.ess_spec_before_peak == pytest.approx(x.sum() ** 2 / (x**2).sum(), rel=1e-12)
    assert SR_PER_1000_DEG2 * (r.dt_weights * r.dt_eps).sum() == pytest.approx(r.rate_spec, rel=1e-12)
    assert 0.0 < r.rate_spec_before_peak < min(r.rate_spec, r.rate_before_peak)
    assert r.yield_spec_before_peak_per_year == pytest.approx(r.rate_spec_before_peak * 5.0)
    assert r.yield_spec_before_peak_per_year_se == pytest.approx(r.rate_spec_before_peak_se * 5.0)
    # The quantiles of the spectroscopic sample: the lead times weighted by weight times efficiency.
    spec_weights = r.dt_weights * r.dt_eps
    for q, name in ((0.16, "dt_spec_q16"), (0.5, "dt_spec_q50"), (0.84, "dt_spec_q84")):
        assert getattr(r, name) == weighted_quantile(r.dt_values, spec_weights, q)
    assert r.dt_spec_q50 == pytest.approx(4.70, abs=1e-6) and r.dt_q50 == pytest.approx(9.70, abs=1e-6)
    # Their bootstrap over systems, drawn from the generator after the bootstrap of the lead times of every entry.
    lead, spec = calls
    np.testing.assert_array_equal(lead["weights"], r.dt_weights)
    np.testing.assert_array_equal(spec["weights"], spec_weights)
    np.testing.assert_array_equal(spec["groups"], r.dt_groups)
    assert spec["before"] == lead["after"] != lead["before"]
    rng = np.random.default_rng()
    rng.bit_generator.state = spec["before"]
    expected = weighted_quantile_errors(r.dt_values, spec_weights, (0.16, 0.5, 0.84), rng, groups=r.dt_groups)
    assert [r.dt_spec_q16_se, r.dt_spec_q50_se, r.dt_spec_q84_se] == expected
    assert np.isfinite(expected).all() and expected[1] > 0.0


def test_the_spectroscopic_before_peak_rate_without_a_yield_or_an_identification():
    s = _sample(_row(2.0, 19.2, 40), _row(1.0, 15.0, 0, kept=False))
    sparse = evaluate_strategy(s, Strategy((4, 4, 4), (1, 1, 1), False), np.random.default_rng(4))
    assert sparse.rate_spec_before_peak > 0.0 and not sparse.uses_budget
    assert np.isnan([sparse.yield_spec_before_peak_per_year, sparse.yield_spec_before_peak_per_year_se]).all()
    none = evaluate_strategy(s, NIGHTLY, np.random.default_rng(0), mag_shift=30.0)
    assert (none.rate_spec_before_peak, none.rate_spec_before_peak_se, none.ess_spec_before_peak) == (0.0, 0.0, 0.0)
    assert np.isnan([none.dt_spec_q16, none.dt_spec_q50, none.dt_spec_q84, none.dt_spec_q16_se, none.dt_spec_q50_se,
                     none.dt_spec_q84_se]).all()
    assert len(none.dt_eps) == 0 and none.dt_eps.dtype == float
