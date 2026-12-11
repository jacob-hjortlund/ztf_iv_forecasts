import json
import os
import subprocess
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow.parquet as pq
import pytest

from ztf_iv_forecasts.conditions import DEEPEST_DEPTH, SN_CLASSES
from ztf_iv_forecasts.identify import Cuts
from ztf_iv_forecasts.noise import mag_to_flux
from ztf_iv_forecasts.rates import (
    DT_QUANTILES,
    SAMPLE_COLUMNS,
    ReducedSample,
    evaluate_strategy,
    weighted_quantile,
    weighted_quantile_errors,
)
from ztf_iv_forecasts.reduced_io import load_reduced
from ztf_iv_forecasts.report import COLUMNS, build_table, load_samples, main
from ztf_iv_forecasts.strategies import REFERENCE, Strategy, named_slices


def _write(path, sn_class, seed, mags, weights):
    rows = []
    for i, (mag, w) in enumerate(zip(mags, weights)):
        kept = mag is not None
        flux = [float(mag_to_flux(mag))] * 30 if kept else []
        rows.append({"sn_class": sn_class, "seed": seed, "sample_id": i, "kept": kept, "weight": w,
                     "night0": 60300 if kept else -1, "flux_g": flux, "flux_r": flux, "flux_i": flux,
                     "t_peak": 60310.0, "z_lens": 0.3})
    pd.DataFrame(rows).to_parquet(path / f"{sn_class}_seed{seed}_reduced.parquet")


@pytest.fixture
def reduced(tmp_path):
    _write(tmp_path, "Ia", 1, [15.0, None, None], [2.0, 3.0, 5.0])
    _write(tmp_path, "Ia", 2, [15.0, 27.0], [4.0, 1.0])
    _write(tmp_path, "IIn", 1, [27.0, None], [1.0, 1.0])           # nothing identifiable
    return tmp_path


SLICES = {"test": [Strategy((1, 1, 1), (1, 1, 1), False), Strategy((3, 3, 3), (1, 1, 1), True)]}
SR = 0.3046174


def _write_noisy(path, sn_class, seed, n, rng, *, filters=("g", "r", "i")):
    """`n` kept systems near the detection threshold and peaking on different nights, and as many rows not
    kept, so that every rate and lead time depends on the random draws. Filters left out have no epochs."""
    rows = []
    for i in range(n):
        offset, peak_night, peak_mag = int(rng.integers(0, 10)), rng.uniform(4.0, 30.0), rng.uniform(20.1, 20.8)
        mags = peak_mag + 0.01 * (np.arange(40) - peak_night) ** 2
        flux = mag_to_flux(mags).tolist()
        curves = {f"flux_{f}": flux if f in filters else [np.nan] * 40 for f in "gri"}
        rows.append({"sn_class": sn_class, "seed": seed, "sample_id": i, "kept": True,
                     "weight": rng.exponential(1.0), "night0": 60300 + offset, **curves,
                     "t_peak": 60300.0 + offset + peak_night, "z_lens": 0.3})
    for i in range(n, 2 * n):
        rows.append({"sn_class": sn_class, "seed": seed, "sample_id": i, "kept": False, "weight": 1.0,
                     "night0": -1, "flux_g": [], "flux_r": [], "flux_i": [], "t_peak": 60310.0, "z_lens": 0.3})
    pd.DataFrame(rows).to_parquet(path / f"{sn_class}_seed{seed}_reduced.parquet")


@pytest.fixture
def noisy(tmp_path):
    rng = np.random.default_rng(42)
    _write_noisy(tmp_path, "Ia", 1, 30, rng)
    _write_noisy(tmp_path, "IIn", 1, 30, rng)
    return tmp_path


def _rows_of(table, strategy, sn_class):
    rows = table[(table["label"] == strategy.label()) & (table["sn_class"] == sn_class)]
    return rows.drop(columns="slice").reset_index(drop=True)


def test_a_row_does_not_depend_on_the_strategies_classes_or_threads_it_is_evaluated_with(noisy):
    samples = load_samples(noisy)
    a, b = Strategy((2, 2, 2), (1, 1, 1), True), Strategy((1, 2, 3), (2, 1, 1), False)
    c = Strategy((4, 4, 4), (2, 2, 2), False)
    alone = build_table(samples, {"x": [b]}, seed=4)
    crowd = build_table(samples, {"x": [a, b, c]}, seed=4, num_jobs=3)
    reordered = build_table(samples, {"y": [c, a], "x": [b]}, seed=4)
    fewer = build_table({"Ia": samples["Ia"]}, {"x": [c, b]}, seed=4, num_jobs=2)
    assert 0.0 < _rows_of(alone, b, "Ia").loc[0, "rate"]                     # the case is not empty
    for sn_class in ("Ia", "IIn", "all"):
        for other in (crowd, reordered):
            pd.testing.assert_frame_equal(_rows_of(other, b, sn_class), _rows_of(alone, b, sn_class))
    pd.testing.assert_frame_equal(_rows_of(fewer, b, "Ia"), _rows_of(alone, b, "Ia"))


def test_strategies_that_differ_only_in_a_filter_without_epochs_give_identical_results(tmp_path):
    _write_noisy(tmp_path, "Ia", 1, 30, np.random.default_rng(3), filters=("g", "r"))
    samples = load_samples(tmp_path)
    a, b = Strategy((2, 2, 1), (1, 1, 1), False), Strategy((2, 2, 5), (1, 1, 3), False)
    table = build_table(samples, {"x": [a, b]}, seed=9)
    cols = ["rate", "rate_se", "rate_spec", "rate_spec_se", "rate_before_peak", "rate_before_peak_se", "ess",
            "dt_q16", "dt_q50", "dt_q84", "dt_q16_se", "dt_q50_se", "dt_q84_se"]
    for sn_class in ("Ia", "all"):
        ra, rb = _rows_of(table, a, sn_class), _rows_of(table, b, sn_class)
        assert 0.0 < ra.loc[0, "rate_before_peak"] < ra.loc[0, "rate"]
        pd.testing.assert_frame_equal(ra[cols], rb[cols])


def test_the_summed_row_combines_the_diagnostics_of_its_classes(noisy):
    samples = load_samples(noisy)
    strategy = Strategy((1, 2, 3), (2, 1, 1), False)
    table = build_table(samples, {"x": [strategy]}, seed=2).set_index("sn_class")
    ia, iin, both = (table.loc[c] for c in ("Ia", "IIn", "all"))
    assert both.notna().all()                                       # every column of the summed row is set
    for rate, ess in (("rate", "ess"), ("rate_spec", "ess_spec"), ("rate_before_peak", "ess_before_peak"),
                      ("rate_spec_before_peak", "ess_spec_before_peak")):
        r, e = np.array([ia[rate], iin[rate]]), np.array([ia[ess], iin[ess]])
        assert both[ess] == pytest.approx(r.sum() ** 2 / (r**2 / e).sum())
        assert both[rate] == pytest.approx(r.sum())
        assert both[f"{rate}_se"] == pytest.approx(np.hypot(ia[f"{rate}_se"], iin[f"{rate}_se"]))
    assert 0.0 < both["rate_spec_before_peak"] < min(both["rate_spec"], both["rate_before_peak"])
    # The Kish value of the sum over every system of both classes, each weighted by its contribution.
    contributions = []
    for sn_class in ("IIn", "Ia"):
        r = evaluate_strategy(samples[sn_class], strategy, np.random.default_rng([2, SN_CLASSES.index(sn_class)]))
        contributions.append(np.bincount(r.dt_groups, weights=r.dt_weights))
    x = np.concatenate(contributions)
    assert both["ess"] == pytest.approx(x.sum() ** 2 / (x**2).sum())
    assert both["n_identified"] == ia["n_identified"] + iin["n_identified"] == (x > 0).sum()
    assert both["top_share"] == pytest.approx(x.max() / x.sum())
    for name in ("yield_per_year", "yield_spec_per_year", "yield_before_peak_per_year",
                 "yield_spec_before_peak_per_year"):
        assert both[name] == pytest.approx(ia[name] + iin[name])
        assert both[f"{name}_se"] == pytest.approx(np.hypot(ia[f"{name}_se"], iin[f"{name}_se"]))


def test_the_summed_row_bootstraps_with_its_documented_generator(noisy):
    samples = load_samples(noisy)
    strategy = SLICES["test"][1]
    table = build_table(samples, {"x": [strategy]}, seed=6).set_index("sn_class")
    results = [evaluate_strategy(samples[c], strategy, np.random.default_rng([6, SN_CLASSES.index(c)]))
               for c in ("IIn", "Ia")]                                  # the classes in order of name
    values = np.concatenate([r.dt_values for r in results])
    weights = np.concatenate([r.dt_weights for r in results])
    groups = np.concatenate([results[0].dt_groups, results[1].dt_groups + len(samples["IIn"].weight)])
    rng = np.random.default_rng([6, len(SN_CLASSES)])
    expected = weighted_quantile_errors(values, weights, DT_QUANTILES, rng, groups=groups)
    np.testing.assert_array_equal(table.loc["all", ["dt_q16_se", "dt_q50_se", "dt_q84_se"]].to_numpy(float), expected)
    # The spectroscopic sample's lead times, pooled in the same way, and their bootstrap after the one above.
    spec_weights = np.concatenate([r.dt_weights * r.dt_eps for r in results])
    spec = weighted_quantile_errors(values, spec_weights, DT_QUANTILES, rng, groups=groups)
    np.testing.assert_array_equal(table.loc["all", ["dt_spec_q16_se", "dt_spec_q50_se", "dt_spec_q84_se"]]
                                  .to_numpy(float), spec)
    assert np.isfinite(spec).all() and not np.array_equal(spec, expected)
    for q, name in zip(DT_QUANTILES, ("dt_spec_q16", "dt_spec_q50", "dt_spec_q84")):
        assert table.loc["all", name] == weighted_quantile(values, spec_weights, q)
    ungrouped = weighted_quantile_errors(values, weights, DT_QUANTILES, np.random.default_rng([6, len(SN_CLASSES)]))
    assert not np.array_equal(expected, ungrouped)


def _per_system(result, n_total, n_kept, before_peak=False, spectroscopic=False):
    """Each of the class's n_total systems' weight times its probability, from a result's lead-time arrays; with
    `spectroscopic`, each entry weighted by its efficiency of spectroscopic follow-up too."""
    sel = result.dt_values > 0 if before_peak else np.ones(len(result.dt_values), dtype=bool)
    eps = result.dt_eps if spectroscopic else np.ones(len(result.dt_values))
    x = np.bincount(result.dt_groups[sel], weights=(result.dt_weights * eps)[sel] * n_total, minlength=n_kept)
    return np.concatenate([x, np.zeros(n_total - n_kept)])


def _brute_ratio(xs, ys):
    """The ratio of two summed per-class means and its delta-method error, written out over every system."""
    b = sum(y.mean() for y in ys)
    ratio = sum(x.mean() for x in xs) / b
    return ratio, np.sqrt(sum(np.var(x - ratio * y, ddof=1) / len(x) for x, y in zip(xs, ys))) / b


def test_every_row_has_its_ratio_to_the_reference_strategy_with_a_paired_error(noisy):
    samples = load_samples(noisy)
    strategy = Strategy((2, 2, 2), (1, 1, 1), True)
    table = build_table(samples, {"x": [strategy]}, seed=8)
    assert REFERENCE.label() not in set(table["label"])            # evaluated for the ratios only
    ratios = {(False, False): "rate_rel", (True, False): "rate_before_peak_rel", (False, True): "rate_spec_rel",
              (True, True): "rate_spec_before_peak_rel"}       # (before peak, spectroscopic): the ratio's column
    xs, ys = {}, {}
    for sn_class in ("IIn", "Ia"):
        s, rng_of = samples[sn_class], lambda: np.random.default_rng([8, SN_CLASSES.index(sn_class)])
        row, ref = evaluate_strategy(s, strategy, rng_of()), evaluate_strategy(s, REFERENCE, rng_of())
        for key in ratios:
            xs[sn_class, key] = _per_system(row, s.n_total, len(s.weight), *key)
            ys[sn_class, key] = _per_system(ref, s.n_total, len(s.weight), *key)
    rows = _rows_of(table, strategy, "Ia").iloc[0], _rows_of(table, strategy, "all").iloc[0]
    for classes, row in ((("Ia",), rows[0]), (("IIn", "Ia"), rows[1])):
        for key, name in ratios.items():
            expected = _brute_ratio([xs[c, key] for c in classes], [ys[c, key] for c in classes])
            assert (row[name], row[f"{name}_se"]) == pytest.approx(expected, rel=1e-9)
            assert 0.0 < row[f"{name}_se"] < row[name]
    assert len({rows[1][name] for name in ratios.values()}) == 4                 # four different ratios
    with_reference = build_table(samples, {"x": [strategy, REFERENCE]}, seed=8)
    cols = [column for name in ratios.values() for column in (name, f"{name}_se")]
    pd.testing.assert_frame_equal(_rows_of(with_reference, strategy, "all")[cols],
                                  _rows_of(table, strategy, "all")[cols])
    reference_rows = with_reference[with_reference["label"] == REFERENCE.label()]
    assert len(reference_rows) == 3
    assert (reference_rows[list(ratios.values())] == 1.0).all().all()
    assert (reference_rows[[f"{name}_se" for name in ratios.values()]] == 0.0).all().all()


def test_the_paired_error_of_a_ratio_is_far_below_the_quadrature_of_the_two_errors(noisy):
    # The two strategies see the same systems, so the rare heavy ones move both rates together.
    samples = load_samples(noisy)
    strategy = Strategy((2, 2, 2), (1, 1, 1), False)
    table = build_table(samples, {"x": [strategy, REFERENCE]}, seed=3)
    for sn_class in ("Ia", "all"):
        row, ref = _rows_of(table, strategy, sn_class).iloc[0], _rows_of(table, REFERENCE, sn_class).iloc[0]
        assert row["rate_rel"] == pytest.approx(row["rate"] / ref["rate"])
        quadrature = row["rate_rel"] * np.hypot(row["rate_se"] / row["rate"], ref["rate_se"] / ref["rate"])
        assert row["rate_rel_se"] < 0.3 * quadrature


def test_a_reference_that_identifies_nothing_gives_no_ratio(tmp_path):
    # Six nights of light curve: every night spans five days, a visit every third night never does.
    flux = [float(mag_to_flux(15.0))] * 6
    rows = [{"sn_class": "Ia", "kept": True, "weight": 1.0, "night0": 60300, "flux_g": flux, "flux_r": flux,
             "flux_i": flux, "t_peak": 60310.0, "z_lens": 0.3}] * 3
    table = build_table({"Ia": ReducedSample.from_frame(pd.DataFrame(rows))}, SLICES, seed=1)
    nightly = _rows_of(table, SLICES["test"][0], "all").iloc[0]
    assert nightly["rate"] > 0.0
    assert np.isnan(nightly[["rate_rel", "rate_rel_se", "rate_before_peak_rel", "rate_before_peak_rel_se",
                             "rate_spec_rel", "rate_spec_rel_se", "rate_spec_before_peak_rel",
                             "rate_spec_before_peak_rel_se"]].to_numpy(float)).all()


def test_a_class_outside_the_known_classes_is_refused(tmp_path):
    _write(tmp_path, "Iax", 1, [15.0], [1.0])
    with pytest.raises(ValueError, match="Iax"):
        build_table(load_samples(tmp_path), SLICES, seed=1)


def test_the_report_script_runs_from_any_directory_with_a_number_of_realisations(tmp_path):
    root = Path(__file__).resolve().parents[1]
    log = tmp_path / "calls.txt"
    stub = tmp_path / "python"
    stub.write_text(f'#!/bin/sh\necho "$PYTHONPATH $*" >> {log}\n')
    stub.chmod(0o755)
    env = os.environ | {"PY": str(stub), "N_REALISATIONS": "7"}
    subprocess.run(["bash", str(root / "scripts" / "run_report.sh"), "in", "out", "3"], cwd=tmp_path, env=env,
                   check=True)
    report, *figures = log.read_text().splitlines()
    assert report.split()[0] == str(root / "src")
    assert "-m ztf_iv_forecasts.report --reduced in --out out" in report and "--num-jobs 3" in report
    assert "--n-realisations 7" in report
    assert all("-m ztf_iv_forecasts.figures --table out/strategy_table.parquet --out out/figures" in f
               for f in figures)
    assert [f.split("--sn-class ")[1] for f in figures] == ["all", "Ia"]
    assert "--min-brighter-than-cut" not in report
    log.unlink()
    del env["N_REALISATIONS"]
    subprocess.run(["bash", str(root / "scripts" / "run_report.sh"), "in", "out"], cwd=tmp_path, env=env, check=True)
    assert "--n-realisations 4" in log.read_text().splitlines()[0]
    log.unlink()
    subprocess.run(["bash", str(root / "scripts" / "run_report.sh"), "in", "out"], cwd=tmp_path,
                   env=env | {"MIN_BRIGHTER_THAN_CUT": "1"}, check=True)
    assert "--min-brighter-than-cut 1" in log.read_text().splitlines()[0]


def test_seeds_are_concatenated_per_class(reduced):
    samples = load_samples(reduced)
    assert sorted(samples) == ["IIn", "Ia"]
    assert samples["Ia"].n_total == 5 and len(samples["Ia"].weight) == 3
    assert samples["IIn"].n_total == 2


def test_table_rows_and_the_sum_over_classes(reduced):
    table = build_table(load_samples(reduced), SLICES, seed=1)
    assert len(table) == 2 * 3 and set(table["sn_class"]) == {"Ia", "IIn", "all"} and (table["slice"] == "test").all()
    nightly = table[table["label"] == "g1x/1 r1x/1 i1x/1 shared"].set_index("sn_class")
    assert nightly.loc["Ia", "rate"] == pytest.approx(SR * 6.0 / 5.0, rel=1e-6)
    assert nightly.loc["IIn", "rate"] == 0.0 and nightly.loc["IIn", "rate_se"] == 0.0
    assert np.isnan(nightly.loc["IIn", "dt_q50"])
    assert nightly.loc["all", "rate"] == pytest.approx(nightly.loc["Ia", "rate"])
    assert nightly.loc["all", "rate_se"] == pytest.approx(nightly.loc["Ia", "rate_se"])
    # Only Ia has a positive rate, so the summed row's effective sample sizes are Ia's.
    assert nightly.loc["all", "n_total"] == 7 and nightly.loc["all", "ess"] == pytest.approx(nightly.loc["Ia", "ess"])
    assert nightly.loc["all", "ess_before_peak"] == pytest.approx(nightly.loc["Ia", "ess_before_peak"])
    assert nightly.loc["all", "n_identified"] == nightly.loc["Ia", "n_identified"] == 2
    assert nightly.loc["all", "dt_q50"] == pytest.approx(nightly.loc["Ia", "dt_q50"])
    assert nightly.loc["all", "yield_per_year"] == pytest.approx(nightly.loc["Ia", "rate"] * 5.0)


def test_the_table_is_reproducible_and_independent_of_the_number_of_jobs(reduced):
    samples = load_samples(reduced)
    cols = ["rate", "rate_spec", "dt_q50"]
    a = build_table(samples, SLICES, seed=7)[cols].to_numpy()
    b = build_table(samples, SLICES, seed=7, num_jobs=2)[cols].to_numpy()
    np.testing.assert_array_equal(a, b)


def test_a_class_brightness_shift_is_applied(reduced):
    table = build_table(load_samples(reduced), {"test": SLICES["test"][:1]}, seed=1, class_mag_shift={"Ia": 30.0})
    assert (table["rate"] == 0.0).all()
    # No class has a positive rate: the summed row has no effective sample size and no largest share.
    summed = table[table["sn_class"] == "all"].iloc[0]
    assert np.isnan(summed[["ess", "ess_spec", "ess_before_peak", "ess_spec_before_peak", "top_share"]]
                    .to_numpy(float)).all()
    assert summed["n_identified"] == 0


def test_per_area_rows_have_no_yield_and_a_strategy_in_two_slices_agrees(reduced):
    slices = {name: named_slices()[name] for name in ("cadence_only", "common")}
    table = build_table(load_samples(reduced), slices, seed=1)
    assert len(table) == (11 + 11) * 3
    for sn_class in ("Ia", "all"):
        rows = table[table["sn_class"] == sn_class]
        sparse = rows[(rows["slice"] == "cadence_only") & (rows["label"] == "g1x/7 r1x/7 i1x/7 shared")].iloc[0]
        assert not sparse["uses_budget"] and np.isnan(sparse["yield_per_year"]) and sparse["rate"] > 0.0
        both = rows[rows["label"] == "g1x/3 r1x/3 i1x/3 shared"]
        assert sorted(both["slice"]) == ["cadence_only", "common"] and both["rate"].nunique() == 1
        assert both["uses_budget"].all() and both["yield_per_year"].notna().all()


def test_the_command_writes_the_table_for_named_slices(reduced, tmp_path):
    out = tmp_path / "report"
    main(["--reduced", str(reduced), "--out", str(out), "--seed", "3", "--slices", "area_depth",
          "--n-realisations", "2"])
    table = pd.read_parquet(out / "strategy_table.parquet")
    assert len(table) == len(named_slices()["area_depth"]) * 3 and (table["slice"] == "area_depth").all()
    assert (out / "strategy_table.csv").exists()
    meta = json.loads((out / "report_meta.json").read_text())
    assert meta["seed"] == 3 and meta["rows_per_class"] == {"IIn": 2, "Ia": 5}


# The tests below cover the controller's amendments to the brief.


def _one_bright_system_of_two(sn_class, t_peak):
    """A sample of two systems, of which only the first is kept: it is bright enough to be identified
    whenever it is observed."""
    flux = [float(mag_to_flux(15.0))] * 30
    common = {"sn_class": sn_class, "weight": 1.0, "t_peak": t_peak, "z_lens": 0.3}
    return ReducedSample.from_frame(pd.DataFrame([
        {**common, "kept": True, "night0": 60300, "flux_g": flux, "flux_r": flux, "flux_i": flux},
        {**common, "kept": False, "night0": -1, "flux_g": [], "flux_r": [], "flux_i": []},
    ]))


def test_the_sum_over_classes_adds_errors_in_quadrature_and_resamples_the_systems_of_every_class():
    # One kept system per class, so each class's lead-time error cannot be estimated (NaN). The two systems
    # peak ten days apart: given the same bootstrap label (both are system 0 of their class) the sum would
    # rest on one system too, and its error would be NaN as well.
    samples = {"Ia": _one_bright_system_of_two("Ia", 60310.0), "IIn": _one_bright_system_of_two("IIn", 60320.0)}
    table = build_table(samples, {"test": SLICES["test"][:1]}, seed=1).set_index("sn_class")
    assert np.isnan(table.loc["Ia", "dt_q50_se"]) and np.isnan(table.loc["IIn", "dt_q50_se"])
    assert table.loc["all", "dt_q50_se"] > 0.0
    ia, iin, both = (table.loc[c] for c in ("Ia", "IIn", "all"))
    assert ia["rate_se"] > 0.0 and iin["rate_se"] > 0.0
    assert both["rate_se"] == pytest.approx(np.hypot(ia["rate_se"], iin["rate_se"]))
    assert both["rate"] == pytest.approx(ia["rate"] + iin["rate"])


def test_the_sum_over_classes_resamples_a_system_with_all_its_realisations():
    # Every seventh night: the system's lead time depends on its phase, which each realisation draws anew.
    # Its realisations resampled as one system, the sum rests on one system and its error is NaN, as is
    # the class's; resampled as twelve independent entries, it would be positive.
    weekly = Strategy((7, 7, 7), (1, 1, 1), False)
    table = build_table({"Ia": _one_bright_system_of_two("Ia", 60310.0)}, {"test": [weekly]}, seed=1,
                        n_realisations=12).set_index("sn_class")
    assert table.loc["all", "dt_q16"] < table.loc["all", "dt_q84"]
    assert np.isnan(table.loc["Ia", "dt_q50_se"]) and np.isnan(table.loc["all", "dt_q50_se"])


def test_each_class_row_is_evaluate_strategy_with_its_documented_generator(reduced):
    samples = load_samples(reduced)
    table = build_table(samples, SLICES, seed=5)
    strategy = SLICES["test"][1]
    # The class's generator, the same for every strategy: keyed on the seed and the class's place in SN_CLASSES.
    expected = evaluate_strategy(samples["Ia"], strategy, np.random.default_rng([5, SN_CLASSES.index("Ia")]))
    row = table[(table["label"] == strategy.label()) & (table["sn_class"] == "Ia")].iloc[0]
    cols = ["rate", "rate_before_peak", "ess", "ess_spec", "ess_before_peak", "n_identified", "top_share",
            "yield_per_year_se", "dt_q16", "dt_q50", "dt_q84", "dt_q16_se", "dt_q50_se", "dt_q84_se",
            "rate_spec_before_peak", "rate_spec_before_peak_se", "ess_spec_before_peak",
            "yield_spec_before_peak_per_year", "yield_spec_before_peak_per_year_se", "dt_spec_q16", "dt_spec_q50",
            "dt_spec_q84", "dt_spec_q16_se", "dt_spec_q50_se", "dt_spec_q84_se"]
    np.testing.assert_array_equal(row[cols].to_numpy(dtype=float), [getattr(expected, c) for c in cols])


def test_the_table_keeps_cadence_and_exposures_and_drops_the_lead_time_arrays(reduced):
    table = build_table(load_samples(reduced), {"test": SLICES["test"][1:]}, seed=1)
    assert {"dt_values", "dt_weights", "dt_groups", "dt_eps"}.isdisjoint(table.columns)
    assert all(tuple(c) == (3, 3, 3) for c in table["cadence"])
    assert all(tuple(e) == (1, 1, 1) for e in table["exposures"])


def test_a_reduced_file_whose_rows_differ_from_its_num_samples_is_refused(reduced):
    path = reduced / "Ia_seed2_reduced.parquet"
    written = pq.read_table(path)

    def record_num_samples(n):
        metadata = {**written.schema.metadata, b"num_samples": json.dumps(n).encode()}
        pq.write_table(written.replace_schema_metadata(metadata), path)

    record_num_samples(2)
    assert load_samples(reduced)["Ia"].n_total == 5
    record_num_samples(2000)
    with pytest.raises(ValueError, match="Ia_seed2_reduced.parquet"):
        load_samples(reduced)


def test_the_seeds_of_a_class_are_read_in_numerical_order(tmp_path):
    _write(tmp_path, "Ia", 10, [15.0], [7.0])
    _write(tmp_path, "Ia", 2, [15.0], [4.0])
    assert load_samples(tmp_path)["Ia"].weight.tolist() == [4.0, 7.0]


def test_an_empty_directory_and_a_shift_for_a_missing_class_are_refused(reduced, tmp_path):
    (tmp_path / "empty").mkdir()
    with pytest.raises(FileNotFoundError):
        load_samples(tmp_path / "empty")
    with pytest.raises(ValueError, match="Ib"):
        build_table(load_samples(reduced), SLICES, seed=1, class_mag_shift={"Ib": 1.0})


def test_the_command_evaluates_the_full_grid_with_class_shifts(reduced, tmp_path, monkeypatch):
    monkeypatch.setattr("ztf_iv_forecasts.report.strategy_grid", lambda: SLICES["test"])
    out = tmp_path / "report"
    main(["--reduced", str(reduced), "--out", str(out), "--seed", "1", "--full-grid", "--class-mag-shift", "Ia=30",
          "--n-realisations", "1", "--num-jobs", "2"])
    table = pd.read_parquet(out / "strategy_table.parquet")
    assert len(table) == 2 * 3 and (table["slice"] == "grid").all() and (table["rate"] == 0.0).all()
    meta = json.loads((out / "report_meta.json").read_text())
    assert meta["slices"] == ["grid"] and meta["class_mag_shift"] == {"Ia": 30.0}
    assert meta["classes"] == ["IIn", "Ia"] and meta["num_jobs"] == 2


# The record of a run, the checks of the command's arguments and its memory.


def _record_reduction(path, **values):
    """Add `values` to the reduction record in the schema metadata of the reduced file `path`."""
    written = pq.read_table(path)
    recorded = {key.encode(): json.dumps(value).encode() for key, value in values.items()}
    pq.write_table(written.replace_schema_metadata({**(written.schema.metadata or {}), **recorded}), path)


@pytest.mark.parametrize("arguments, message", [
    (["--n-realisations", "0"], "--n-realisations must be at least 1"),
    (["--num-jobs", "0"], "--num-jobs must be at least 1"),
    (["--chunk-size", "0"], "--chunk-size must be at least 1"),
    (["--class-mag-shift", "Ib=0.5"], "Ib"),
])
def test_the_command_checks_its_arguments_before_loading_anything(reduced, tmp_path, monkeypatch, capsys, arguments,
                                                                  message):
    def refuse(*args, **kwargs):
        raise AssertionError("the samples were loaded")

    monkeypatch.setattr("ztf_iv_forecasts.report._load_samples", refuse)
    out = tmp_path / "report"
    with pytest.raises(SystemExit) as stopped:
        main(["--reduced", str(reduced), "--out", str(out), "--seed", "1", *arguments])
    assert stopped.value.code == 2 and message in capsys.readouterr().err and not out.exists()


def test_the_command_writes_its_record_before_evaluating_and_completes_it_after(reduced, tmp_path, monkeypatch,
                                                                                caplog):
    _record_reduction(reduced / "Ia_seed1_reduced.parquet", faint_margin=1.5, reduce_commit="abc", num_samples=3)
    _record_reduction(reduced / "Ia_seed2_reduced.parquet", faint_margin=1.5, reduce_commit="def")
    out = tmp_path / "report"
    seen = []

    def build_table_after_the_record(*args, **kwargs):
        seen.append(json.loads((out / "report_meta.json").read_text()))
        return build_table(*args, **kwargs)

    monkeypatch.setattr("ztf_iv_forecasts.report.build_table", build_table_after_the_record)
    main(["--reduced", str(reduced), "--out", str(out), "--seed", "2", "--slices", "cadence_only",
          "--n-realisations", "1", "--chunk-size", "2"])
    before, = seen
    after = json.loads((out / "report_meta.json").read_text())
    assert "table_rows" not in before and after["table_rows"] == 11 * 3
    assert {key: value for key, value in after.items() if key != "table_rows"} == before
    assert after["files"] == {"IIn": [{"name": "IIn_seed1_reduced.parquet", "seed": 1, "rows": 2}],
                              "Ia": [{"name": "Ia_seed1_reduced.parquet", "seed": 1, "rows": 3},
                                     {"name": "Ia_seed2_reduced.parquet", "seed": 2, "rows": 2}]}
    assert after["rows_per_class"] == {"IIn": 2, "Ia": 5} and after["chunk_size"] == 2
    assert after["missing_classes"] == ["II", "IIb", "Ib", "Ic", "Ic-BL"]
    assert after["reductions"] == {"IIn": {"reduce_commit": [None], "faint_margin": [None]},
                                   "Ia": {"reduce_commit": ["abc", "def"], "faint_margin": [1.5]}}
    assert after["cuts"] == {"snr": 5.0, "min_detections": 5, "min_filters": 2, "min_span_days": 5.0,
                             "m_cut": -20.5, "min_brighter_than_cut": 3, "spec_s": 4.5, "spec_m0": 19.5}
    assert after["numpy_version"] == np.__version__
    assert isinstance(after["dirty"], bool) and len(after["commit"]) == 40
    warnings = [r.getMessage() for r in caplog.records if r.levelname == "WARNING"]
    assert any("II, IIb, Ib, Ic, Ic-BL" in w for w in warnings)
    assert any("Ia" in w and "reduce_commit" in w for w in warnings)


def test_a_brightening_shift_is_checked_against_the_faint_margin_of_the_reduction(reduced, tmp_path, caplog):
    for path in reduced.glob("Ia_*.parquet"):
        _record_reduction(path, faint_margin=1.5)
    base = ["--reduced", str(reduced), "--seed", "1", "--slices", "cadence_only", "--n-realisations", "1"]
    main([*base, "--out", str(tmp_path / "a"), "--class-mag-shift", "Ia=-0.8"])
    assert any("Ia" in r.getMessage() and "0.70 mag" in r.getMessage() for r in caplog.records
               if r.levelname == "WARNING")
    with pytest.raises(SystemExit):
        main([*base, "--out", str(tmp_path / "b"), "--class-mag-shift", "Ia=-1.2"])
    assert not (tmp_path / "b").exists()
    caplog.clear()
    main([*base, "--out", str(tmp_path / "c"), "--class-mag-shift", "IIn=-1.2"])    # no margin recorded
    assert any("IIn" in r.getMessage() and "cannot be checked" in r.getMessage() for r in caplog.records)


def test_the_chunk_size_reaches_every_evaluation(noisy):
    samples = load_samples(noisy)
    strategy = SLICES["test"][1]
    table = build_table(samples, {"x": [strategy]}, seed=3, chunk_size=7)
    expected = evaluate_strategy(samples["Ia"], strategy, np.random.default_rng([3, SN_CLASSES.index("Ia")]),
                                 chunk_size=7)
    row = _rows_of(table, strategy, "Ia").iloc[0]
    assert row["rate_spec"] == expected.rate_spec and row["dt_q50"] == expected.dt_q50
    assert build_table(samples, {"x": [strategy]}, seed=3).equals(build_table(samples, {"x": [strategy]}, seed=3,
                                                                              chunk_size=500))


def test_the_report_reads_only_the_columns_a_sample_uses(reduced, monkeypatch):
    requested = []

    def spy(paths, columns=None):
        requested.append(columns)
        return load_reduced(paths, columns=columns)

    monkeypatch.setattr("ztf_iv_forecasts.report.load_reduced", spy)
    load_samples(reduced)
    assert requested == [list(SAMPLE_COLUMNS)] * 2
    frame = load_reduced([reduced / "Ia_seed1_reduced.parquet", reduced / "Ia_seed2_reduced.parquet"],
                         columns=list(SAMPLE_COLUMNS))
    assert list(frame.columns) == list(SAMPLE_COLUMNS) and len(frame) == 5


def test_the_help_says_the_slices_are_evaluated_in_the_standard_order(capsys):
    with pytest.raises(SystemExit):
        main(["--help"])
    assert "standard order" in " ".join(capsys.readouterr().out.split())


# The guard against mixing luminosity-function models within a class.


def test_the_record_gives_each_classs_luminosity_function_models(reduced, tmp_path):
    _record_reduction(reduced / "Ia_seed1_reduced.parquet", lf_model="vincenzi21")    # Ia seed 2 records none
    _record_reduction(reduced / "IIn_seed1_reduced.parquet", lf_model="goldstein19")
    out = tmp_path / "report"
    main(["--reduced", str(reduced), "--out", str(out), "--seed", "1", "--slices", "cadence_only", "--n-realisations", "1"])
    meta = json.loads((out / "report_meta.json").read_text())
    assert meta["run_settings"]["Ia"]["lf_model"] == ["vincenzi21"]      # a table without the key counts as vincenzi21
    assert meta["run_settings"]["IIn"]["lf_model"] == ["goldstein19"]


def test_a_class_that_mixes_luminosity_function_models_is_refused_before_anything_is_loaded(reduced, tmp_path,
                                                                                             monkeypatch, capsys):
    def refuse(*args, **kwargs):
        raise AssertionError("the samples were loaded")

    _write(reduced, "IIn", 2, [27.0], [1.0])
    _record_reduction(reduced / "IIn_seed2_reduced.parquet", lf_model="goldstein19")   # IIn seed 1 records none
    monkeypatch.setattr("ztf_iv_forecasts.report._load_samples", refuse)
    out = tmp_path / "report"
    with pytest.raises(SystemExit) as stopped:
        main(["--reduced", str(reduced), "--out", str(out), "--seed", "1"])
    err = capsys.readouterr().err
    assert stopped.value.code == 2 and "IIn" in err and "lf_model" in err and "goldstein19" in err and "vincenzi21" in err
    assert not out.exists()


# The guards of a magnification-bounded sample.

BOUND = {"sampling": "mu_bounded", "mu_cap": 30.0, "mu_margin_mag": 1.5, "mu_floor": 3.0, "m_cut": -20.5,
         "deepest_depth": dict(DEEPEST_DEPTH)}
BASE = ["--seed", "1", "--slices", "cadence_only", "--n-realisations", "1"]
# What a bounded class's entry of mu_bound_checks holds when its bound is the current one.
CHECKED = {"m_cut_recorded": -20.5, "cuts_m_cut": -20.5, "min_brighter_than_cut": 3,
           "deepest_depth_recorded": dict(DEEPEST_DEPTH), "deepest_depth_current": dict(DEEPEST_DEPTH)}


def _bound_ia(reduced, **changes):
    for path in reduced.glob("Ia_*.parquet"):
        _record_reduction(path, **(BOUND | changes))


def test_a_class_that_mixes_sampling_modes_is_refused(reduced, tmp_path, capsys):
    _record_reduction(reduced / "Ia_seed2_reduced.parquet", **BOUND)          # Ia seed 1 records none: caustic
    with pytest.raises(SystemExit) as stopped:
        main(["--reduced", str(reduced), "--out", str(tmp_path / "report"), *BASE])
    err = capsys.readouterr().err
    assert stopped.value.code == 2 and "Ia" in err and "sampling" in err and "mu_bounded" in err and "caustic" in err
    assert not (tmp_path / "report").exists()


def test_a_bounded_class_records_its_bound_and_passes_the_default_cuts(reduced, tmp_path):
    _bound_ia(reduced)
    out = tmp_path / "report"
    main(["--reduced", str(reduced), "--out", str(out), *BASE])
    meta = json.loads((out / "report_meta.json").read_text())
    assert meta["run_settings"]["Ia"]["sampling"] == ["mu_bounded"] and meta["run_settings"]["IIn"]["sampling"] == ["caustic"]
    assert meta["mu_bounds"] == {"Ia": {key: [value] for key, value in BOUND.items() if key != "sampling"}}
    assert meta["mu_bound_checks"] == {"Ia": CHECKED}                 # equal depths pass


def test_a_bounded_class_refuses_a_fainter_absolute_magnitude_cut(reduced, tmp_path, monkeypatch, capsys):
    from dataclasses import dataclass

    @dataclass(frozen=True)
    class FainterCuts(Cuts):
        m_cut: float = -20.0

    _bound_ia(reduced)
    monkeypatch.setattr("ztf_iv_forecasts.report.Cuts", FainterCuts)
    with pytest.raises(SystemExit) as stopped:
        main(["--reduced", str(reduced), "--out", str(tmp_path / "a"), *BASE])
    err = capsys.readouterr().err
    assert stopped.value.code == 2 and "Ia" in err and "m_cut" in err and "-20" in err
    _bound_ia(reduced, m_cut=-19.5)                                     # a bound for a fainter cut allows it
    main(["--reduced", str(reduced), "--out", str(tmp_path / "b"), *BASE])


def test_a_brightening_shift_of_a_bounded_class_is_checked_against_the_margin_of_its_bound(reduced, tmp_path, caplog):
    _bound_ia(reduced, mu_margin_mag=1.0)               # the reduction records no faint margin here
    main(["--reduced", str(reduced), "--out", str(tmp_path / "a"), *BASE, "--class-mag-shift", "Ia=-0.4"])
    assert any("Ia" in r.getMessage() and "0.60 mag" in r.getMessage() and "bound" in r.getMessage()
               for r in caplog.records if r.levelname == "WARNING")
    meta = json.loads((tmp_path / "a" / "report_meta.json").read_text())
    assert meta["mu_bound_checks"]["Ia"] == CHECKED | {"mag_shift": -0.4, "mu_margin_mag": 1.0,
                                                       "margin_remaining": pytest.approx(0.6)}
    with pytest.raises(SystemExit):
        main(["--reduced", str(reduced), "--out", str(tmp_path / "b"), *BASE, "--class-mag-shift", "Ia=-0.6"])
    assert not (tmp_path / "b").exists()
    main(["--reduced", str(reduced), "--out", str(tmp_path / "c"), *BASE, "--class-mag-shift", "Ia=2.0"])  # fainter


def test_a_class_that_mixes_reddening_recalibrations_is_refused(reduced, tmp_path, capsys):
    _record_reduction(reduced / "Ia_seed2_reduced.parquet", sfd_recalibration=0.86)   # seed 1 records none: 1.0
    with pytest.raises(SystemExit) as stopped:
        main(["--reduced", str(reduced), "--out", str(tmp_path / "report"), *BASE])
    err = capsys.readouterr().err
    assert stopped.value.code == 2 and "Ia" in err and "sfd_recalibration" in err and "0.86" in err and "1.0" in err
    _record_reduction(reduced / "Ia_seed1_reduced.parquet", sfd_recalibration=0.86)
    main(["--reduced", str(reduced), "--out", str(tmp_path / "report"), *BASE])
    meta = json.loads((tmp_path / "report" / "report_meta.json").read_text())
    assert meta["run_settings"]["Ia"]["sfd_recalibration"] == [0.86]
    assert meta["run_settings"]["IIn"]["sfd_recalibration"] == [1.0]


@pytest.mark.parametrize("missing", ["m_cut", "mu_margin_mag", "deepest_depth"])
def test_a_bounded_file_without_the_record_of_its_bound_is_refused(reduced, tmp_path, capsys, missing):
    _record_reduction(reduced / "Ia_seed1_reduced.parquet", **BOUND)
    _record_reduction(reduced / "Ia_seed2_reduced.parquet", **{k: v for k, v in BOUND.items() if k != missing})
    with pytest.raises(SystemExit) as stopped:
        main(["--reduced", str(reduced), "--out", str(tmp_path / "report"), *BASE])
    err = capsys.readouterr().err
    assert stopped.value.code == 2 and "Ia" in err and "do not all record" in err and not (tmp_path / "report").exists()


def test_a_bounded_class_drawn_for_shallower_depths_than_the_current_ones_is_refused(reduced, tmp_path, capsys):
    shallower = dict(DEEPEST_DEPTH) | {"r": DEEPEST_DEPTH["r"] - 0.2}
    _record_reduction(reduced / "Ia_seed1_reduced.parquet", **BOUND)
    _record_reduction(reduced / "Ia_seed2_reduced.parquet", **(BOUND | {"deepest_depth": shallower}))
    with pytest.raises(SystemExit) as stopped:
        main(["--reduced", str(reduced), "--out", str(tmp_path / "a"), *BASE])
    err = capsys.readouterr().err
    assert stopped.value.code == 2 and "Ia" in err and "deepest" in err and " r " in err and not (tmp_path / "a").exists()
    # Deeper recorded depths (a bound drawn for deeper strategies than the current ones) pass, and are recorded.
    deeper = {f: depth + 0.3 for f, depth in DEEPEST_DEPTH.items()}
    _bound_ia(reduced, deepest_depth=deeper)
    main(["--reduced", str(reduced), "--out", str(tmp_path / "b"), *BASE])
    checks = json.loads((tmp_path / "b" / "report_meta.json").read_text())["mu_bound_checks"]["Ia"]
    assert checks["deepest_depth_recorded"] == pytest.approx(deeper) and checks["deepest_depth_current"] == DEEPEST_DEPTH


def test_the_cuts_given_to_build_table_are_the_cuts_applied(noisy):
    samples = load_samples(noisy)
    strategy = SLICES["test"][1]
    default = build_table(samples, {"x": [strategy]}, seed=3)
    assert (default.loc[default["sn_class"] == "Ia", "rate"] > 0.0).all()
    impossible = build_table(samples, {"x": [strategy]}, seed=3, cuts=Cuts(min_detections=1000), num_jobs=2)
    assert (impossible["rate"] == 0.0).all()
    looser = Cuts(snr=3.0, min_detections=3)
    table = build_table(samples, {"x": [strategy]}, seed=3, cuts=looser)
    expected = evaluate_strategy(samples["Ia"], strategy, np.random.default_rng([3, SN_CLASSES.index("Ia")]), cuts=looser)
    row = _rows_of(table, strategy, "Ia").iloc[0]
    assert row["rate"] == expected.rate != _rows_of(default, strategy, "Ia").iloc[0]["rate"]


def test_the_command_applies_the_cuts_it_records(reduced, tmp_path, monkeypatch):
    from dataclasses import dataclass

    @dataclass(frozen=True)
    class NoIdentification(Cuts):
        min_detections: int = 1000

    monkeypatch.setattr("ztf_iv_forecasts.report.Cuts", NoIdentification)
    main(["--reduced", str(reduced), "--out", str(tmp_path / "report"), *BASE])
    assert json.loads((tmp_path / "report" / "report_meta.json").read_text())["cuts"]["min_detections"] == 1000
    assert (pd.read_parquet(tmp_path / "report" / "strategy_table.parquet")["rate"] == 0.0).all()


def test_files_of_different_margins_are_pooled_and_a_shift_is_checked_against_the_smallest(reduced, tmp_path, caplog):
    _record_reduction(reduced / "Ia_seed1_reduced.parquet", **BOUND)                              # 1.5 mag
    _record_reduction(reduced / "Ia_seed2_reduced.parquet", **(BOUND | {"mu_margin_mag": 0.75}))
    main(["--reduced", str(reduced), "--out", str(tmp_path / "a"), *BASE])                         # no refusal
    meta = json.loads((tmp_path / "a" / "report_meta.json").read_text())
    assert meta["mu_bounds"]["Ia"]["mu_margin_mag"] == [1.5, 0.75]
    main(["--reduced", str(reduced), "--out", str(tmp_path / "b"), *BASE, "--class-mag-shift", "Ia=-0.2"])
    checks = json.loads((tmp_path / "b" / "report_meta.json").read_text())["mu_bound_checks"]["Ia"]
    assert checks["mu_margin_mag"] == 0.75 and checks["margin_remaining"] == pytest.approx(0.55)
    with pytest.raises(SystemExit):               # 1.5 - 0.3 would pass; the smallest margin, 0.75 - 0.3, does not
        main(["--reduced", str(reduced), "--out", str(tmp_path / "c"), *BASE, "--class-mag-shift", "Ia=-0.3"])


def test_a_run_at_the_smallest_margin_passes_the_report_without_a_shift(reduced, tmp_path):
    from ztf_iv_forecasts.conditions import MIN_MARGIN_MAG

    _bound_ia(reduced, mu_margin_mag=MIN_MARGIN_MAG)
    main(["--reduced", str(reduced), "--out", str(tmp_path / "a"), *BASE])
    with pytest.raises(SystemExit):
        main(["--reduced", str(reduced), "--out", str(tmp_path / "b"), *BASE, "--class-mag-shift", "Ia=-0.01"])


# The number of detections brighter than the cut, a setting of the report.


def test_the_option_sets_the_cuts_that_are_applied_and_recorded(reduced, tmp_path, monkeypatch):
    applied = []

    def spy(*args, **kwargs):
        applied.append(kwargs["cuts"])
        return build_table(*args, **kwargs)

    monkeypatch.setattr("ztf_iv_forecasts.report.build_table", spy)
    main(["--reduced", str(reduced), "--out", str(tmp_path / "a"), *BASE, "--min-brighter-than-cut", "1"])
    main(["--reduced", str(reduced), "--out", str(tmp_path / "b"), *BASE])
    assert [cuts.min_brighter_than_cut for cuts in applied] == [1, 3]
    recorded = [json.loads((tmp_path / d / "report_meta.json").read_text())["cuts"]["min_brighter_than_cut"] for d in "ab"]
    assert recorded == [1, 3] and applied[0] == Cuts(min_brighter_than_cut=1)


@pytest.mark.parametrize("value", ["-1", "1.5", "three"])
def test_the_option_takes_a_whole_number_of_at_least_zero(reduced, tmp_path, capsys, value):
    with pytest.raises(SystemExit) as stopped:
        main(["--reduced", str(reduced), "--out", str(tmp_path / "r"), *BASE, "--min-brighter-than-cut", value])
    assert stopped.value.code == 2 and "--min-brighter-than-cut" in capsys.readouterr().err
    assert not (tmp_path / "r").exists()


def test_a_bounded_class_is_refused_when_the_magnitude_requirement_is_switched_off(reduced, tmp_path, capsys):
    _bound_ia(reduced)
    with pytest.raises(SystemExit) as stopped:
        main(["--reduced", str(reduced), "--out", str(tmp_path / "zero"), *BASE, "--min-brighter-than-cut", "0"])
    err = capsys.readouterr().err
    assert stopped.value.code == 2 and "Ia" in err and "min_brighter_than_cut" in err
    for value in ("1", "3"):
        main(["--reduced", str(reduced), "--out", str(tmp_path / value), *BASE, "--min-brighter-than-cut", value])
        checks = json.loads((tmp_path / value / "report_meta.json").read_text())["mu_bound_checks"]["Ia"]
        assert checks["min_brighter_than_cut"] == int(value)


# The columns of the spectroscopic before-peak rate.

# The columns added with the spectroscopic before-peak rate, in their order; they follow every column the table had.
ADDED = ["rate_spec_before_peak", "rate_spec_before_peak_se", "ess_spec_before_peak", "yield_spec_before_peak_per_year",
         "yield_spec_before_peak_per_year_se", "dt_spec_q16", "dt_spec_q50", "dt_spec_q84", "dt_spec_q16_se",
         "dt_spec_q50_se", "dt_spec_q84_se", "rate_spec_rel", "rate_spec_rel_se", "rate_spec_before_peak_rel",
         "rate_spec_before_peak_rel_se"]


def test_the_columns_added_with_the_spectroscopic_before_peak_rate_follow_the_columns_the_table_had(reduced):
    recorded = json.loads((Path(__file__).parent / "data" / "table_6d29f97.json").read_text())["columns"]
    assert COLUMNS == recorded + ADDED
    assert list(build_table(load_samples(reduced), SLICES, seed=1).columns) == COLUMNS
