import json

import numpy as np
import pandas as pd
import pyarrow.parquet as pq
import pytest

from ztf_iv_forecasts.noise import mag_to_flux
from ztf_iv_forecasts.rates import ReducedSample, evaluate_strategy
from ztf_iv_forecasts.report import build_table, load_samples, main
from ztf_iv_forecasts.strategies import Strategy, named_slices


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
    assert nightly.loc["all", "n_total"] == 7 and np.isnan(nightly.loc["all", "ess"])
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
    # One kept system per class, so each class's lead-time error is 0. The two systems peak ten days
    # apart: given the same bootstrap label (both are system 0 of their class) the sum's error would be
    # 0 too.
    samples = {"Ia": _one_bright_system_of_two("Ia", 60310.0), "IIn": _one_bright_system_of_two("IIn", 60320.0)}
    table = build_table(samples, {"test": SLICES["test"][:1]}, seed=1).set_index("sn_class")
    assert table.loc["Ia", "dt_q50_se"] == 0.0 and table.loc["IIn", "dt_q50_se"] == 0.0
    assert table.loc["all", "dt_q50_se"] > 0.0
    ia, iin, both = (table.loc[c] for c in ("Ia", "IIn", "all"))
    assert ia["rate_se"] > 0.0 and iin["rate_se"] > 0.0
    assert both["rate_se"] == pytest.approx(np.hypot(ia["rate_se"], iin["rate_se"]))
    assert both["rate"] == pytest.approx(ia["rate"] + iin["rate"])


def test_the_sum_over_classes_resamples_a_system_with_all_its_realisations():
    # Every seventh night: the system's lead time depends on its phase, which each realisation draws anew.
    # Its realisations resampled as one system, the error of the sum is 0, as is the class's.
    weekly = Strategy((7, 7, 7), (1, 1, 1), False)
    table = build_table({"Ia": _one_bright_system_of_two("Ia", 60310.0)}, {"test": [weekly]}, seed=1,
                        n_realisations=12).set_index("sn_class")
    assert table.loc["all", "dt_q16"] < table.loc["all", "dt_q84"]
    assert table.loc["Ia", "dt_q50_se"] == 0.0 and table.loc["all", "dt_q50_se"] == 0.0


def test_each_class_row_is_evaluate_strategy_with_its_documented_generator(reduced):
    samples = load_samples(reduced)
    table = build_table(samples, SLICES, seed=5)
    strategy = SLICES["test"][1]
    # The second distinct strategy's generator, and its child for Ia, the second class by name.
    child = np.random.SeedSequence(5).spawn(2)[1].spawn(len(samples) + 1)[1]
    expected = evaluate_strategy(samples["Ia"], strategy, np.random.default_rng(child))
    row = table[(table["label"] == strategy.label()) & (table["sn_class"] == "Ia")].iloc[0]
    cols = ["rate", "rate_before_peak", "dt_q16", "dt_q50", "dt_q84", "dt_q16_se", "dt_q50_se", "dt_q84_se"]
    np.testing.assert_array_equal(row[cols].to_numpy(dtype=float), [getattr(expected, c) for c in cols])


def test_the_table_keeps_cadence_and_exposures_and_drops_the_lead_time_arrays(reduced):
    table = build_table(load_samples(reduced), {"test": SLICES["test"][1:]}, seed=1)
    assert {"dt_values", "dt_weights", "dt_groups"}.isdisjoint(table.columns)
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
