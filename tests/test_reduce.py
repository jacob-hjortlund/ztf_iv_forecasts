import json
import logging

import nested_pandas as npd
import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq
import pytest
from lightcurvelynx.models.caustics_lens_system import CausticsStrongLensSystem

from ztf_iv_forecasts import reduce as rd
from ztf_iv_forecasts.reduced_io import FAILURE_GATE, failed_share
from ztf_iv_forecasts.simulate import run
from ztf_iv_forecasts.weights import rate_weight


def test_dense_light_curve_aligns_filters_on_nights():
    mjd = np.array([60010.30, 60010.32, 60011.30, 60011.34, 60012.32])
    night0, flux = rd.dense_light_curve(mjd, np.array(["g", "r", "g", "i", "r"]), np.array([1.0, 2.0, 3.0, 4.0, 5.0]))
    assert night0 == 60010 and flux.shape == (3, 3) and flux.dtype == np.float32
    want = np.array([[1.0, 2.0, np.nan], [3.0, np.nan, 4.0], [np.nan, 5.0, np.nan]])
    np.testing.assert_array_equal(flux, want.astype(np.float32))


def test_peak_time_is_refined_between_nights():
    nights = np.arange(40.0)
    flux = np.full((40, 3), np.nan, dtype=np.float32)
    flux[:, 1] = 1000.0 - 2.0 * (nights + 0.32 - 20.75) ** 2      # r peaks at night 20.75 after night0
    flux[:, 0] = 100.0
    assert rd.peak_time(60000, flux) == pytest.approx(60020.75, abs=0.01)
    assert np.isnan(rd.peak_time(60000, np.zeros((5, 3), dtype=np.float32)))


def test_peak_mags_and_the_faint_cut():
    flux = np.zeros((4, 3), dtype=np.float32)
    flux[2, 0] = 10 ** (-0.4 * (21.0 - 31.4))
    mags = rd.peak_mags(flux)
    assert mags[0] == pytest.approx(21.0, abs=1e-3) and np.isinf(mags[1]) and np.isinf(mags[2])
    deepest_g = 20.88 + 1.25 * np.log10(4)
    assert rd.is_kept(np.array([deepest_g + 1.49, np.inf, np.inf]))
    assert not rd.is_kept(np.array([deepest_g + 1.51, np.inf, np.inf]))
    assert not rd.is_kept(np.array([np.inf, np.inf, np.inf]))


@pytest.mark.slow
def test_a_run_reduces_to_one_row_per_system(tmp_path):
    run("Ia", 6, 5, tmp_path, num_jobs=2, batch_size=3, z_max=0.6, mu_bounded=False)   # every system multiply imaged
    df = rd.load_reduced([rd.reduce_run(tmp_path, "Ia", 5)])
    assert len(df) == 6 and df["sample_id"].tolist() == list(range(6))
    assert (df["sn_class"] == "Ia").all() and (df["seed"] == 5).all()
    assert np.all(df["weight"] >= 0) and np.all(np.isfinite(df["weight_sis"])) and (df["template_index"] == -1).all()
    for _, row in df.iterrows():
        if row["kept"]:
            n = len(row["flux_g"])
            assert n == len(row["flux_r"]) == len(row["flux_i"]) > 50 and row["night0"] > 60000
            assert row["night0"] <= row["t_peak"] <= row["night0"] + n
        else:
            assert len(row["flux_g"]) == 0 and row["night0"] == -1
        assert isinstance(row["window_truncated"], (bool, np.bool_))
        for name in ("image_mu", "image_delay", "image_x", "image_y"):
            assert len(row[name]) == row["num_images"] >= 2 and np.all(np.isfinite(row[name]))
        assert row["image_delay"][0] == 0.0 and row["image_mu"].sum() == pytest.approx(row["mu_total"])


@pytest.mark.slow
def test_a_failed_system_goes_through_the_whole_chain(tmp_path, monkeypatch):
    original, calls = CausticsStrongLensSystem._solve_system, {"n": 0}

    def flaky(self, lens, values, rng, device, system_index):
        calls["n"] += 1
        if calls["n"] == 2:
            raise ValueError("a solver failure")
        return original(self, lens, values, rng, device, system_index)

    monkeypatch.setattr(CausticsStrongLensSystem, "_solve_system", flaky)
    run("Ia", 3, 2, tmp_path, num_jobs=1, z_max=0.8, mu_bounded=False)
    df = rd.load_reduced([rd.reduce_run(tmp_path, "Ia", 2)])
    assert len(df) == 3 and df["failed"].tolist() == [False, True, False]
    failed = df.iloc[1]
    assert failed["weight"] == 0.0 and not failed["kept"] and failed["num_images"] == 0
    for name in ("flux_g", "flux_r", "flux_i", "image_mu", "image_delay", "image_x", "image_y"):
        assert len(failed[name]) == 0
    assert (df.loc[[0, 2], "num_images"] >= 2).all()


SETTINGS = {"sn_class": "Ia", "z_min": 0.01, "z_max": 2.0, "tilt_sigma": True}


def _system(*, failed, area, num_images, delays, peak_flux):
    """Parameters and a nightly g, r, i light curve (MJD 60250-60450) peaking at t0 = 60300."""
    params = {"source_z.redshift": 0.5, "lens_z.lens_redshift": 0.2, "sigma.sigma_vd": 250.0,
              "einstein_radius.Rein": 1.0, "axis_ratio.q": 0.7, "shear.gamma": 0.03,
              "system.num_images": num_images, "system.macro_magnifications": np.array([2.0, 0.5, 0.0, 0.0, 0.0]) * (num_images > 0),
              "system.time_delays": np.array(delays), "system.area": area, "system.failed": failed,
              "system.n_draws": 0 if failed else 3, "system.mc_area": np.nan, "system.mu_min": None,
              "sky.ra": 150.0, "sky.dec": 20.0, "mw_ebv.ebv": 0.02, "explosion.t0": 60300.0,
              "stretch.x1": 0.1, "colour.c": 0.0,
              "system.image_x": np.where(np.arange(5) < num_images, [0.9, -0.4, 0.0, 0.0, 0.0], np.nan),
              "system.image_y": np.where(np.arange(5) < num_images, [0.1, -0.3, 0.0, 0.0, 0.0], np.nan)}
    nights = np.arange(60250.0, 60450.0)
    shape = np.clip(1.0 - np.abs(nights - 60300.0) / 30.0, 0.0, None) * peak_flux
    mjd = np.concatenate([nights + 0.30, nights + 0.32, nights + 0.34])
    return params, mjd, np.repeat(["g", "r", "i"], len(nights)), np.tile(shape, 3)


def test_a_failed_system_keeps_a_row_but_no_weight_or_flux():
    row = rd.reduce_row(*_system(failed=True, area=np.nan, num_images=0, delays=[np.nan] * 5, peak_flux=0.0), SETTINGS)
    assert row["failed"] and not row["kept"] and row["weight"] == 0.0 and np.isfinite(row["weight_sis"])
    assert row["mu_total"] == 0.0 and row["max_delay"] == 0.0 and len(row["flux_g"]) == 0
    assert row["n_draws"] == 0 and np.isnan(row["mu_min"]) and np.isnan(row["area_contour_arcsec2"])
    assert np.isnan(row["t_peak"]) and not row["window_truncated"]
    assert all(len(row[name]) == 0 for name in ("image_mu", "image_delay", "image_x", "image_y"))


def test_a_late_image_marks_the_window_as_truncated():
    late = rd.reduce_row(*_system(failed=False, area=1.0, num_images=2, delays=[0.0, 400.0, np.nan, np.nan, np.nan],
                                  peak_flux=1e6), SETTINGS)
    near = rd.reduce_row(*_system(failed=False, area=1.0, num_images=2, delays=[0.0, 20.0, np.nan, np.nan, np.nan],
                                  peak_flux=1e6), SETTINGS)
    assert late["window_truncated"] and not near["window_truncated"]
    assert late["kept"] and late["weight"] > 0.0 and late["mu_total"] == 2.5 and late["max_delay"] == 400.0
    assert late["night0"] == 60250 and len(late["flux_r"]) == 200
    assert late["t_peak"] == pytest.approx(60300.3, abs=0.05)
    assert late["template_index"] == -1 and late["x1"] == 0.1 and np.isnan(late["host_av"])
    np.testing.assert_array_equal(late["image_mu"], [2.0, 0.5])
    np.testing.assert_array_equal(late["image_delay"], [0.0, 400.0])
    np.testing.assert_array_equal(late["image_x"], [0.9, -0.4])
    np.testing.assert_array_equal(late["image_y"], [0.1, -0.3])


NEAR = [0.0, 20.0, np.nan, np.nan, np.nan]


def test_core_collapse_parameters_are_read_when_present():
    params, mjd, filters, flux = _system(failed=False, area=1.0, num_images=2, delays=NEAR, peak_flux=1e6)
    del params["stretch.x1"], params["colour.c"]
    params |= {"template.template_index": 7, "host_av.av": 0.4, "mag_shift.mag_shift": -0.2}
    row = rd.reduce_row(params, mjd, filters, flux, SETTINGS | {"sn_class": "II"})
    assert row["sn_class"] == "II" and row["weight"] > 0.0
    assert row["template_index"] == 7 and row["host_av"] == 0.4 and row["mag_shift"] == -0.2
    assert np.isnan(row["x1"]) and np.isnan(row["c"])


def test_a_caustic_mode_row_is_weighted_by_the_caustic_area():
    row = rd.reduce_row(*_system(failed=False, area=1.3, num_images=2, delays=NEAR, peak_flux=1e6), SETTINGS)
    assert row["area_arcsec2"] == row["area_contour_arcsec2"] == 1.3 and np.isnan(row["mu_min"]) and row["n_draws"] == 3
    assert row["weight"] == pytest.approx(rate_weight("Ia", 0.5, 250.0, 1.3, z_min=0.01, z_max=2.0, tilted=True))


def test_a_row_drawn_in_a_magnification_region_is_weighted_by_its_monte_carlo_area():
    params, mjd, filters, flux = _system(failed=False, area=0.06, num_images=2, delays=NEAR, peak_flux=1e6)
    params |= {"system.mu_min": 12.5, "system.mc_area": 0.05, "system.n_draws": 17}
    row = rd.reduce_row(params, mjd, filters, flux, SETTINGS)
    assert (row["mu_min"], row["area_arcsec2"], row["area_contour_arcsec2"], row["n_draws"]) == (12.5, 0.05, 0.06, 17)
    assert row["weight"] == pytest.approx(rate_weight("Ia", 0.5, 250.0, 0.05, z_min=0.01, z_max=2.0, tilted=True))
    assert row["kept"]


@pytest.mark.parametrize("mc_area", [np.nan, 0.0, -0.01, np.inf])
def test_a_solved_region_row_without_a_usable_monte_carlo_area_is_an_error(mc_area):
    params, mjd, filters, flux = _system(failed=False, area=0.06, num_images=2, delays=NEAR, peak_flux=1e6)
    params |= {"system.mu_min": 12.5, "system.mc_area": mc_area}
    with pytest.raises(ValueError, match=r"Ia seed 4 sample 17: .*mu_min = 12\.5.*Monte Carlo area"):
        rd.reduce_row(params, mjd, filters, flux, SETTINGS | {"seed": 4}, sample_id=17)


def test_a_failed_row_of_a_bounded_run_reduces_as_a_failed_row():
    params, mjd, filters, flux = _system(**FAILED)
    params |= {"system.mu_min": 12.5}                       # the bound was set; the solve failed: no mc_area
    row = rd.reduce_row(params, mjd, filters, flux, SETTINGS)
    assert row["failed"] and row["weight"] == 0.0 and np.isfinite(row["weight_sis"]) and row["weight_sis"] > 0.0
    assert not row["kept"] and row["mu_min"] == 12.5 and row["n_draws"] == 0 and np.isnan(row["area_arcsec2"])


def test_a_singly_imaged_row_keeps_its_weight_but_is_never_kept():
    one = [0.0, np.nan, np.nan, np.nan, np.nan]
    params, mjd, filters, flux = _system(failed=False, area=0.06, num_images=1, delays=one, peak_flux=1e7)
    params |= {"system.mu_min": 12.5, "system.mc_area": 0.05, "system.macro_magnifications": np.array([14.0, 0, 0, 0, 0])}
    row = rd.reduce_row(params, mjd, filters, flux, SETTINGS)
    assert row["num_images"] == 1 and row["peak_mag_r"] < 20.0             # far brighter than any depth
    assert not row["kept"] and row["night0"] == -1 and len(row["flux_r"]) == 0
    assert row["weight"] == pytest.approx(rate_weight("Ia", 0.5, 250.0, 0.05, z_min=0.01, z_max=2.0, tilted=True))


FAILED = {"failed": True, "area": np.nan, "num_images": 0, "delays": [np.nan] * 5, "peak_flux": 0.0}
SOLVED = {"failed": False, "area": 1.0, "num_images": 2, "delays": NEAR, "peak_flux": 1e6}


def _write_run(run_dir, seed, parts, *, failed=(), settings=SETTINGS):
    """A small simulation output for one run: one file per list of source redshifts in ``parts``; the
    systems whose positions in the run are in ``failed`` are failed systems. ``settings`` go into the
    run's metadata."""
    stem = f"Ia_seed{seed}"
    names = [f"{stem}.parquet"] if len(parts) == 1 else [f"{stem}_part{i}.parquet" for i in range(len(parts))]
    position = 0
    for name, redshifts in zip(names, parts):
        rows, curves = [], []
        for i, z in enumerate(redshifts):
            params, mjd, filters, flux = _system(**(FAILED if position in failed else SOLVED))
            position += 1
            rows.append(params | {"source_z.redshift": z})
            curves.append(pd.DataFrame({"mjd": mjd, "filter": filters, "flux_perfect": flux}, index=[i] * len(mjd)))
        # A pyarrow struct column, as lightcurvelynx writes it, so that a NaN parameter stays NaN.
        params = pa.array(rows)
        frame = npd.NestedFrame({"params": pd.Series(params, dtype=pd.ArrowDtype(params.type))})
        frame = frame.join_nested(pd.concat(curves), "lightcurve")
        frame.to_parquet(run_dir / name)
    (run_dir / f"{stem}_meta.json").write_text(json.dumps(settings | {"seed": seed, "num_samples": position}))


def test_the_command_reduces_one_run_and_deletes_only_its_parts(tmp_path):
    _write_run(tmp_path, 1, [[0.1, 0.2], [0.3]])
    _write_run(tmp_path, 10, [[0.4]])
    rd.main(["--run-dir", str(tmp_path), "--sn-class", "Ia", "--seed", "1", "--delete-parts"])
    reduced = tmp_path / "Ia_seed1_reduced.parquet"
    assert sorted(p.name for p in tmp_path.iterdir()) == sorted(
        ["Ia_seed1_meta.json", reduced.name, "Ia_seed10.parquet", "Ia_seed10_meta.json"])
    schema = pq.read_schema(reduced)
    assert all(schema.field(f"flux_{f}").type == pa.list_(pa.float32()) for f in "gri")
    assert all(schema.field(name).type == pa.list_(pa.float64())
               for name in ("image_mu", "image_delay", "image_x", "image_y"))
    df = rd.load_reduced([reduced])
    assert df["sample_id"].tolist() == [0, 1, 2] and df["z_source"].tolist() == [0.1, 0.2, 0.3]
    assert df["kept"].all() and all(len(f) == 200 for f in df["flux_i"])
    before = reduced.stat().st_mtime_ns                    # the parts are gone; the complete table stays
    assert rd.reduce_run(tmp_path, "Ia", 1) == reduced and reduced.stat().st_mtime_ns == before


def test_the_table_records_its_reduction(tmp_path):
    _write_run(tmp_path, 1, [[0.1, 0.2]])
    reduced = rd.reduce_run(tmp_path, "Ia", 1, faint_margin_mag=1.2)
    meta = {key.decode(): json.loads(value) for key, value in pq.read_schema(reduced).metadata.items()}
    assert meta["faint_margin"] == 1.2 and meta["num_samples"] == 2
    assert isinstance(meta["reduce_commit"], str) and len(meta["reduce_commit"]) == 40
    assert meta["lf_model"] == "vincenzi21"            # a run's metadata without the key: the only model then
    assert meta["sampling"] == "caustic" and "mu_cap" not in meta
    assert len(rd.load_reduced([reduced])) == 2
    schema = pq.read_schema(reduced)
    assert schema.field("mu_min").type == schema.field("area_contour_arcsec2").type == pa.float64()
    assert schema.field("n_draws").type == pa.int64()


def test_the_table_of_a_bounded_run_records_its_bound(tmp_path):
    bound = {"mu_cap": 30.0, "mu_margin_mag": 1.5, "mu_floor": 3.0, "m_cut": -20.5,
             "deepest_depth": {"g": 21.6, "r": 21.4, "i": 21.3}}
    _write_run(tmp_path, 1, [[0.1, 0.2]], settings=SETTINGS | {"sampling": "mu_bounded"} | bound)
    meta = {key.decode(): json.loads(value) for key, value in pq.read_schema(rd.reduce_run(tmp_path, "Ia", 1)).metadata.items()}
    assert meta["sampling"] == "mu_bounded" and {key: meta[key] for key in bound} == bound
    _write_run(tmp_path, 2, [[0.1]], settings=SETTINGS | {"sampling": "mu_bounded"} | bound | {"mu_margin_mag": 0.75})
    assert json.loads(pq.read_schema(rd.reduce_run(tmp_path, "Ia", 2)).metadata[b"mu_margin_mag"]) == 0.75


def test_the_table_records_the_reddening_recalibration_of_its_run(tmp_path):
    _write_run(tmp_path, 1, [[0.1]], settings=SETTINGS | {"sfd_recalibration": 0.86})
    _write_run(tmp_path, 2, [[0.1]])                     # a run's metadata from before the recalibration
    recorded = [json.loads(pq.read_schema(rd.reduce_run(tmp_path, "Ia", seed)).metadata[b"sfd_recalibration"])
                for seed in (1, 2)]
    assert recorded == [0.86, 1.0]


def test_the_table_records_the_luminosity_function_model_of_its_run(tmp_path):
    _write_run(tmp_path, 1, [[0.1, 0.2]], settings=SETTINGS | {"lf_model": "goldstein19"})
    reduced = rd.reduce_run(tmp_path, "Ia", 1)
    assert json.loads(pq.read_schema(reduced).metadata[b"lf_model"]) == "goldstein19"


def test_a_run_with_a_missing_part_raises_and_keeps_the_earlier_table(tmp_path):
    _write_run(tmp_path, 1, [[0.1], [0.2]])                # an earlier version of the run, completely reduced
    reduced = rd.reduce_run(tmp_path, "Ia", 1)
    earlier = reduced.read_bytes()
    _write_run(tmp_path, 1, [[0.1, 0.2], [0.3]])           # the run as it is now, with 3 systems ...
    (tmp_path / "Ia_seed1_part1.parquet").unlink()         # ... and its second part lost
    with pytest.raises(RuntimeError, match=r"\b2 rows.*num_samples = 3"):
        rd.reduce_run(tmp_path, "Ia", 1, delete_parts=True)
    assert reduced.read_bytes() == earlier
    assert (tmp_path / "Ia_seed1_part0.parquet").exists()
    assert not (tmp_path / "Ia_seed1_reduced.parquet.partial").exists()


def test_a_complete_table_is_not_reduced_again_and_its_leftover_parts_go(tmp_path):
    _write_run(tmp_path, 1, [[0.1, 0.2], [0.3]])
    reduced = rd.reduce_run(tmp_path, "Ia", 1)
    before = (reduced.read_bytes(), reduced.stat().st_mtime_ns)
    (tmp_path / "Ia_seed1_part0.parquet").unlink()         # a job killed while deleting the parts
    assert rd.reduce_run(tmp_path, "Ia", 1, delete_parts=True) == reduced
    assert (reduced.read_bytes(), reduced.stat().st_mtime_ns) == before
    assert sorted(p.name for p in tmp_path.iterdir()) == ["Ia_seed1_meta.json", "Ia_seed1_reduced.parquet"]


def test_the_failed_share_is_the_share_of_weight_sis_on_failed_systems():
    assert FAILURE_GATE == 0.01
    assert failed_share(np.array([False, True, False, False]), np.array([3.0, 1.0, 2.0, 2.0])) == pytest.approx(1 / 8)
    assert failed_share(np.array([False, False]), np.array([3.0, 1.0])) == 0.0


def test_the_command_exits_with_status_3_above_the_failure_gate(tmp_path, caplog, capsys):
    caplog.set_level(logging.INFO, logger="ztf_iv_forecasts.reduce")
    _write_run(tmp_path, 1, [[0.1, 0.2], [0.3]], failed={1})
    with pytest.raises(SystemExit) as exit_:
        rd.main(["--run-dir", str(tmp_path), "--sn-class", "Ia", "--seed", "1", "--delete-parts"])
    assert exit_.value.code == 3
    assert sorted(p.name for p in tmp_path.iterdir()) == ["Ia_seed1_meta.json", "Ia_seed1_reduced.parquet"]
    df = rd.load_reduced([tmp_path / "Ia_seed1_reduced.parquet"])
    share = failed_share(df["failed"].to_numpy(), df["weight_sis"].to_numpy())
    assert df["failed"].tolist() == [False, True, False] and share > FAILURE_GATE
    assert f"1 of 3 systems failed, carrying {share:.4g} of the summed weight_sis" in caplog.text
    assert "failure gate" in capsys.readouterr().err


@pytest.mark.slow
def test_a_bounded_run_draws_each_system_in_its_region_and_weights_it_by_the_area_it_was_drawn_from(tmp_path):
    run("Ia", 10, 3, tmp_path, num_jobs=1, mu_bounded=True, mu_margin_mag=1.5)   # the margin the case was built with
    params = {int(i): row["params"] for i, (_, row) in enumerate(npd.read_parquet(tmp_path / "Ia_seed3.parquet").iterrows())}
    df = rd.load_reduced([rd.reduce_run(tmp_path, "Ia", 3)])
    settings = {"z_min": 0.01, "z_max": 2.0, "tilted": True}
    region = np.isfinite(df["mu_min"].to_numpy())
    assert 0 < region.sum() < len(df) and not df["failed"].any()           # both modes, no failure
    for i, row in df.iterrows():
        p = params[i]
        assert row["area_contour_arcsec2"] == p["system.area"] and row["n_draws"] == p["system.n_draws"] >= 1
        if region[i]:
            assert p["system.mu_min"] == row["mu_min"] and 3.0 <= row["mu_min"] <= 30.0
            assert row["image_mu"].sum() >= 0.98 * row["mu_min"]
            assert np.isfinite(p["system.mc_area"]) and row["area_arcsec2"] == p["system.mc_area"] > 0.0
        else:
            assert row["area_arcsec2"] == p["system.area"] and np.isnan(p["system.mc_area"])
        want = rate_weight("Ia", row["z_source"], row["sigma_vd"], row["area_arcsec2"], **settings)
        assert row["weight"] == pytest.approx(float(want), rel=1e-12)
        if row["num_images"] < 2:
            assert not row["kept"]
