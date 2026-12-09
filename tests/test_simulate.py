import json

import nested_pandas as npd
import numpy as np
import pytest

from ztf_iv_forecasts.simulate import main, part_files, run, run_files


def _params(paths, key):
    return np.concatenate([[row["params"][key] for _, row in npd.read_parquet(p).iterrows()] for p in sorted(paths)])


@pytest.mark.slow
def test_a_parallel_run_writes_parts_and_metadata(tmp_path):
    paths = run("Ia", 4, 7, tmp_path, num_jobs=2, batch_size=2, z_max=0.8)
    assert len(paths) == 2 and all(p.exists() for p in paths)
    assert sum(len(npd.read_parquet(p)) for p in paths) == 4
    meta = json.loads((tmp_path / "Ia_seed7_meta.json").read_text())
    assert meta["sn_class"] == "Ia" and meta["num_samples"] == 4 and meta["seed"] == 7
    assert meta["z_max"] == 0.8 and meta["tilt_sigma"] is True and "lightcurvelynx_version" in meta


@pytest.mark.slow
def test_runs_are_reproducible_and_seeds_differ(tmp_path):
    a = _params(run("Ia", 2, 11, tmp_path / "a", z_max=0.8), "system.area")
    b = _params(run("Ia", 2, 11, tmp_path / "b", z_max=0.8), "system.area")
    c = _params(run("Ia", 2, 12, tmp_path / "c", z_max=0.8), "system.area")
    assert np.array_equal(a, b) and not np.array_equal(a, c)


@pytest.mark.slow
def test_existing_output_is_not_overwritten_silently(tmp_path):
    run("Ia", 1, 3, tmp_path, z_max=0.8)
    with pytest.raises(FileExistsError):
        run("Ia", 1, 3, tmp_path, z_max=0.8)
    assert len(run("Ia", 1, 3, tmp_path, z_max=0.8, overwrite=True)) == 1


def test_the_command_line_rejects_an_unknown_class(tmp_path):
    with pytest.raises(SystemExit):
        main(["--sn-class", "Ibn", "--num-samples", "1", "--seed", "1", "--out", str(tmp_path)])


def test_a_runs_files_are_matched_by_exact_name(tmp_path):
    own = ["Ia_seed1.parquet", "Ia_seed1_part0.parquet", "Ia_seed1_part9.parquet", "Ia_seed1_part10.parquet"]
    extra = ["Ia_seed1_meta.json", "Ia_seed1_reduced.parquet"]
    others = ["Ia_seed10.parquet", "Ia_seed11_part0.parquet", "Ia_seed10_meta.json", "IIn_seed1.parquet",
              "Ia_seed1_notes.txt", "Ia_seed1_part.parquet", "Ia_seed1_partx.parquet"]
    for name in own + extra + others:
        (tmp_path / name).write_text("x")
    (tmp_path / "Ia_seed1_part3.parquet").mkdir()
    assert [p.name for p in part_files(tmp_path, "Ia", 1)] == own
    assert sorted(p.name for p in run_files(tmp_path, "Ia", 1)) == sorted(own + extra)
    assert part_files(tmp_path / "missing", "Ia", 1) == [] and run_files(tmp_path / "missing", "Ia", 1) == []
    assert [p.name for p in part_files(tmp_path, "Ic-BL", 1)] == []


@pytest.mark.slow
def test_overwriting_one_seed_leaves_other_seeds_alone(tmp_path):
    run("Ia", 1, 10, tmp_path, z_max=0.8)
    before = {p.name: p.stat().st_mtime_ns for p in tmp_path.iterdir()}
    run("Ia", 1, 1, tmp_path, z_max=0.8)                    # seed 10's files must not block seed 1
    run("Ia", 1, 1, tmp_path, z_max=0.8, overwrite=True)    # nor be deleted by it
    assert {name: (tmp_path / name).stat().st_mtime_ns for name in before} == before
