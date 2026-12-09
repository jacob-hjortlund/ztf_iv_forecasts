import json

import nested_pandas as npd
import numpy as np
import pytest

from ztf_iv_forecasts.simulate import main, run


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
