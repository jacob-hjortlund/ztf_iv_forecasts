import json
import re
import subprocess

import nested_pandas as npd
import numpy as np
import pytest

from ztf_iv_forecasts import simulate
from ztf_iv_forecasts.simulate import git_head, main, part_files, run, run_files, run_metadata, run_rng


def _params(paths, key):
    return np.concatenate([[row["params"][key] for _, row in npd.read_parquet(p).iterrows()] for p in sorted(paths)])


def test_the_random_stream_depends_on_the_class_and_the_seed():
    def draws(sn_class, seed):
        return run_rng(sn_class, seed).random(5)

    assert np.array_equal(draws("II", 3), draws("II", 3))
    assert not np.array_equal(draws("II", 3), draws("IIb", 3))
    assert not np.array_equal(draws("II", 3), draws("II", 4))


def _is_commit(value):
    return isinstance(value, str) and re.fullmatch(r"[0-9a-f]{40}", value) is not None


def test_the_metadata_records_what_regenerates_a_run():
    settings = {"sn_class": "IIb", "z_min": 0.01, "z_max": 2.0}
    meta = run_metadata(settings, num_samples=20000, seed=7, num_jobs=64, batch_size=1000)
    assert {k: meta[k] for k in settings} == settings
    assert (meta["num_samples"], meta["seed"], meta["batch_size"], meta["num_jobs"]) == (20000, 7, 1000, 64)
    assert meta["effective_batch_size"] == 313                        # ceil(20000 / 64) < 1000
    assert run_metadata(settings, num_samples=4, seed=7, num_jobs=2, batch_size=1)["effective_batch_size"] == 1
    assert meta["class_index"] == 2 and "SN_CLASSES.index(sn_class)" in meta["rng_scheme"]
    assert "lightcurvelynx_version" in meta and "caustics_version" in meta
    # On this machine all three are git checkouts.
    assert _is_commit(meta["commit"]) and _is_commit(meta["lightcurvelynx_commit"]) and _is_commit(meta["caustics_commit"])
    assert isinstance(meta["dirty"], bool)
    assert set(meta["versions"]) == {"numpy", "scipy", "astropy", "sncosmo", "torch"}
    assert meta["versions"]["numpy"] == np.__version__
    assert meta["sfd_recalibration"] == 0.86                          # E(B-V) = 0.86 x the SFD map value
    json.dumps(meta)                                                 # every value is plain JSON


def test_a_package_that_its_repository_does_not_track_has_no_commit(tmp_path):
    assert git_head(tmp_path) is None                                 # not a git checkout
    git = ["git", "-c", "user.name=t", "-c", "user.email=t@t", "-C", str(tmp_path)]
    subprocess.run([*git, "init", "-q"], check=True)
    (tmp_path / "README").write_text("x")
    subprocess.run([*git, "add", "README"], check=True)
    subprocess.run([*git, "commit", "-q", "-m", "init"], check=True)
    package = tmp_path / "site-packages" / "lib"
    package.mkdir(parents=True)
    (package / "__init__.py").write_text("")
    assert git_head(package) is None                                  # inside a checkout, but not its package
    subprocess.run([*git, "add", "."], check=True)
    subprocess.run([*git, "commit", "-q", "-m", "add lib"], check=True)
    assert _is_commit(git_head(package))


def test_a_run_uses_the_class_stream_and_writes_its_metadata_last(tmp_path, monkeypatch):
    seen, events = {}, []

    def fake_simulate(model, num_samples, survey, **kwargs):
        seen.update(kwargs)
        events.append("simulate")
        assert not (tmp_path / "Ia_seed4_meta.json").exists()
        kwargs["output_file_path"].write_text("x")
        return kwargs["output_file_path"]

    def recorded_metadata(*args, **kwargs):
        events.append("metadata")                                     # the code's state is read before the run
        return run_metadata(*args, **kwargs)

    monkeypatch.setattr(simulate, "simulate_lightcurves", fake_simulate)
    monkeypatch.setattr(simulate, "run_metadata", recorded_metadata)
    monkeypatch.delenv("PYTHONPATH", raising=False)                  # run() sets it for the workers
    paths = run("Ia", 10, 4, tmp_path, num_jobs=3, batch_size=2, z_max=0.8)
    assert paths == [tmp_path / "Ia_seed4.parquet"]
    assert seen["rng"].bit_generator.state == run_rng("Ia", 4).bit_generator.state
    assert events == ["metadata", "simulate"]
    meta = json.loads((tmp_path / "Ia_seed4_meta.json").read_text())
    assert (meta["num_jobs"], meta["batch_size"], meta["effective_batch_size"], meta["class_index"]) == (3, 2, 2, 0)


@pytest.mark.parametrize("bad", [{"num_samples": 0}, {"batch_size": 0}, {"num_jobs": 0}, {"z_max": 2.5},
                                 {"sn_class": "Ibn"}, {"seed": -1}])
def test_a_bad_call_leaves_earlier_output_alone(tmp_path, bad):
    args = {"sn_class": "Ia", "num_samples": 2, "seed": 1, "batch_size": 1000, "num_jobs": 1, "z_max": 0.8} | bad
    stem = f"{args['sn_class']}_seed{args['seed']}"
    names = [f"{stem}.parquet", f"{stem}_meta.json", f"{stem}_reduced.parquet"]
    for name in names:
        (tmp_path / name).write_text("x")
    with pytest.raises(ValueError):
        run(args.pop("sn_class"), args.pop("num_samples"), args.pop("seed"), tmp_path, overwrite=True, **args)
    assert sorted(p.name for p in tmp_path.iterdir()) == sorted(names)
    with pytest.raises(ValueError):
        run("Ia", 0, 1, tmp_path / "new")
    assert not (tmp_path / "new").exists()


def test_missing_dust_maps_stop_a_run_before_any_other_work(tmp_path, monkeypatch):
    monkeypatch.setenv("ZTF_IV_DUSTMAPS_DIR", str(tmp_path / "maps"))
    with pytest.raises(FileNotFoundError, match="ZTF_IV_DUSTMAPS_DIR"):
        run("Ibn", 0, 1, tmp_path / "out")                            # the bad arguments are not reached
    assert not (tmp_path / "out").exists()


@pytest.mark.slow
def test_a_parallel_run_writes_parts_and_metadata(tmp_path):
    paths = run("Ia", 4, 7, tmp_path, num_jobs=2, batch_size=2, z_max=0.8)
    assert len(paths) == 2 and all(p.exists() for p in paths)
    assert sum(len(npd.read_parquet(p)) for p in paths) == 4
    meta = json.loads((tmp_path / "Ia_seed7_meta.json").read_text())
    assert meta["sn_class"] == "Ia" and meta["num_samples"] == 4 and meta["seed"] == 7
    assert meta["z_max"] == 0.8 and meta["tilt_sigma"] is True and "lightcurvelynx_version" in meta
    assert meta["num_jobs"] == 2 and meta["effective_batch_size"] == 2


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
