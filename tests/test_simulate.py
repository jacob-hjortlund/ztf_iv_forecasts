import json
import os
import re
import subprocess
from pathlib import Path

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
                                 {"sn_class": "Ibn"}, {"seed": -1}, {"lf_model": "goldstein"},
                                 {"mu_bounded": True, "mu_margin_mag": 0.3},
                                 {"mu_bounded": False, "mu_margin_mag": 1.0}])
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
    paths = run("Ia", 4, 7, tmp_path, num_jobs=2, batch_size=2, z_max=0.8, mu_bounded=False)
    assert len(paths) == 2 and all(p.exists() for p in paths)
    assert sum(len(npd.read_parquet(p)) for p in paths) == 4
    meta = json.loads((tmp_path / "Ia_seed7_meta.json").read_text())
    assert meta["sn_class"] == "Ia" and meta["num_samples"] == 4 and meta["seed"] == 7
    assert meta["z_max"] == 0.8 and meta["tilt_sigma"] is True and "lightcurvelynx_version" in meta
    assert meta["num_jobs"] == 2 and meta["effective_batch_size"] == 2


@pytest.mark.slow
def test_runs_are_reproducible_and_seeds_differ(tmp_path):
    a = _params(run("Ia", 2, 11, tmp_path / "a", z_max=0.8, mu_bounded=False), "system.area")
    b = _params(run("Ia", 2, 11, tmp_path / "b", z_max=0.8, mu_bounded=False), "system.area")
    c = _params(run("Ia", 2, 12, tmp_path / "c", z_max=0.8, mu_bounded=False), "system.area")
    assert np.array_equal(a, b) and not np.array_equal(a, c)


@pytest.mark.slow
def test_existing_output_is_not_overwritten_silently(tmp_path):
    run("Ia", 1, 3, tmp_path, z_max=0.8, mu_bounded=False)
    with pytest.raises(FileExistsError):
        run("Ia", 1, 3, tmp_path, z_max=0.8, mu_bounded=False)
    assert len(run("Ia", 1, 3, tmp_path, z_max=0.8, mu_bounded=False, overwrite=True)) == 1


def test_the_command_line_rejects_an_unknown_class(tmp_path):
    with pytest.raises(SystemExit):
        main(["--sn-class", "Ibn", "--num-samples", "1", "--seed", "1", "--out", str(tmp_path)])
    with pytest.raises(SystemExit):
        main(["--sn-class", "II", "--num-samples", "1", "--seed", "1", "--out", str(tmp_path), "--lf-model", "li11"])


def test_the_command_line_passes_the_luminosity_function_model_and_the_bound(tmp_path, monkeypatch):
    calls = []
    monkeypatch.setattr(simulate, "run", lambda *args, **kwargs: calls.append(kwargs) or [])
    base = ["--sn-class", "II", "--num-samples", "1", "--seed", "1", "--out", str(tmp_path)]
    main(base)
    main([*base, "--lf-model", "vincenzi21"])
    main([*base, "--no-mu-bounded"])
    main([*base, "--mu-bounded", "--mu-margin-mag", "0.75"])
    assert [call["lf_model"] for call in calls] == ["goldstein19", "vincenzi21", "goldstein19", "goldstein19"]
    assert [call["mu_bounded"] for call in calls] == [True, True, False, True]     # bounded by default
    assert [call["mu_margin_mag"] for call in calls] == [0.5, 0.5, 0.5, 0.75]


def test_the_command_line_refuses_a_margin_without_the_bound(tmp_path, monkeypatch, capsys):
    monkeypatch.setattr(simulate, "run", lambda *args, **kwargs: pytest.fail("run was called"))
    with pytest.raises(SystemExit) as stopped:
        main(["--sn-class", "II", "--num-samples", "1", "--seed", "1", "--out", str(tmp_path), "--no-mu-bounded",
              "--mu-margin-mag", "0.75"])
    assert stopped.value.code == 2 and "--mu-margin-mag" in capsys.readouterr().err


def test_a_run_records_its_luminosity_function_model_and_sampling(tmp_path, monkeypatch):
    def fake_simulate(model, num_samples, survey, **kwargs):
        kwargs["output_file_path"].write_text("x")
        return kwargs["output_file_path"]

    monkeypatch.setattr(simulate, "simulate_lightcurves", fake_simulate)
    monkeypatch.delenv("PYTHONPATH", raising=False)
    run("IIn", 2, 4, tmp_path, lf_model="vincenzi21", mu_bounded=True)
    run("IIn", 2, 5, tmp_path, mu_bounded=False)                  # names no model: the default, goldstein19
    bounded = json.loads((tmp_path / "IIn_seed4_meta.json").read_text())
    plain = json.loads((tmp_path / "IIn_seed5_meta.json").read_text())
    assert bounded["lf_model"] == "vincenzi21" and plain["lf_model"] == "goldstein19"
    assert bounded["sampling"] == "mu_bounded" and plain["sampling"] == "caustic"
    assert (bounded["mu_cap"], bounded["mu_margin_mag"], bounded["mu_floor"], bounded["m_cut"]) == (30.0, 0.5, 3.0, -20.5)
    assert bounded["deepest_depth"] == pytest.approx({"g": 21.6326, "r": 21.4026, "i": 21.2726}, abs=1e-4)
    assert "mu_cap" not in plain
    run("IIn", 2, 6, tmp_path, mu_bounded=True, mu_margin_mag=0.75)
    assert json.loads((tmp_path / "IIn_seed6_meta.json").read_text())["mu_margin_mag"] == 0.75
    run("IIn", 2, 7, tmp_path)                                    # names no sampling: bounded, margin 0.5
    default = json.loads((tmp_path / "IIn_seed7_meta.json").read_text())
    assert default["sampling"] == "mu_bounded" and default["mu_margin_mag"] == 0.5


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
    run("Ia", 1, 10, tmp_path, z_max=0.8, mu_bounded=False)
    before = {p.name: p.stat().st_mtime_ns for p in tmp_path.iterdir()}
    run("Ia", 1, 1, tmp_path, z_max=0.8, mu_bounded=False)                    # seed 10's files must not block seed 1
    run("Ia", 1, 1, tmp_path, z_max=0.8, mu_bounded=False, overwrite=True)    # nor be deleted by it
    assert {name: (tmp_path / name).stat().st_mtime_ns for name in before} == before


def _run_job_script(tmp_path, **variables):
    """Run scripts/sunrise_simulate.sbatch with stand-ins for micromamba and python; return the arguments
    each python call received, one line per call."""
    root = Path(__file__).resolve().parents[1]
    bin_dir, log = tmp_path / "bin", tmp_path / "calls.txt"
    bin_dir.mkdir(exist_ok=True)
    (bin_dir / "python").write_text(f'#!/bin/sh\necho "$*" >> {log}\n')
    (bin_dir / "mamba").write_text("#!/bin/sh\necho 'micromamba() { :; }'\n")
    for stub in ("python", "mamba"):
        (bin_dir / stub).chmod(0o755)
    (tmp_path / "maps" / "sfd").mkdir(parents=True, exist_ok=True)
    for name in ("SFD_dust_4096_ngp.fits", "SFD_dust_4096_sgp.fits"):
        (tmp_path / "maps" / "sfd" / name).write_text("x")
    env = {"PATH": f"{bin_dir}:{os.environ['PATH']}", "MAMBA_EXE": str(bin_dir / "mamba"), "SN_CLASS": "IIn",
           "NUM_SAMPLES": "10", "OUT_DIR": str(tmp_path / "out"), "REPO_DIR": str(root), "ENV_NAME": "env",
           "ZTF_IV_DUSTMAPS_DIR": str(tmp_path / "maps"), "SLURM_ARRAY_TASK_ID": "3", **variables}
    if log.exists():
        log.unlink()
    subprocess.run(["bash", str(root / "scripts" / "sunrise_simulate.sbatch")], cwd=tmp_path, env=env, check=True,
                   capture_output=True)
    return log.read_text().splitlines()


def test_the_job_script_passes_the_luminosity_function_model(tmp_path):
    simulate_call, reduce_call = _run_job_script(tmp_path)
    assert "-m ztf_iv_forecasts.simulate --sn-class IIn" in simulate_call and "--lf-model goldstein19" in simulate_call
    assert "-m ztf_iv_forecasts.reduce" in reduce_call
    assert "--mu-bounded" in simulate_call and "--no-mu-bounded" not in simulate_call     # bounded by default
    simulate_call, _ = _run_job_script(tmp_path, LF_MODEL="vincenzi21")
    assert "--lf-model vincenzi21" in simulate_call


def test_the_job_script_passes_the_magnification_bound_when_asked(tmp_path):
    simulate_call, _ = _run_job_script(tmp_path, MU_BOUNDED="1")
    assert simulate_call.endswith("--mu-bounded") or "--mu-bounded " in simulate_call
    simulate_call, _ = _run_job_script(tmp_path, MU_BOUNDED="0")
    assert "--no-mu-bounded" in simulate_call and " --mu-bounded" not in simulate_call
    assert "--mu-margin-mag" not in _run_job_script(tmp_path, MU_BOUNDED="1")[0]


@pytest.mark.parametrize("value", ["yes", "2", "true"])
def test_the_job_script_stops_on_a_bad_value_of_the_sampling_variable(tmp_path, value):
    with pytest.raises(subprocess.CalledProcessError) as stopped:
        _run_job_script(tmp_path, MU_BOUNDED=value)
    assert stopped.value.returncode == 2 and b"MU_BOUNDED" in stopped.value.stderr
    assert not (tmp_path / "calls.txt").exists()                     # python was never called


def test_the_job_script_passes_the_margin_only_with_the_bound(tmp_path):
    simulate_call, _ = _run_job_script(tmp_path, MU_BOUNDED="1", MU_MARGIN_MAG="0.75")
    assert "--mu-bounded" in simulate_call and "--mu-margin-mag 0.75" in simulate_call
    simulate_call, _ = _run_job_script(tmp_path, MU_MARGIN_MAG="0.75")                # bounded by default
    assert "--mu-bounded" in simulate_call and "--mu-margin-mag 0.75" in simulate_call
    simulate_call, _ = _run_job_script(tmp_path, MU_BOUNDED="0", MU_MARGIN_MAG="0.75")
    assert "--mu-margin-mag" not in simulate_call and "--no-mu-bounded" in simulate_call
