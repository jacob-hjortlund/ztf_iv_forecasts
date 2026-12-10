"""Run a simulation for one supernova class and seed, writing its output and metadata."""

import argparse
import importlib
import json
import math
import os
import re
import subprocess
from pathlib import Path

import caustics
import lightcurvelynx
import numpy as np
from lightcurvelynx.simulate import simulate_lightcurves

from ztf_iv_forecasts.conditions import DEFAULT_LF_MODEL, LF_MODELS
from ztf_iv_forecasts.magnification_bound import MU_MARGIN_MAG
from ztf_iv_forecasts.model import SN_CLASSES, Z_MAX_DEFAULT, build_setup
from ztf_iv_forecasts.sky import SFD_RECALIBRATION, check_dustmaps

_PACKAGE_DIR = Path(__file__).resolve().parent

# How a run's random generator is built from its seed and class (see run_rng).
RNG_SCHEME = "numpy.random.default_rng([seed, SN_CLASSES.index(sn_class)])"

# Packages whose __version__ the metadata records.
_VERSIONED = ("numpy", "scipy", "astropy", "sncosmo", "torch")


def run_rng(sn_class, seed) -> np.random.Generator:
    """The random generator of the run of one class and seed, built as ``RNG_SCHEME`` says.

    It depends on the class as well as the seed, so runs of different classes with one seed draw
    different systems.
    """
    return np.random.default_rng([seed, SN_CLASSES.index(sn_class)])


def _git(directory, *args):
    """The output of ``git <args>`` run in ``directory``, or None if git fails."""
    try:
        out = subprocess.run(["git", *args], cwd=directory, capture_output=True, text=True, check=True)
    except (OSError, subprocess.CalledProcessError):
        return None
    return out.stdout.strip()


def git_head(directory=_PACKAGE_DIR) -> str | None:
    """HEAD of the git checkout holding the package in ``directory`` (default: this package), or None.

    None also when that checkout does not track the package's ``__init__.py``, so that a package
    installed inside some other repository (an environment kept in a git directory, say) is not
    given that repository's HEAD.
    """
    if _git(directory, "ls-files", "--error-unmatch", "__init__.py") is None:
        return None
    return _git(directory, "rev-parse", "HEAD") or None


def _dirty() -> bool | None:
    """Whether this repository has modified tracked files; None if git cannot tell."""
    status = _git(_PACKAGE_DIR, "status", "--porcelain", "--untracked-files=no")
    return None if status is None else bool(status)


def run_metadata(settings, *, num_samples, seed, num_jobs, batch_size) -> dict:
    """The metadata of one run: what is needed to regenerate it, and the code that ran.

    ``settings`` are the setup's settings (``SimulationSetup.settings``). lightcurvelynx simulates
    ``effective_batch_size = min(batch_size, ceil(num_samples / num_jobs))`` systems per batch with
    one seed per batch, so the draws depend on ``num_jobs`` as well as on the seed and the class.
    ``sfd_recalibration`` is the factor by which the Milky Way E(B-V) node multiplies the SFD map
    value (``sky.SFD_RECALIBRATION``).
    """
    sn_class = settings["sn_class"]
    return {
        **settings,
        "sfd_recalibration": SFD_RECALIBRATION,
        "num_samples": num_samples,
        "seed": seed,
        "batch_size": batch_size,
        "lightcurvelynx_version": lightcurvelynx.__version__,
        "caustics_version": caustics.__version__,
        "commit": git_head(),
        "num_jobs": num_jobs,
        "effective_batch_size": min(batch_size, math.ceil(num_samples / num_jobs)),
        "class_index": SN_CLASSES.index(sn_class),
        "rng_scheme": RNG_SCHEME,
        "lightcurvelynx_commit": git_head(Path(lightcurvelynx.__file__).resolve().parent),
        "caustics_commit": git_head(Path(caustics.__file__).resolve().parent),
        "dirty": _dirty(),
        "versions": {name: str(importlib.import_module(name).__version__) for name in _VERSIONED},
    }


def _ensure_package_importable_by_workers():
    """Worker processes are fresh interpreters, so put the package's parent directory on PYTHONPATH."""
    root = str(_PACKAGE_DIR.parent)
    entries = [e for e in os.environ.get("PYTHONPATH", "").split(os.pathsep) if e]
    if root not in entries:
        os.environ["PYTHONPATH"] = os.pathsep.join([root, *entries])


def part_files(out_dir, sn_class, seed) -> list[Path]:
    """Simulation output of one run: the unsplit file, then the parts ordered by number."""
    out_dir = Path(out_dir)
    if not out_dir.is_dir():
        return []
    stem = f"{sn_class}_seed{seed}"
    unsplit = out_dir / f"{stem}.parquet"
    pattern = re.compile(re.escape(stem) + r"_part(\d+)\.parquet")
    parts = []
    for path in out_dir.iterdir():
        match = pattern.fullmatch(path.name)
        if match and path.is_file():
            parts.append((int(match.group(1)), path))
    return ([unsplit] if unsplit.is_file() else []) + [p for _, p in sorted(parts)]


def run_files(out_dir, sn_class, seed) -> list[Path]:
    """All files of one run: its simulation output, metadata and reduced output."""
    stem = f"{sn_class}_seed{seed}"
    extra = [Path(out_dir) / f"{stem}_meta.json", Path(out_dir) / f"{stem}_reduced.parquet"]
    return part_files(out_dir, sn_class, seed) + [p for p in extra if p.is_file()]


def run(
    sn_class,
    num_samples,
    seed,
    out_dir,
    *,
    num_jobs=1,
    batch_size=1000,
    z_max=Z_MAX_DEFAULT,
    tilt_sigma=True,
    lf_model=DEFAULT_LF_MODEL,
    mu_bounded=True,
    mu_margin_mag=MU_MARGIN_MAG,
    overwrite=False,
    progress_bar=False,
) -> list[Path]:
    """Simulate ``num_samples`` systems of one class with one seed into ``out_dir``.

    The dust maps, the arguments and the setup are all checked before the output directory is
    created or any earlier file of this class and seed is removed, so a bad call leaves earlier
    output alone. The metadata file ``{sn_class}_seed{seed}_meta.json`` is built before the
    simulation, so it records the code that ran, and written last, after the simulation succeeded.
    ``lf_model`` is the luminosity-function model of the core-collapse classes (``build_setup``); an
    unknown name raises ValueError before anything is deleted or simulated. ``mu_bounded`` selects the
    magnification-bounded sampling of source positions (the default; False draws inside the caustics)
    and ``mu_margin_mag`` the margin of its bound (``build_setup``); a margin other than the default
    without ``mu_bounded``, or below ``conditions.MIN_MARGIN_MAG``, raises ValueError just as early.
    Returns the paths of the simulation output.
    """
    check_dustmaps()
    if sn_class not in SN_CLASSES:
        raise ValueError(f"Unknown supernova class {sn_class!r}; expected one of {SN_CLASSES}.")
    if num_samples <= 0:
        raise ValueError(f"num_samples must be positive, got {num_samples}.")
    if batch_size <= 0:
        raise ValueError(f"batch_size must be positive, got {batch_size}.")
    if num_jobs < 1:
        raise ValueError(f"num_jobs must be at least 1, got {num_jobs}.")
    rng = run_rng(sn_class, seed)
    setup = build_setup(sn_class, z_max=z_max, tilt_sigma=tilt_sigma, lf_model=lf_model, mu_bounded=mu_bounded,
                        mu_margin_mag=mu_margin_mag)
    meta = run_metadata(setup.settings, num_samples=num_samples, seed=seed, num_jobs=num_jobs, batch_size=batch_size)

    out_dir = Path(out_dir)
    stem = f"{sn_class}_seed{seed}"
    existing = run_files(out_dir, sn_class, seed)
    if existing and not overwrite:
        raise FileExistsError(f"output for {stem} already exists in {out_dir}: {[p.name for p in existing]}")
    out_dir.mkdir(parents=True, exist_ok=True)
    for path in existing:
        path.unlink()

    if num_jobs > 1:
        _ensure_package_importable_by_workers()
    result = simulate_lightcurves(
        setup.model,
        num_samples,
        setup.survey,
        rest_time_window_offset=setup.rest_window,
        rng=rng,
        output_file_path=out_dir / f"{stem}.parquet",
        num_jobs=num_jobs,
        batch_size=batch_size,
        progress_bar=progress_bar,
    )
    paths = [Path(result)] if isinstance(result, (str, Path)) else [Path(p) for p in result]

    (out_dir / f"{stem}_meta.json").write_text(json.dumps(meta, indent=2))
    return paths


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--sn-class", required=True, choices=SN_CLASSES)
    parser.add_argument("--num-samples", required=True, type=int)
    parser.add_argument("--seed", required=True, type=int)
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--num-jobs", type=int, default=1)
    parser.add_argument("--batch-size", type=int, default=1000)
    parser.add_argument("--z-max", type=float, default=Z_MAX_DEFAULT)
    parser.add_argument("--no-tilt", action="store_true")
    parser.add_argument("--lf-model", choices=LF_MODELS, default=DEFAULT_LF_MODEL,
                        help="luminosity-function model of the core-collapse classes (default: %(default)s)")
    parser.add_argument("--mu-bounded", action=argparse.BooleanOptionalAction, default=True,
                        help="draw source positions where the total magnification reaches each system's bound "
                             "(the default), or with --no-mu-bounded inside the caustics")
    parser.add_argument("--mu-margin-mag", type=float, default=None,
                        help=f"margin of the bound in mag, not with --no-mu-bounded (default: {MU_MARGIN_MAG})")
    parser.add_argument("--overwrite", action="store_true")
    parser.add_argument("--progress", action="store_true")
    args = parser.parse_args(argv)
    if args.mu_margin_mag is not None and not args.mu_bounded:
        parser.error("--mu-margin-mag is the margin of the magnification bound: it cannot be given with "
                     "--no-mu-bounded")
    paths = run(
        args.sn_class,
        args.num_samples,
        args.seed,
        args.out,
        num_jobs=args.num_jobs,
        batch_size=args.batch_size,
        z_max=args.z_max,
        tilt_sigma=not args.no_tilt,
        lf_model=args.lf_model,
        mu_bounded=args.mu_bounded,
        mu_margin_mag=MU_MARGIN_MAG if args.mu_margin_mag is None else args.mu_margin_mag,
        overwrite=args.overwrite,
        progress_bar=args.progress,
    )
    for path in paths:
        print(path)


if __name__ == "__main__":
    main()
