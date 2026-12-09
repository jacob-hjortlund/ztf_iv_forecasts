"""Run a simulation for one supernova class and seed, writing its output and metadata."""

import argparse
import json
import os
import re
import subprocess
from pathlib import Path

import caustics
import lightcurvelynx
import numpy as np
from lightcurvelynx.simulate import simulate_lightcurves

from ztf_iv_forecasts.model import SN_CLASSES, Z_MAX_DEFAULT, build_setup

_PACKAGE_DIR = Path(__file__).resolve().parent


def _commit():
    try:
        out = subprocess.run(
            ["git", "rev-parse", "HEAD"], cwd=_PACKAGE_DIR, capture_output=True, text=True, check=True
        )
    except (OSError, subprocess.CalledProcessError):
        return None
    return out.stdout.strip() or None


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
    overwrite=False,
    progress_bar=False,
) -> list[Path]:
    out_dir = Path(out_dir)
    stem = f"{sn_class}_seed{seed}"
    existing = run_files(out_dir, sn_class, seed)
    if existing and not overwrite:
        raise FileExistsError(f"output for {stem} already exists in {out_dir}: {[p.name for p in existing]}")
    out_dir.mkdir(parents=True, exist_ok=True)
    for path in existing:
        path.unlink()

    setup = build_setup(sn_class, z_max=z_max, tilt_sigma=tilt_sigma)
    if num_jobs is not None and num_jobs > 1:
        _ensure_package_importable_by_workers()
    result = simulate_lightcurves(
        setup.model,
        num_samples,
        setup.survey,
        rest_time_window_offset=setup.rest_window,
        rng=np.random.default_rng(seed),
        output_file_path=out_dir / f"{stem}.parquet",
        num_jobs=num_jobs,
        batch_size=batch_size,
        progress_bar=progress_bar,
    )
    paths = [Path(result)] if isinstance(result, (str, Path)) else [Path(p) for p in result]

    meta = {
        **setup.settings,
        "num_samples": num_samples,
        "seed": seed,
        "batch_size": batch_size,
        "lightcurvelynx_version": lightcurvelynx.__version__,
        "caustics_version": caustics.__version__,
        "commit": _commit(),
    }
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
    parser.add_argument("--overwrite", action="store_true")
    parser.add_argument("--progress", action="store_true")
    args = parser.parse_args(argv)
    paths = run(
        args.sn_class,
        args.num_samples,
        args.seed,
        args.out,
        num_jobs=args.num_jobs,
        batch_size=args.batch_size,
        z_max=args.z_max,
        tilt_sigma=not args.no_tilt,
        overwrite=args.overwrite,
        progress_bar=args.progress,
    )
    for path in paths:
        print(path)


if __name__ == "__main__":
    main()
