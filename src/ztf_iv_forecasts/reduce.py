"""Reduce one run's simulation output to a compact table: one row per system, with its parameters,
rate weight and, for systems bright enough that some strategy could detect them, the nightly
noise-free light curve."""

import argparse
import json
from pathlib import Path

import nested_pandas as npd
import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq

from ztf_iv_forecasts.conditions import AB_ZP_NJY, DEPTH_5SIGMA, FILTERS, MAX_EXPOSURES
from ztf_iv_forecasts.model import SN_CLASSES
from ztf_iv_forecasts.simulate import part_files
from ztf_iv_forecasts.survey import NIGHT_FRACTION
from ztf_iv_forecasts.weights import rate_weight

FAINT_MARGIN_MAG = 1.5
TRUNCATION_MARGIN_DAYS = 10.0

# The deepest 5-sigma depth any strategy reaches in each filter: MAX_EXPOSURES stacked exposures.
_DEEPEST_DEPTH = np.array([DEPTH_5SIGMA[f] for f in FILTERS]) + 1.25 * np.log10(MAX_EXPOSURES)
_NIGHT_FRACTION = np.array([NIGHT_FRACTION[f] for f in FILTERS])

_SCHEMA = pa.schema(
    [("sn_class", pa.string()), ("seed", pa.int64()), ("sample_id", pa.int64())]
    + [(name, pa.float64()) for name in ("z_source", "z_lens", "sigma_vd", "einstein_radius", "axis_ratio", "shear")]
    + [("num_images", pa.int64()), ("mu_total", pa.float64()), ("max_delay", pa.float64())]
    + [("area_arcsec2", pa.float64()), ("failed", pa.bool_())]
    + [(name, pa.float64()) for name in ("ra", "dec", "ebv_mw", "t0", "x1", "c")]
    + [("template_index", pa.int64()), ("host_av", pa.float64()), ("mag_shift", pa.float64())]
    + [(name, pa.float64()) for name in ("weight", "weight_sis", "t_peak")]
    + [(f"peak_mag_{f}", pa.float64()) for f in FILTERS]
    + [("kept", pa.bool_()), ("window_truncated", pa.bool_()), ("night0", pa.int64())]
    + [(f"flux_{f}", pa.list_(pa.float32())) for f in FILTERS]
)


def dense_light_curve(mjd, filters, flux) -> tuple[int, np.ndarray]:
    """The light curve as one row per night from the first, with a column per filter in ``FILTERS`` order.

    Returns ``night0``, the integer MJD of the first night, and a ``float32`` array of shape
    ``(n_nights, 3)`` that is NaN where a night has no epoch in that filter.
    """
    nights = np.floor(np.asarray(mjd, dtype=float)).astype(np.int64)
    filters = np.asarray(filters)
    flux = np.asarray(flux)
    night0 = int(nights.min())
    dense = np.full((int(nights.max()) - night0 + 1, len(FILTERS)), np.nan, dtype=np.float32)
    for k, f in enumerate(FILTERS):
        in_filter = filters == f
        dense[nights[in_filter] - night0, k] = flux[in_filter]
    return night0, dense


def peak_time(night0, flux) -> float:
    """MJD of the brightest finite point over all filters, refined with a parabola through it and its
    two neighbours in the same filter when both are finite; NaN if nothing is positive."""
    finite = np.where(np.isfinite(flux), flux, -np.inf)
    if finite.size == 0 or finite.max() <= 0:
        return np.nan
    night, k = np.unravel_index(np.argmax(finite), finite.shape)
    time = night0 + night + _NIGHT_FRACTION[k]
    if 0 < night < len(flux) - 1:
        before, peak, after = (float(flux[n, k]) for n in (night - 1, night, night + 1))
        if np.isfinite(before) and np.isfinite(after):
            curvature = before - 2.0 * peak + after
            # The peak is at least as bright as both neighbours: the curvature is 0 only if all three are equal.
            if curvature < 0:
                time += 0.5 * (before - after) / curvature
    return float(time)


def peak_mags(flux) -> np.ndarray:
    """The noise-free peak AB magnitude per filter, ``inf`` where there is no positive flux."""
    peak = np.max(np.where(np.isfinite(flux), flux, 0.0), axis=0, initial=0.0)
    mags = np.full(len(FILTERS), np.inf)
    positive = peak > 0
    # Only positive peaks are passed to the logarithm, so a zero flux never reaches it.
    mags[positive] = AB_ZP_NJY - 2.5 * np.log10(peak[positive].astype(float))
    return mags


def is_kept(peak_mags, margin=FAINT_MARGIN_MAG) -> bool:
    """Whether the peak is brighter, in any filter, than the deepest stacked depth plus ``margin``."""
    return bool(np.any(np.asarray(peak_mags, dtype=float) < _DEEPEST_DEPTH + margin))


def _optional(params, key, default):
    value = params.get(key)
    return default if value is None else value


def reduce_row(params, mjd, filters, flux, settings, *, faint_margin_mag=FAINT_MARGIN_MAG) -> dict:
    """One system's output row: every column of the reduced table except ``seed`` and ``sample_id``.

    ``params`` maps ``"<node_label>.<output>"`` to the system's values, ``mjd``, ``filters`` and
    ``flux`` (the noise-free ``flux_perfect``) are its light curve, and ``settings`` is the run's
    metadata.
    """
    sn_class = settings["sn_class"]
    num_images = int(params["system.num_images"])
    magnifications = np.asarray(params["system.macro_magnifications"], dtype=float)[:num_images]
    delays = np.asarray(params["system.time_delays"], dtype=float)[:num_images]
    max_delay = float(delays.max()) if num_images > 0 else 0.0
    failed = bool(params["system.failed"])
    z_source = float(params["source_z.redshift"])
    sigma_vd = float(params["sigma.sigma_vd"])
    einstein_radius = float(params["einstein_radius.Rein"])
    area = float(params["system.area"])
    t0 = float(params["explosion.t0"])

    weight_settings = {"z_min": settings["z_min"], "z_max": settings["z_max"], "tilted": settings["tilt_sigma"]}
    weight = 0.0 if failed else float(rate_weight(sn_class, z_source, sigma_vd, area, **weight_settings))
    weight_sis = float(rate_weight(sn_class, z_source, sigma_vd, np.pi * einstein_radius**2, **weight_settings))

    night0, dense = dense_light_curve(mjd, filters, flux)
    mags = peak_mags(dense)
    kept = is_kept(mags, faint_margin_mag) and not failed
    last_epoch = float(np.max(mjd))

    row = {
        "sn_class": sn_class,
        "z_source": z_source,
        "z_lens": float(params["lens_z.lens_redshift"]),
        "sigma_vd": sigma_vd,
        "einstein_radius": einstein_radius,
        "axis_ratio": float(params["axis_ratio.q"]),
        "shear": float(params["shear.gamma"]),
        "num_images": num_images,
        "mu_total": float(magnifications.sum()),
        "max_delay": max_delay,
        "area_arcsec2": area,
        "failed": failed,
        "ra": float(params["sky.ra"]),
        "dec": float(params["sky.dec"]),
        "ebv_mw": float(params["mw_ebv.ebv"]),
        "t0": t0,
        "x1": float(_optional(params, "stretch.x1", np.nan)),
        "c": float(_optional(params, "colour.c", np.nan)),
        "template_index": int(_optional(params, "template.template_index", -1)),
        "host_av": float(_optional(params, "host_av.av", np.nan)),
        "mag_shift": float(_optional(params, "mag_shift.mag_shift", np.nan)),
        "weight": weight,
        "weight_sis": weight_sis,
        "t_peak": peak_time(night0, dense),
        **{f"peak_mag_{f}": float(mag) for f, mag in zip(FILTERS, mags)},
        "kept": kept,
        "window_truncated": bool(t0 + max_delay > last_epoch - TRUNCATION_MARGIN_DAYS),
        "night0": night0 if kept else -1,
    }
    for k, f in enumerate(FILTERS):
        row[f"flux_{f}"] = np.ascontiguousarray(dense[:, k]) if kept else np.empty(0, dtype=np.float32)
    return row


def _systems(path):
    """Yield ``(params, mjd, filters, flux_perfect)`` for each system in one simulation output file."""
    frame = npd.read_parquet(path, columns=["params", "lightcurve"])
    curves = frame["lightcurve"].nest
    flat = curves.to_flat(["mjd", "filter", "flux_perfect"])
    mjd = flat["mjd"].to_numpy(dtype=float)
    filters = flat["filter"].to_numpy()
    flux = flat["flux_perfect"].to_numpy(dtype=float, na_value=np.nan)
    lengths = curves.len()
    ends = np.cumsum(lengths)
    starts = ends - lengths
    for params, start, end in zip(frame["params"].tolist(), starts, ends):
        yield params, mjd[start:end], filters[start:end], flux[start:end]


def reduce_run(run_dir, sn_class, seed, *, faint_margin_mag=FAINT_MARGIN_MAG) -> Path:
    """Reduce one run's simulation output, one file at a time, to ``{sn_class}_seed{seed}_reduced.parquet``.

    Rows follow the simulation order and ``sample_id`` counts them from 0. The table is written to
    a temporary name and renamed when complete, so an interrupted reduction leaves no reduced file.
    """
    run_dir = Path(run_dir)
    stem = f"{sn_class}_seed{seed}"
    parts = part_files(run_dir, sn_class, seed)
    if not parts:
        raise FileNotFoundError(f"no simulation output for {stem} in {run_dir}")
    settings = json.loads((run_dir / f"{stem}_meta.json").read_text())
    out = run_dir / f"{stem}_reduced.parquet"
    partial = run_dir / f"{stem}_reduced.parquet.partial"
    sample_id = 0
    with pq.ParquetWriter(partial, _SCHEMA) as writer:
        for part in parts:
            rows = []
            for params, mjd, filters, flux in _systems(part):
                row = reduce_row(params, mjd, filters, flux, settings, faint_margin_mag=faint_margin_mag)
                rows.append({"seed": seed, "sample_id": sample_id, **row})
                sample_id += 1
            writer.write_table(pa.Table.from_pylist(rows, schema=_SCHEMA))
    partial.replace(out)
    return out


def load_reduced(paths) -> pd.DataFrame:
    """The concatenation of reduced files, in the order given."""
    return pd.concat([pd.read_parquet(path) for path in paths], ignore_index=True)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-dir", required=True, type=Path)
    parser.add_argument("--sn-class", required=True, choices=SN_CLASSES)
    parser.add_argument("--seed", required=True, type=int)
    parser.add_argument("--delete-parts", action="store_true", help="delete the run's simulation output once reduced")
    args = parser.parse_args(argv)
    parts = part_files(args.run_dir, args.sn_class, args.seed)
    out = reduce_run(args.run_dir, args.sn_class, args.seed)
    if args.delete_parts:
        for part in parts:
            part.unlink()
    print(out)


if __name__ == "__main__":
    main()
