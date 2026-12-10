"""Reduce one run's simulation output to a compact table: one row per system, with its parameters,
rate weight and, for systems bright enough that some strategy could detect them, the nightly
noise-free light curve.

The columns of the reduced table:

- ``sn_class``, ``seed``, ``sample_id``: the run, and the system's position in it, from 0.
- ``z_source``, ``z_lens``, ``sigma_vd`` (km/s), ``einstein_radius`` (arcsec), ``axis_ratio``,
  ``shear``: the source redshift and the lens.
- ``num_images``, ``mu_total`` (the summed magnification of the images), ``max_delay`` (days, the
  latest image's delay), ``failed`` (the lens solver failed: no images and a zero ``weight``).
- ``area_arcsec2``: the source-plane area the ``weight`` used. For a system drawn in caustic mode (the
  default, and in a magnification-bounded run every system whose ``mu_min`` is unset) it is the area of
  the multiply-imaged region, the lens node's ``area``; for a system drawn in a magnification region it
  is the node's Monte Carlo estimate ``mc_area`` of the area where the total magnification is at least
  ``mu_min``. A solved system of a magnification region without a finite, positive ``mc_area`` stops
  the reduction with an error rather than get a weight of 0.
- ``area_contour_arcsec2``: the lens node's ``area``, the area inside the traced contour of the region
  the source was drawn from (the caustics, or the magnification region); equal to ``area_arcsec2`` in
  caustic mode.
- ``mu_min``: the minimum total magnification of the region the source was drawn from, NaN for a system
  drawn in caustic mode (see ``magnification_bound``).
- ``n_draws``: the candidate source positions the lens node drew up to and including the accepted one
  (0 for a failed system).
- ``ra``, ``dec`` (degrees), ``ebv_mw`` (the Milky Way E(B-V) the simulation applied: the SFD map
  value times ``sky.SFD_RECALIBRATION`` = 0.86, the Schlafly & Finkbeiner 2011 recalibration, which
  the run's metadata records as ``sfd_recalibration``), ``t0`` (the reference epoch, MJD).
- ``x1``, ``c`` for SN Ia (NaN otherwise); ``template_index``, ``host_av``, ``mag_shift`` for core
  collapse (-1 or NaN otherwise).
- ``weight`` (yr^-1 sr^-1), and ``weight_sis``, the same with the area of the SIS Einstein disc,
  which a failed system keeps.
- ``t_peak`` (MJD of the brightest point) and ``peak_mag_<f>`` (noise-free peak AB magnitude per filter).
- ``kept``: a multiply imaged system brighter, in some filter, than the deepest stacked depth plus the
  faint margin. Only multiply imaged systems are counted: in a magnification region the lens node can
  also draw a singly imaged position, and such a row stays in the table with its ``weight`` and
  ``num_images = 1``, but it is never kept, so it enters no rate.
- ``window_truncated``: some image's reference time (``t0`` plus its delay) lies within
  ``TRUNCATION_MARGIN_DAYS`` (10 days) of the end of the simulated window, or after it. An image
  that peaks inside the window and whose decline is cut is not flagged; ``t0``, ``z_source``,
  ``max_delay`` and the window in the run's metadata allow any other criterion later.
- ``night0`` and ``flux_<f>``: for a kept system, the integer MJD of the first night and the
  nightly noise-free flux (nJy, never negative since the lensed model clips its band fluxes at
  zero; NaN where a night has no epoch in that filter); -1 and empty otherwise.
- ``image_mu``, ``image_delay``, ``image_x``, ``image_y``: one entry per image, in arrival order,
  of the magnification, the delay (days, 0 for the first image) and the position (arcsec, east
  and north of the lens); empty for a failed system.

The table's schema metadata records the reduction, as JSON values: ``faint_margin``,
``reduce_commit`` (this repository's HEAD) and ``num_samples``; and the settings of the run that the
report and the pilot summary check (``reduced_io.RUN_SETTING_DEFAULTS``), taken from the run's
metadata: ``lf_model``, the luminosity-function model of the core-collapse classes (``"vincenzi21"``
for a run whose metadata predates the key), ``sampling``, how the source positions were drawn
(``"caustic"`` for such a run), and ``sfd_recalibration``, the factor applied to the SFD map's E(B-V)
(1.0, the raw map value, for a run from before the recalibration). For a magnification-bounded run
(``sampling == "mu_bounded"``) it also records the bound, as the run's metadata gives it: ``mu_cap``,
``mu_margin_mag``, ``mu_floor``, the absolute-magnitude cut ``m_cut`` and the deepest depth per filter
``deepest_depth``.
"""

import argparse
import json
import logging
import sys
from pathlib import Path

import nested_pandas as npd
import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq

from ztf_iv_forecasts.conditions import AB_ZP_NJY, DEEPEST_DEPTH, FILTERS, NIGHT_FRACTION, SN_CLASSES
from ztf_iv_forecasts.magnification_bound import bound_settings
from ztf_iv_forecasts.reduced_io import FAILURE_GATE, failed_share, load_reduced  # noqa: F401 (re-exported)
from ztf_iv_forecasts.reduced_io import run_settings
from ztf_iv_forecasts.simulate import git_head, part_files
from ztf_iv_forecasts.weights import rate_weight

logger = logging.getLogger(__name__)

FAINT_MARGIN_MAG = 1.5
TRUNCATION_MARGIN_DAYS = 10.0

# The deepest 5-sigma depth any strategy reaches in each filter (conditions.DEEPEST_DEPTH).
_DEEPEST_DEPTH = np.array([DEEPEST_DEPTH[f] for f in FILTERS])
_NIGHT_FRACTION = np.array([NIGHT_FRACTION[f] for f in FILTERS])

_SCHEMA = pa.schema(
    [("sn_class", pa.string()), ("seed", pa.int64()), ("sample_id", pa.int64())]
    + [(name, pa.float64()) for name in ("z_source", "z_lens", "sigma_vd", "einstein_radius", "axis_ratio", "shear")]
    + [("num_images", pa.int64()), ("mu_total", pa.float64()), ("max_delay", pa.float64())]
    + [("area_arcsec2", pa.float64()), ("area_contour_arcsec2", pa.float64()), ("mu_min", pa.float64())]
    + [("n_draws", pa.int64()), ("failed", pa.bool_())]
    + [(name, pa.float64()) for name in ("ra", "dec", "ebv_mw", "t0", "x1", "c")]
    + [("template_index", pa.int64()), ("host_av", pa.float64()), ("mag_shift", pa.float64())]
    + [(name, pa.float64()) for name in ("weight", "weight_sis", "t_peak")]
    + [(f"peak_mag_{f}", pa.float64()) for f in FILTERS]
    + [("kept", pa.bool_()), ("window_truncated", pa.bool_()), ("night0", pa.int64())]
    + [(f"flux_{f}", pa.list_(pa.float32())) for f in FILTERS]
    + [(name, pa.list_(pa.float64())) for name in ("image_mu", "image_delay", "image_x", "image_y")]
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


def reduce_row(params, mjd, filters, flux, settings, *, faint_margin_mag=FAINT_MARGIN_MAG, sample_id=None) -> dict:
    """One system's output row: every column of the reduced table except ``seed`` and ``sample_id``.

    ``params`` maps ``"<node_label>.<output>"`` to the system's values, ``mjd``, ``filters`` and
    ``flux`` (the noise-free ``flux_perfect``) are its light curve, and ``settings`` is the run's
    metadata. ``sample_id``, the system's position in the run, only names it in an error.

    Raises
    ------
    ValueError
        If the system was drawn in a magnification region (finite ``mu_min``), did not fail, and has
        no finite, positive Monte Carlo area: its weight would otherwise be 0 and its rate lost.
    """
    sn_class = settings["sn_class"]
    num_images = int(params["system.num_images"])
    magnifications = np.asarray(params["system.macro_magnifications"], dtype=float)[:num_images]
    delays = np.asarray(params["system.time_delays"], dtype=float)[:num_images]
    image_x = np.asarray(params["system.image_x"], dtype=float)[:num_images]
    image_y = np.asarray(params["system.image_y"], dtype=float)[:num_images]
    max_delay = float(delays.max()) if num_images > 0 else 0.0
    failed = bool(params["system.failed"])
    z_source = float(params["source_z.redshift"])
    sigma_vd = float(params["sigma.sigma_vd"])
    einstein_radius = float(params["einstein_radius.Rein"])
    area_contour = float(params["system.area"])
    # Set (finite) only for a system drawn in a magnification region; None or NaN in caustic mode.
    mu_min = float(_optional(params, "system.mu_min", np.nan))
    area = float(_optional(params, "system.mc_area", np.nan)) if np.isfinite(mu_min) else area_contour
    if np.isfinite(mu_min) and not failed and not (np.isfinite(area) and area > 0.0):
        raise ValueError(
            f"{sn_class} seed {settings.get('seed')} sample {sample_id}: drawn in a magnification region "
            f"(mu_min = {mu_min:g}) but its Monte Carlo area is {area}, so its weight would be lost; the lens "
            "node gives a finite, positive mc_area whenever mu_min is set"
        )
    t0 = float(params["explosion.t0"])

    weight_settings = {"z_min": settings["z_min"], "z_max": settings["z_max"], "tilted": settings["tilt_sigma"]}
    weight = 0.0 if failed else float(rate_weight(sn_class, z_source, sigma_vd, area, **weight_settings))
    weight_sis = float(rate_weight(sn_class, z_source, sigma_vd, np.pi * einstein_radius**2, **weight_settings))

    night0, dense = dense_light_curve(mjd, filters, flux)
    mags = peak_mags(dense)
    kept = is_kept(mags, faint_margin_mag) and not failed and num_images >= 2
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
        "area_contour_arcsec2": area_contour,
        "mu_min": mu_min,
        "n_draws": int(params["system.n_draws"]),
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
        "image_mu": magnifications,
        "image_delay": delays,
        "image_x": image_x,
        "image_y": image_y,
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


def failures(path) -> tuple[int, float]:
    """The number of failed systems in a reduced file, and their share of the summed ``weight_sis``."""
    table = pq.read_table(path, columns=["failed", "weight_sis"])
    failed = table["failed"].to_numpy()
    return int(failed.sum()), failed_share(failed, table["weight_sis"].to_numpy())


def reduce_run(run_dir, sn_class, seed, *, faint_margin_mag=FAINT_MARGIN_MAG, delete_parts=False) -> Path:
    """Reduce one run's simulation output, one file at a time, to ``{sn_class}_seed{seed}_reduced.parquet``.

    Rows follow the simulation order and ``sample_id`` counts them from 0. The table is written to
    a temporary name and replaces the reduced file only if it has as many rows as ``num_samples`` in
    the run's metadata, so an interrupted or incomplete reduction leaves any earlier reduced file
    as it was. If the reduced file already has ``num_samples`` rows, the run is already reduced
    (a job killed while deleting the parts) and is not reduced again. ``delete_parts`` removes the
    run's simulation output once the reduced file is complete.

    Raises
    ------
    FileNotFoundError
        If the run has no metadata (its simulation did not finish), or it needs reducing and has no
        simulation output.
    RuntimeError
        If the reduction does not have ``num_samples`` rows (part of the simulation output is missing).
    """
    run_dir = Path(run_dir)
    stem = f"{sn_class}_seed{seed}"
    meta_path = run_dir / f"{stem}_meta.json"
    if not meta_path.is_file():
        raise FileNotFoundError(f"no metadata for {stem} in {run_dir}: its simulation did not finish")
    settings = json.loads(meta_path.read_text())
    num_samples = settings["num_samples"]
    parts = part_files(run_dir, sn_class, seed)
    out = run_dir / f"{stem}_reduced.parquet"
    if out.is_file() and pq.read_metadata(out).num_rows == num_samples:
        logger.info("%s already holds the %d systems of the run; it is not reduced again", out, num_samples)
    else:
        if not parts:
            raise FileNotFoundError(f"no simulation output for {stem} in {run_dir}")
        _reduce_parts(parts, run_dir / f"{stem}_reduced.parquet.partial", out, settings, seed, faint_margin_mag)
        num_failed, share = failures(out)
        logger.info("%s: %d of %d systems failed, carrying %.4g of the summed weight_sis",
                    stem, num_failed, num_samples, share)
    if delete_parts:
        for part in parts:
            part.unlink()
    return out


def _reduce_parts(parts, partial, out, settings, seed, faint_margin_mag):
    """Reduce the simulation output ``parts`` into ``partial``, then rename it to ``out`` if it holds
    the run's ``num_samples`` rows; otherwise remove it and raise RuntimeError."""
    num_samples = settings["num_samples"]
    reduction = {"faint_margin": faint_margin_mag, "reduce_commit": git_head(), "num_samples": num_samples,
                 **run_settings(settings)}
    if reduction["sampling"] == "mu_bounded":
        reduction |= {key: settings[key] for key in bound_settings()}
    schema = _SCHEMA.with_metadata({key: json.dumps(value) for key, value in reduction.items()})
    sample_id = 0
    with pq.ParquetWriter(partial, schema) as writer:
        for part in parts:
            rows = []
            for params, mjd, filters, flux in _systems(part):
                row = reduce_row(params, mjd, filters, flux, settings, faint_margin_mag=faint_margin_mag,
                                 sample_id=sample_id)
                rows.append({"seed": seed, "sample_id": sample_id, **row})
                sample_id += 1
            writer.write_table(pa.Table.from_pylist(rows, schema=schema))
    if sample_id != num_samples:
        partial.unlink()
        raise RuntimeError(
            f"the reduction of {out.name} has {sample_id} rows but the run's metadata has num_samples = "
            f"{num_samples}: part of the simulation output is missing, so the reduced file is not replaced"
        )
    partial.replace(out)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--run-dir", required=True, type=Path)
    parser.add_argument("--sn-class", required=True, choices=SN_CLASSES)
    parser.add_argument("--seed", required=True, type=int)
    parser.add_argument("--delete-parts", action="store_true", help="delete the run's simulation output once reduced")
    args = parser.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(name)s: %(message)s")
    out = reduce_run(args.run_dir, args.sn_class, args.seed, delete_parts=args.delete_parts)
    print(out)
    num_failed, share = failures(out)
    if share > FAILURE_GATE:
        print(
            f"error: the {num_failed} failed systems of {out.name} carry {share:.4g} of the summed weight_sis, "
            f"above the failure gate of {FAILURE_GATE}",
            file=sys.stderr,
        )
        sys.exit(3)


if __name__ == "__main__":
    main()
