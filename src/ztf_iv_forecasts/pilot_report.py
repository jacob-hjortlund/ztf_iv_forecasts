"""Summarise the reduced pilot tables: sample sizes, solver failures, effective sample sizes and rates,
so the size of the production run can be chosen.

``ess_kept`` is the effective sample size of the kept systems, which overstates the effective sample
of identifiable systems several times over. ``n_bright`` and ``ess_bright`` count only the kept
systems that, in at least one filter, peak brighter than the deepest stacked depth
(``DEPTH_5SIGMA + 1.25 log10(MAX_EXPOSURES)``) and at ``peak_mag - distmod(z_lens) < M_CUT``. This is
an upper bound on what the deepest strategy could identify: it ignores the requirements on
detections, filters and span. Choose the size of the production run from ``ess_bright``.
"""

import argparse
from pathlib import Path

import numpy as np

from ztf_iv_forecasts.conditions import DEPTH_5SIGMA, FILTERS, MAX_EXPOSURES, SN_CLASSES, SR_PER_1000_DEG2
from ztf_iv_forecasts.cosmology import distmod
from ztf_iv_forecasts.reduced_io import FAILURE_GATE, failed_share, load_reduced

COMPARISON_CLASS = "Ia"
# Peak magnitude minus the lens's distance modulus below which a system counts as bright.
M_CUT = -20.5

# The deepest 5-sigma depth any strategy reaches in each filter: MAX_EXPOSURES stacked exposures.
_DEEPEST_DEPTH = np.array([DEPTH_5SIGMA[f] for f in FILTERS]) + 1.25 * np.log10(MAX_EXPOSURES)


def effective_sample_size(x) -> float:
    """Kish effective sample size ``sum(x)**2 / sum(x**2)``, 0 if all are zero."""
    x = np.asarray(x, dtype=float)
    denominator = (x**2).sum()
    return float(x.sum() ** 2 / denominator) if denominator > 0 else 0.0


def _weighted_quantile(values, weights, q) -> float:
    if len(values) == 0 or weights.sum() <= 0:
        return np.nan
    order = np.argsort(values)
    cumulative = np.cumsum(weights[order]) / weights.sum()
    return float(values[order][min(np.searchsorted(cumulative, q), len(values) - 1)])


def _bright(df) -> np.ndarray:
    """Whether each system, in at least one filter, peaks brighter than the deepest stacked depth and at
    ``peak_mag - distmod(z_lens) < M_CUT``."""
    peak = df[[f"peak_mag_{f}" for f in FILTERS]].to_numpy(dtype=float)
    lens_distmod = distmod(df["z_lens"].to_numpy(dtype=float))[:, np.newaxis]
    return np.any((peak < _DEEPEST_DEPTH) & (peak - lens_distmod < M_CUT), axis=1)


def summarise(df) -> dict:
    """The pilot statistics of one class's reduced rows."""
    weight = df["weight"].to_numpy(dtype=float)
    kept = df["kept"].to_numpy(dtype=bool)
    failed = df["failed"].to_numpy(dtype=bool)
    bright = kept & _bright(df)
    n = len(df)
    return {
        "n": n,
        "n_failed": int(failed.sum()),
        "failed_share": failed_share(failed, df["weight_sis"].to_numpy(dtype=float)),
        "kept_fraction": float(kept.mean()),
        "ess_all": effective_sample_size(weight),
        "ess_kept": effective_sample_size(weight[kept]),
        "n_bright": int(bright.sum()),
        "ess_bright": effective_sample_size(weight[bright]),
        "lensed_rate_per_1000deg2": float(SR_PER_1000_DEG2 * weight.mean()),
        "lensed_rate_se": float(SR_PER_1000_DEG2 * weight.std(ddof=1) / np.sqrt(n)) if n > 1 else np.nan,
        "kept_rate_per_1000deg2": float(SR_PER_1000_DEG2 * np.where(kept, weight, 0.0).mean()),
        "z_source_q95_kept": _weighted_quantile(df["z_source"].to_numpy(dtype=float)[kept], weight[kept], 0.95),
        "n_truncated": int(df["window_truncated"].sum()),
    }


_COLUMNS = ["n", "n_failed", "failed_share", "kept_fraction", "ess_all", "ess_kept", "n_bright", "ess_bright",
            "lensed_rate_per_1000deg2", "lensed_rate_se", "kept_rate_per_1000deg2", "z_source_q95_kept",
            "n_truncated"]


def _row(label, s) -> str:
    cells = [str(s[c]) if isinstance(s[c], int) else f"{s[c]:.4g}" for c in _COLUMNS]
    return "| " + " | ".join([label, *cells]) + " |"


def write_summary(reduced_paths, out_path, *, plain_paths=None) -> None:
    """Write a Markdown table with one row per class, the tilted-versus-plain SN Ia comparison if
    ``plain_paths`` is given, and the failure gate line.

    Raises
    ------
    FileNotFoundError
        If ``reduced_paths`` is empty.
    ValueError
        If the tables hold no rows of a known class, or ``plain_paths`` is given and the tilted or the
        plain tables hold no rows of ``COMPARISON_CLASS``.
    """
    if not reduced_paths:
        raise FileNotFoundError("no reduced tables to summarise")
    df = load_reduced(reduced_paths)
    classes = [c for c in SN_CLASSES if c in set(df["sn_class"])]
    if not classes:
        raise ValueError(f"the reduced tables hold no rows of a known class {SN_CLASSES}")
    stats = {c: summarise(df[df["sn_class"] == c]) for c in classes}
    lines = ["| class | " + " | ".join(_COLUMNS) + " |", "|" + " --- |" * (len(_COLUMNS) + 1)]
    lines += [_row(c, stats[c]) for c in classes]
    lines += [
        "",
        "n_bright and ess_bright count the kept systems that, in at least one filter, peak brighter than "
        f"the deepest stacked depth and at peak_mag - distmod(z_lens) < {M_CUT}: an upper bound on what "
        "the deepest strategy could identify, since it ignores the requirements on detections, filters "
        "and span. Choose the production size from ess_bright.",
    ]
    if plain_paths is not None:
        if COMPARISON_CLASS not in stats:
            raise ValueError(f"no {COMPARISON_CLASS} rows in the tilted tables to compare with the plain draw")
        plain_df = load_reduced(plain_paths)
        plain_df = plain_df[plain_df["sn_class"] == COMPARISON_CLASS]
        if plain_df.empty:
            raise ValueError(f"no {COMPARISON_CLASS} rows in the plain-draw tables")
        plain = summarise(plain_df)
        tilted = stats[COMPARISON_CLASS]
        difference = tilted["lensed_rate_per_1000deg2"] - plain["lensed_rate_per_1000deg2"]
        combined_se = float(np.hypot(tilted["lensed_rate_se"], plain["lensed_rate_se"]))
        if combined_se > 0:
            significance = f"{abs(difference) / combined_se:.2f} combined standard errors"
        else:
            significance = f"the combined standard error is {combined_se:.4g}"
        lines += [
            "",
            f"Tilted versus plain draw, {COMPARISON_CLASS} lensed rate per 1000 deg2:",
            "",
            "| draw | lensed_rate_per_1000deg2 | lensed_rate_se | ess_all |",
            "| --- | --- | --- | --- |",
            f"| tilted | {tilted['lensed_rate_per_1000deg2']:.4g} | {tilted['lensed_rate_se']:.4g} | {tilted['ess_all']:.4g} |",
            f"| plain | {plain['lensed_rate_per_1000deg2']:.4g} | {plain['lensed_rate_se']:.4g} | {plain['ess_all']:.4g} |",
            "",
            f"Difference: {difference:.4g} ({significance})",
        ]
    passed = all(s["failed_share"] <= FAILURE_GATE for s in stats.values())
    lines += ["", f"Failure gate: {'PASS' if passed else 'FAIL'}", ""]
    Path(out_path).write_text("\n".join(lines))


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--run-dir", required=True, type=Path, help="directory of *_reduced.parquet files")
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--plain-dir", type=Path, help="directory of the plain-draw SN Ia reduced table")
    args = parser.parse_args(argv)
    reduced = sorted(args.run_dir.glob("*_reduced.parquet"))
    if not reduced:
        parser.error(f"no *_reduced.parquet file in {args.run_dir}")
    plain = None
    if args.plain_dir:
        plain = sorted(args.plain_dir.glob("*_reduced.parquet"))
        if not plain:
            parser.error(f"no *_reduced.parquet file in {args.plain_dir}")
    write_summary(reduced, args.out, plain_paths=plain)
    print(args.out)


if __name__ == "__main__":
    main()
