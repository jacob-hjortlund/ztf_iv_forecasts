"""Summarise the reduced pilot tables: sample sizes, solver failures, effective sample sizes and rates,
so the size of the production run can be chosen."""

import argparse
from pathlib import Path

import numpy as np

from ztf_iv_forecasts.model import SN_CLASSES
from ztf_iv_forecasts.reduce import load_reduced
from ztf_iv_forecasts.weights import SR_PER_1000_DEG2

FAILURE_GATE = 0.01
COMPARISON_CLASS = "Ia"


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


def summarise(df) -> dict:
    """The pilot statistics of one class's reduced rows."""
    weight = df["weight"].to_numpy(dtype=float)
    kept = df["kept"].to_numpy(dtype=bool)
    failed = df["failed"].to_numpy(dtype=bool)
    n = len(df)
    weight_sis = df["weight_sis"].to_numpy(dtype=float)
    return {
        "n": n,
        "n_failed": int(failed.sum()),
        "failed_share": float(weight_sis[failed].sum() / weight_sis.sum()),
        "kept_fraction": float(kept.mean()),
        "ess_all": effective_sample_size(weight),
        "ess_kept": effective_sample_size(weight[kept]),
        "lensed_rate_per_1000deg2": float(SR_PER_1000_DEG2 * weight.mean()),
        "lensed_rate_se": float(SR_PER_1000_DEG2 * weight.std(ddof=1) / np.sqrt(n)) if n > 1 else np.nan,
        "kept_rate_per_1000deg2": float(SR_PER_1000_DEG2 * np.where(kept, weight, 0.0).mean()),
        "z_source_q95_kept": _weighted_quantile(df["z_source"].to_numpy(dtype=float)[kept], weight[kept], 0.95),
        "n_truncated": int(df["window_truncated"].sum()),
    }


_COLUMNS = ["n", "n_failed", "failed_share", "kept_fraction", "ess_all", "ess_kept",
            "lensed_rate_per_1000deg2", "lensed_rate_se", "kept_rate_per_1000deg2", "z_source_q95_kept",
            "n_truncated"]


def _row(label, s) -> str:
    cells = [str(s[c]) if isinstance(s[c], int) else f"{s[c]:.4g}" for c in _COLUMNS]
    return "| " + " | ".join([label, *cells]) + " |"


def write_summary(reduced_paths, out_path, *, plain_paths=None) -> None:
    """Write a Markdown table with one row per class, the tilted-versus-plain SN Ia comparison if
    ``plain_paths`` is given, and the failure gate line."""
    df = load_reduced(reduced_paths)
    classes = [c for c in SN_CLASSES if c in set(df["sn_class"])]
    stats = {c: summarise(df[df["sn_class"] == c]) for c in classes}
    lines = ["| class | " + " | ".join(_COLUMNS) + " |", "|" + " --- |" * (len(_COLUMNS) + 1)]
    lines += [_row(c, stats[c]) for c in classes]
    if plain_paths is not None:
        plain = summarise(load_reduced(plain_paths))
        tilted = stats[COMPARISON_CLASS]
        difference = tilted["lensed_rate_per_1000deg2"] - plain["lensed_rate_per_1000deg2"]
        combined_se = float(np.hypot(tilted["lensed_rate_se"], plain["lensed_rate_se"]))
        lines += [
            "",
            f"Tilted versus plain draw, {COMPARISON_CLASS} lensed rate per 1000 deg2:",
            "",
            "| draw | lensed_rate_per_1000deg2 | lensed_rate_se | ess_all |",
            "| --- | --- | --- | --- |",
            f"| tilted | {tilted['lensed_rate_per_1000deg2']:.4g} | {tilted['lensed_rate_se']:.4g} | {tilted['ess_all']:.4g} |",
            f"| plain | {plain['lensed_rate_per_1000deg2']:.4g} | {plain['lensed_rate_se']:.4g} | {plain['ess_all']:.4g} |",
            "",
            f"Difference: {difference:.4g} ({abs(difference) / combined_se:.2f} combined standard errors)",
        ]
    passed = all(s["failed_share"] < FAILURE_GATE for s in stats.values())
    lines += ["", f"Failure gate: {'PASS' if passed else 'FAIL'}", ""]
    Path(out_path).write_text("\n".join(lines))


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-dir", required=True, type=Path, help="directory of *_reduced.parquet files")
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--plain-dir", type=Path, help="directory of the plain-draw SN Ia reduced table")
    args = parser.parse_args(argv)
    plain = sorted(args.plain_dir.glob("*_reduced.parquet")) if args.plain_dir else None
    write_summary(sorted(args.run_dir.glob("*_reduced.parquet")), args.out, plain_paths=plain)
    print(args.out)


if __name__ == "__main__":
    main()
