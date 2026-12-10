"""Summarise the reduced pilot tables: sample sizes, solver failures, effective sample sizes and rates,
so the size of the production run can be chosen.

``ess_kept`` is the effective sample size of the kept systems, which overstates the effective sample
of identifiable systems several times over. ``n_bright`` and ``ess_bright`` count only the kept
systems that, in at least one filter, peak brighter than the deepest stacked depth
(``DEPTH_5SIGMA + 1.25 log10(MAX_EXPOSURES)``) and at ``peak_mag - distmod(z_lens) < M_CUT``. This is
an upper bound on what the deepest strategy could identify: it ignores the requirements on
detections, filters and span. Choose the size of the production run from ``ess_bright``.

The bright systems are dominated by rare, highly magnified ones, so their direct rate
(``bright_rate_per_1000deg2``) converges slowly. ``top_share_bright`` and the per-class convergence
tables (the same quantities for the first 1, 2, 4, ... seeds) show how far it has come. The
marginalised rate (``bright_rate_marg``) is a second estimate: each system's probability of being
bright when its total magnification is drawn from the magnifications of all simulated lens systems,
pooled over the classes. It assumes that every lens has the same magnification distribution; that
this distribution is the pooled magnifications up to their ``1 - f`` quantile (see
``magnification_survival``; the 99.5% quantile for a pool of 2000 or more) and a ``mu**-2`` law above
it, which replaces the pooled values there; and that a system's peak flux scales in proportion to its
total magnification. ``marg_tail_share`` is the share of the marginalised rate that needs a
magnification above that quantile, and so rests on the ``mu**-2`` law rather than on drawn systems.

A magnification-bounded run (``sampling == "mu_bounded"`` in its tables' metadata) holds only source
positions magnified enough for its supernova to be bright: there the rates of all lensed and kept
systems, their effective sample sizes, the kept systems' redshift quantile, the comparison with the
plain draw and the marginalised cross-check are not defined, and are written as not available; the
bright rate, its effective sample size, the largest share and the convergence tables stay. The summary
refuses tables that mix luminosity-function models, sampling modes or reddening factors
(``sfd_recalibration``) within a class.
"""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from ztf_iv_forecasts.conditions import DEEPEST_DEPTH, FILTERS, M_CUT, SN_CLASSES, SR_PER_1000_DEG2
from ztf_iv_forecasts.cosmology import distmod
from ztf_iv_forecasts.magnification_bound import needed_magnification
from ztf_iv_forecasts.reduced_io import (
    FAILURE_GATE,
    RUN_SETTING_DEFAULTS,
    failed_share,
    load_reduced,
    run_settings,
    schema_record,
)

COMPARISON_CLASS = "Ia"
# M_CUT (from conditions) is the peak magnitude minus the lens's distance modulus below which a system
# counts as bright, and _DEEPEST_DEPTH the deepest 5-sigma depth any strategy reaches in each filter.
_DEEPEST_DEPTH = np.array([DEEPEST_DEPTH[f] for f in FILTERS])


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


def _magnification_pool(df) -> np.ndarray:
    """The ``mu_total`` of the rows with images and a finite, positive total magnification."""
    mu = df["mu_total"].to_numpy(dtype=float)
    return mu[(df["num_images"].to_numpy() > 0) & np.isfinite(mu) & (mu > 0)]


def magnification_survival(mu_pool):
    """The survival function ``S(mu)`` of the pooled total magnifications ``mu_pool``.

    With ``n`` values in the pool, a tail fraction ``f = min(0.5, max(0.005, 10 / n))`` and ``mu_t``
    the ``1 - f`` quantile of the pool, ``S(mu)`` is the share of the pool above ``mu`` for
    ``mu <= mu_t`` and ``f * (mu_t / mu)**2`` beyond (the ``mu**-2`` tail of point-source magnification
    near a fold caustic, which replaces the pooled values above ``mu_t``). ``S`` of a non-finite
    argument is 0, and so is ``S`` of anything if the pool is empty. The returned function takes a
    scalar or an array, and its attribute ``mu_t`` is the magnification it switches to the tail at
    (NaN for an empty pool).
    """
    pool = np.sort(np.asarray(mu_pool, dtype=float))
    n = len(pool)
    if n == 0:
        def nowhere(mu):
            return np.zeros_like(np.asarray(mu, dtype=float))[()]

        nowhere.mu_t = np.nan
        return nowhere
    tail = min(0.5, max(0.005, 10 / n))
    mu_t = float(np.quantile(pool, 1 - tail))

    def survival(mu):
        mu = np.asarray(mu, dtype=float)
        finite = np.isfinite(mu)
        mu = np.where(finite, mu, mu_t)              # a placeholder, so no warning is raised below
        above = (n - np.searchsorted(pool, mu, side="right")) / n
        beyond = tail * (mu_t / np.maximum(mu, mu_t)) ** 2
        return np.where(finite, np.where(mu <= mu_t, above, beyond), 0.0)[()]

    survival.mu_t = mu_t
    return survival


def _needed_magnification(df) -> np.ndarray:
    """Per row, the smallest total magnification at which the system would be bright, ``mu0`` (see
    ``marginalised_bright_probability``): ``magnification_bound.needed_magnification`` of its unlensed
    peaks, the same quantity the magnification-bounded sampling bounds by; NaN for a row without
    images, a finite positive ``mu_total`` or a finite peak."""
    peak = df[[f"peak_mag_{f}" for f in FILTERS]].to_numpy(dtype=float)
    mu = df["mu_total"].to_numpy(dtype=float)
    finite_peak = np.isfinite(peak)
    usable = (df["num_images"].to_numpy() > 0) & np.isfinite(mu) & (mu > 0) & finite_peak.any(axis=1)
    needed = np.full(len(df), np.nan)
    if usable.any():
        unlensed = np.where(finite_peak[usable], peak[usable], np.inf) + 2.5 * np.log10(mu[usable])[:, np.newaxis]
        needed[usable] = needed_magnification(unlensed, df["z_lens"].to_numpy(dtype=float)[usable])
    return needed


def _probability(mu_needed, survival) -> np.ndarray:
    """``survival(mu_needed)``, and 0 where ``mu_needed`` is NaN."""
    usable = ~np.isnan(mu_needed)
    probability = np.zeros(len(mu_needed))
    probability[usable] = survival(mu_needed[usable])
    return probability


def marginalised_bright_probability(df, survival) -> np.ndarray:
    """Per row, the probability that the system would be bright (see ``_bright``) if its total
    magnification were drawn from the distribution whose survival function is ``survival``.

    For a row with images, a finite positive ``mu_total`` and a finite peak in some filter, the
    magnification it would need in filter ``f`` is ``mu0_f = 10**(0.4 * (m_unl_f - lim_f))``, with the
    unlensed peak ``m_unl_f = peak_mag_f + 2.5 log10(mu_total)`` and the limit
    ``lim_f = min(deepest depth_f, M_CUT + distmod(z_lens))``; the probability is ``survival`` of the
    smallest ``mu0_f`` over the filters with a finite peak. Every other row has probability 0.
    """
    return _probability(_needed_magnification(df), survival)


def _rate(x) -> tuple[float, float]:
    """``SR_PER_1000_DEG2`` times the mean of ``x`` over all rows, and its standard error (0 for one row)."""
    n = len(x)
    rate = float(SR_PER_1000_DEG2 * x.sum() / n)
    # x.std(ddof=1)**2 = (sum(x**2) - sum(x)**2 / n) / (n - 1), computed without cancellation.
    se = float(SR_PER_1000_DEG2 * x.std(ddof=1) / np.sqrt(n)) if n > 1 else 0.0
    return rate, se


# The statistics that a magnification-bounded sample cannot estimate, and the sentence that says why.
# The sample holds no source positions below each system's minimum magnification, so the rates and
# effective sample sizes of all lensed and of all kept systems (and the weighted distribution of the
# kept systems' redshifts) miss the systems drawn there in an unbounded run, and its magnifications are
# truncated at the bounds, so they cannot stand for the magnification distribution of all lenses.
NOT_DEFINED_WHEN_BOUNDED = ("ess_all", "ess_kept", "bright_rate_marg", "bright_rate_marg_se", "ess_bright_marg",
                            "marg_tail_share", "lensed_rate_per_1000deg2", "lensed_rate_se",
                            "kept_rate_per_1000deg2", "z_source_q95_kept")
BOUNDED_SENTENCE = (
    "In a magnification-bounded run (sampling mu_bounded) the rates of all lensed and of all kept systems, "
    "their effective sample sizes (ess_all, ess_kept), the redshift quantile of the kept systems, the "
    "tilted-versus-plain comparison and the magnification-marginalised cross-check are not available (n/a): "
    "the sample holds no source positions of low magnification, and its pooled magnifications are truncated "
    "at the bounds."
)


def summarise(df, survival=None, *, bounded=False) -> dict:
    """The pilot statistics of one class's reduced rows.

    The marginalised entries (``bright_rate_marg``, ``bright_rate_marg_se``, ``ess_bright_marg``,
    ``marg_tail_share``) need the survival function of the pooled magnifications (see
    ``magnification_survival``); without one they are NaN. ``marg_tail_share`` is the share of the
    marginalised rate from systems whose needed magnification lies above the survival function's
    ``mu_t`` (NaN if the marginalised rate is 0). For the rows of a magnification-bounded run
    (``bounded``) the entries of ``NOT_DEFINED_WHEN_BOUNDED`` are None: not available.
    """
    weight = df["weight"].to_numpy(dtype=float)
    kept = df["kept"].to_numpy(dtype=bool)
    failed = df["failed"].to_numpy(dtype=bool)
    bright = kept & _bright(df)
    n = len(df)
    bright_weight = np.where(bright, weight, 0.0)
    bright_rate, bright_rate_se = _rate(bright_weight)
    if survival is None or bounded:
        rate_marg, rate_marg_se, ess_marg, tail_share = np.nan, np.nan, np.nan, np.nan
    else:
        mu_needed = _needed_magnification(df)
        marginalised_weight = weight * _probability(mu_needed, survival)
        rate_marg, rate_marg_se = _rate(marginalised_weight)
        ess_marg = effective_sample_size(marginalised_weight)
        total = marginalised_weight.sum()
        tail_share = float(marginalised_weight[mu_needed > survival.mu_t].sum() / total) if total > 0 else np.nan
    stats = {
        "n": n,
        "n_failed": int(failed.sum()),
        "failed_share": failed_share(failed, df["weight_sis"].to_numpy(dtype=float)),
        "kept_fraction": float(kept.mean()),
        "ess_all": effective_sample_size(weight),
        "ess_kept": effective_sample_size(weight[kept]),
        "n_bright": int(bright.sum()),
        "ess_bright": effective_sample_size(weight[bright]),
        "top_share_bright": float(bright_weight.max() / bright_weight.sum()) if bright_weight.sum() > 0 else np.nan,
        "bright_rate_per_1000deg2": bright_rate,
        "bright_rate_se": bright_rate_se,
        "bright_rate_marg": rate_marg,
        "bright_rate_marg_se": rate_marg_se,
        "ess_bright_marg": ess_marg,
        "marg_tail_share": tail_share,
        "lensed_rate_per_1000deg2": float(SR_PER_1000_DEG2 * weight.mean()),
        "lensed_rate_se": float(SR_PER_1000_DEG2 * weight.std(ddof=1) / np.sqrt(n)) if n > 1 else np.nan,
        "kept_rate_per_1000deg2": float(SR_PER_1000_DEG2 * np.where(kept, weight, 0.0).mean()),
        "z_source_q95_kept": _weighted_quantile(df["z_source"].to_numpy(dtype=float)[kept], weight[kept], 0.95),
        "n_truncated": int(df["window_truncated"].sum()),
    }
    if bounded:
        stats |= dict.fromkeys(NOT_DEFINED_WHEN_BOUNDED)
    return stats


_COLUMNS = ["n", "n_failed", "failed_share", "kept_fraction", "ess_all", "ess_kept", "n_bright", "ess_bright",
            "top_share_bright", "bright_rate_per_1000deg2", "bright_rate_se", "bright_rate_marg",
            "bright_rate_marg_se", "ess_bright_marg", "marg_tail_share", "lensed_rate_per_1000deg2",
            "lensed_rate_se", "kept_rate_per_1000deg2", "z_source_q95_kept", "n_truncated"]

_CONVERGENCE_COLUMNS = ["seeds", "n", "n_bright", "ess_bright", "bright_rate_per_1000deg2", "bright_rate_se",
                        "top_share_bright", "bright_rate_marg", "bright_rate_marg_se", "marg_tail_share"]


def convergence(df, survival, *, bounded=False) -> pd.DataFrame:
    """The bright and marginalised rates of one class's rows for its first 1, 2, 4, 8, ... seeds, in
    increasing order of seed, and for all of them: one row per number of seeds, ``seeds``.

    ``survival`` and ``bounded`` are passed to ``summarise`` for every row.
    """
    seeds = np.sort(df["seed"].unique())
    counts = [2**j for j in range(len(seeds).bit_length()) if 2**j < len(seeds)] + [len(seeds)]
    rows = []
    for k in counts:
        s = summarise(df[df["seed"].isin(seeds[:k])], survival, bounded=bounded)
        rows.append({"seeds": k, **{c: s[c] for c in _CONVERGENCE_COLUMNS[1:]}})
    return pd.DataFrame(rows, columns=_CONVERGENCE_COLUMNS)


def _cell(value) -> str:
    """A table cell: an integer as it is, a number to four significant digits, None as not available."""
    if value is None:
        return "n/a"
    return str(value) if isinstance(value, (int, np.integer)) else f"{value:.4g}"


def _table(header, rows) -> list[str]:
    """The lines of a Markdown table with the column names ``header`` and the cells ``rows``."""
    lines = ["| " + " | ".join(header) + " |", "|" + " --- |" * len(header)]
    return lines + ["| " + " | ".join(row) + " |" for row in rows]


def run_settings_by_class(paths) -> dict[str, dict[str, list]]:
    """For each class with rows in the reduced files ``paths``, the distinct values of each run setting
    (``reduced_io.RUN_SETTING_DEFAULTS``) that its files record, in the order of ``paths``; a file that
    records none has the setting's default.

    Raises
    ------
    ValueError
        If a class's files mix two values of a setting: they draw different populations, which one
        summary row must not pool.
    """
    by_class = {}
    for path in paths:
        settings = run_settings(schema_record(path))
        for sn_class in pd.read_parquet(path, columns=["sn_class"])["sn_class"].unique():
            values = by_class.setdefault(str(sn_class), {key: [] for key in RUN_SETTING_DEFAULTS})
            for key, value in settings.items():
                if value not in values[key]:
                    values[key].append(value)
    mixed = [f"the reduced tables of {sn_class} mix {key} values {values}"
             for sn_class, keys in sorted(by_class.items()) for key, values in keys.items() if len(values) > 1]
    if mixed:
        raise ValueError("; ".join(mixed) + ": summarise each setting separately")
    return by_class


def _comparison(tilted, plain) -> list[str]:
    """The lines comparing the lensed rate of the tilted draw with that of the plain draw, from their
    ``summarise`` statistics."""
    difference = tilted["lensed_rate_per_1000deg2"] - plain["lensed_rate_per_1000deg2"]
    combined_se = float(np.hypot(tilted["lensed_rate_se"], plain["lensed_rate_se"]))
    if combined_se > 0:
        significance = f"{abs(difference) / combined_se:.2f} combined standard errors"
    else:
        significance = f"the combined standard error is {combined_se:.4g}"
    return [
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


def write_summary(reduced_paths, out_path, *, plain_paths=None) -> None:
    """Write a Markdown table with one row per class, a table of the run settings of each class (see
    ``run_settings_by_class``), the tilted-versus-plain SN Ia comparison if ``plain_paths`` is given,
    the failure gate line, a convergence table per class and how to read them.

    The marginalised rates use the magnifications of every class in ``reduced_paths`` drawn in caustic
    mode (not those of ``plain_paths``, nor those of a magnification-bounded class, which are truncated).
    For a magnification-bounded class the statistics of ``NOT_DEFINED_WHEN_BOUNDED`` are written as not
    available, and so is the comparison with the plain draw if either side is bounded, with
    ``BOUNDED_SENTENCE`` saying why.

    Raises
    ------
    FileNotFoundError
        If ``reduced_paths`` is empty.
    ValueError
        If the tables hold no rows of a known class, a class's tables mix two values of a run setting, or
        ``plain_paths`` is given and the tilted or the plain tables hold no rows of ``COMPARISON_CLASS``.
    """
    if not reduced_paths:
        raise FileNotFoundError("no reduced tables to summarise")
    settings = run_settings_by_class(reduced_paths)
    df = load_reduced(reduced_paths)
    classes = [c for c in SN_CLASSES if c in set(df["sn_class"])]
    if not classes:
        raise ValueError(f"the reduced tables hold no rows of a known class {SN_CLASSES}")
    by_class = {c: df[df["sn_class"] == c] for c in classes}
    bounded = {c: settings[c]["sampling"][0] == "mu_bounded" for c in classes}
    survival = magnification_survival(_magnification_pool(df[df["sn_class"].isin([c for c in classes
                                                                                  if not bounded[c]])]))
    stats = {c: summarise(by_class[c], survival, bounded=bounded[c]) for c in classes}
    lines = _table(["class", *_COLUMNS], [[c, *(_cell(stats[c][k]) for k in _COLUMNS)] for c in classes])
    lines += [
        "",
        "n_bright and ess_bright count the kept systems that, in at least one filter, peak brighter than "
        f"the deepest stacked depth and at peak_mag - distmod(z_lens) < {M_CUT}: an upper bound on what "
        "the deepest strategy could identify, since it ignores the requirements on detections, filters "
        "and span. Choose the production size from ess_bright.",
        *(["", BOUNDED_SENTENCE] if any(bounded.values()) else []),
        "",
        "Run settings of each class, as its reduced tables record them (a table that records none counts as "
        + ", ".join(f"{key} {default}" for key, default in RUN_SETTING_DEFAULTS.items()) + "):",
        "",
        *_table(["class", *RUN_SETTING_DEFAULTS],
                [[c, *(str(settings[c][key][0]) for key in RUN_SETTING_DEFAULTS)] for c in classes]),
    ]
    if plain_paths is not None:
        if COMPARISON_CLASS not in stats:
            raise ValueError(f"no {COMPARISON_CLASS} rows in the tilted tables to compare with the plain draw")
        plain_settings = run_settings_by_class(plain_paths)
        plain_df = load_reduced(plain_paths)
        plain_df = plain_df[plain_df["sn_class"] == COMPARISON_CLASS]
        if plain_df.empty:
            raise ValueError(f"no {COMPARISON_CLASS} rows in the plain-draw tables")
        if bounded[COMPARISON_CLASS] or plain_settings[COMPARISON_CLASS]["sampling"][0] == "mu_bounded":
            lines += [
                "",
                f"Tilted versus plain draw, {COMPARISON_CLASS} lensed rate per 1000 deg2: not available, since "
                "the tilted or the plain tables are magnification-bounded, which leaves the rate of all lensed "
                "systems undefined.",
            ]
        else:
            lines += _comparison(stats[COMPARISON_CLASS], summarise(plain_df))
    passed = all(s["failed_share"] <= FAILURE_GATE for s in stats.values())
    lines += [
        "",
        f"Failure gate: {'PASS' if passed else 'FAIL'}",
        "",
        "## Convergence of the identifiable rate",
        "",
        "Each table gives the rates of the class's first 1, 2, 4, ... seeds, in increasing order of seed, "
        "and of all of them.",
    ]
    for c in classes:
        table = convergence(by_class[c], survival, bounded=bounded[c])
        lines += ["", f"### {c}", ""]
        lines += _table(_CONVERGENCE_COLUMNS, [[_cell(v) for v in row] for row in table.itertuples(index=False)])
    lines += [
        "",
        "## How to read this",
        "",
        "The direct rate of bright systems, bright_rate_per_1000deg2 (the upper bound on the identifiable "
        "ones defined above), is the summed weight of the bright systems that happened to be drawn, divided "
        "by the number of simulated systems and scaled to 1000 deg2. When one system carries a large share "
        "of it (top_share_bright above about 0.2), or the rate moves by several times its error "
        "(bright_rate_se) from one row of a convergence table to the next, the direct rate and its error "
        "are not yet reliable. The marginalised rate, bright_rate_marg, replaces each system's own "
        "magnification by the magnification distribution of all simulated lens systems, which removes most "
        "of that noise. It rests on three assumptions: every lens has the same magnification distribution; "
        "that distribution is the pooled magnifications up to their (1 - f) quantile, with "
        "f = min(0.5, max(0.005, 10 / n)) for n pooled values (the 99.5% quantile for a pool of 2000 or "
        "more), and a mu^-2 law above it, so whatever part of the marginalised rate needs higher "
        "magnifications rests on that law and not on drawn systems (marg_tail_share is that part's share "
        "of the marginalised rate); and a system's peak flux scales in proportion to its total "
        "magnification. The quoted error of the marginalised rate, bright_rate_marg_se, treats the pooled "
        "magnification distribution, tail law included, as exact, so it understates the uncertainty of "
        "that estimate. A direct rate well below the marginalised one most likely means that the rare "
        "events that carry the rate have not been drawn yet. A direct rate well above the marginalised "
        "one, together with a large top_share_bright, most likely means that a single drawn system is "
        "inflating the direct estimate.",
        "",
    ]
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
