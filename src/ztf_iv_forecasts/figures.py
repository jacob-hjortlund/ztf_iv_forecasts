"""The three figures of the analysis, drawn from the table of ``report.py``.

``plot_common_cadence`` shows the effect of cadence, alone and at fixed telescope time;
``plot_filter_importance`` the yield before peak when one filter's cadence and exposures change;
``plot_area_depth`` the trade between area and depth. A figure whose slice is absent from the table is
still written, with a note saying so. Only numpy, pandas, matplotlib and the light modules are imported.

Run as ``python -m ztf_iv_forecasts.figures``; it writes ``common_cadence.pdf``,
``filter_importance.pdf`` and ``area_depth.pdf``.
"""

import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from ztf_iv_forecasts.conditions import FILTERS  # noqa: E402
from ztf_iv_forecasts.strategies import CADENCES, EXPOSURES  # noqa: E402

BLUE, ORANGE, GREEN, PINK = "#0072B2", "#D55E00", "#009E73", "#CC79A7"  # Okabe-Ito, colour-blind safe
_LINESTYLE = {False: "-", True: "--"}
_MARKER = {False: "o", True: "s"}
_MODE = {False: "shared", True: "staggered"}


def _slice(table, name) -> pd.DataFrame:
    """The rows of slice `name` for the classes summed, with the per-filter cadence and exposures as arrays."""
    rows = table[(table["slice"] == name) & (table["sn_class"] == "all")].copy()
    rows["cadence"] = rows["cadence"].map(lambda c: np.asarray(c, dtype=float))
    rows["exposures"] = rows["exposures"].map(lambda e: np.asarray(e, dtype=float))
    return rows


def _no_data(ax, name):
    ax.text(0.5, 0.5, f"no data for the slice '{name}'", transform=ax.transAxes, ha="center", va="center",
            color="0.4")


def _errorbar(ax, x, y, yerr, **kwargs):
    """Error bars with a finite-only error (NaN points are not drawn)."""
    ax.errorbar(x, y, yerr=np.where(np.isfinite(yerr), yerr, 0.0), capsize=3, elinewidth=1.2, markersize=5, **kwargs)


def _finish(fig, out_path):
    fig.savefig(out_path)
    plt.close(fig)


def _mode_rows(rows, staggered):
    return rows[rows["staggered"] == staggered].sort_values("cadence", key=lambda c: c.map(lambda v: v[0]))


def plot_common_cadence(table, out_path):
    """Three panels against the common cadence, for the classes summed; shared and staggered as line styles."""
    fig, axes = plt.subplots(3, 1, figsize=(7.5, 10), sharex=True, constrained_layout=True)
    top, middle, bottom = axes
    series = (("identified", "rate", "yield_per_year", BLUE), ("identified before peak", "rate_before_peak",
                                                              "yield_before_peak_per_year", ORANGE))

    cadence_only = _slice(table, "cadence_only")
    if cadence_only.empty:
        _no_data(top, "cadence_only")
    for staggered in (False, True):
        rows = _mode_rows(cadence_only, staggered)
        if rows.empty:
            continue
        x = rows["cadence"].map(lambda c: c[0]).to_numpy()
        for label, rate, _, color in series:
            _errorbar(top, x, rows[rate].to_numpy(), rows[f"{rate}_se"].to_numpy(), color=color,
                      ls=_LINESTYLE[staggered], marker=_MARKER[staggered], label=f"{label}, {_MODE[staggered]}")
    top.set_ylabel("identified lensed SNe\nper 1000 deg² per year\n(one exposure per visit)")
    top.set_title("Effect of cadence alone")

    common = _slice(table, "common")
    if common.empty:
        _no_data(middle, "common")
        _no_data(bottom, "common")
    top_of_data = 0.0
    for staggered in (False, True):
        rows = _mode_rows(common, staggered)
        if rows.empty:
            continue
        x = rows["cadence"].map(lambda c: c[0]).to_numpy()
        scale = rows["area_deg2"].to_numpy() / 1000.0
        for label, rate, yld, color in series:
            y, err = rows[yld].to_numpy(), rows[f"{rate}_se"].to_numpy() * scale
            _errorbar(middle, x, y, err, color=color, ls=_LINESTYLE[staggered], marker=_MARKER[staggered],
                      label=f"{label}, {_MODE[staggered]}")
            top_of_data = max(top_of_data, np.nanmax(y + np.where(np.isfinite(err), err, 0), initial=0.0))
        q50, q16, q84 = (rows[f"dt_q{q}"].to_numpy() for q in (50, 16, 84))
        bottom.fill_between(x, q16, q84, color="0.5" if not staggered else GREEN, alpha=0.2, lw=0)
        bottom.plot(x, q50, color="k" if not staggered else GREEN, ls=_LINESTYLE[staggered],
                    marker=_MARKER[staggered], markersize=5,
                    label=f"median and 16-84% range, {_MODE[staggered]}")
    shared = _mode_rows(common, False)  # the exposure factor and the area are the same when staggered
    if top_of_data > 0:
        middle.set_ylim(0, 1.4 * top_of_data)
    for _, row in shared.iterrows():
        middle.annotate(f"×{row['exposures'][0]:.2f} exposure\n{row['area_deg2']:.0f} deg²",
                        xy=(row["cadence"][0], 0.98), xycoords=("data", "axes fraction"),
                        ha="center", va="top", fontsize=7, color="0.25")
    bottom.set_xlim(0.4, 7.6)
    middle.set_ylabel("identified lensed SNe per year\n(whole survey, fixed telescope time)")
    middle.set_title("Effect of cadence at fixed telescope time")
    bottom.axhline(0, color="0.7", lw=0.8)
    bottom.margins(y=0.25)
    bottom.set_ylabel("lead time before peak (days)\n(negative: identified after peak)")
    bottom.set_xlabel("cadence (nights between visits, all filters)")
    bottom.set_xticks(CADENCES)
    for ax in (top, middle):  # one legend for the two upper panels, which draw the same lines
        handles, labels = ax.get_legend_handles_labels()
        if handles:
            fig.legend(handles, labels, loc="outside upper center", ncols=2, fontsize=8)
            break
    if bottom.get_legend_handles_labels()[0]:
        bottom.legend(fontsize=8, loc="upper right")
    _finish(fig, out_path)


def plot_filter_importance(table, out_path):
    """One panel per filter: yield before peak relative to the baseline against that filter's cadence."""
    fig, axes = plt.subplots(1, 3, figsize=(12, 4.2), sharey=True, constrained_layout=True)
    rows = _slice(table, "one_filter")
    baseline_row = None
    if not rows.empty:
        is_baseline = rows["cadence"].map(lambda c: len(set(c)) == 1) & rows["exposures"].map(
            lambda e: np.all(e == 1)) & (rows["cadence"].map(lambda c: c[0]) == 3)
        baseline_row = rows[is_baseline].iloc[0] if is_baseline.any() else None
    colors = dict(zip(EXPOSURES, (BLUE, ORANGE, GREEN, PINK)))
    for k, (ax, name) in enumerate(zip(axes, FILTERS)):
        if baseline_row is None:
            _no_data(ax, "one_filter")
        else:
            others = [j for j in range(3) if j != k]
            same = rows["cadence"].map(lambda c: np.all(c[others] == baseline_row["cadence"][others])) & \
                rows["exposures"].map(lambda e: np.all(e[others] == baseline_row["exposures"][others]))
            mine = rows[same]
            base = baseline_row["yield_before_peak_per_year"]
            for n in EXPOSURES:
                sel = mine[mine["exposures"].map(lambda e: e[k] == n)]
                sel = sel.sort_values("cadence", key=lambda c: c.map(lambda v: v[k]))
                x = sel["cadence"].map(lambda c: c[k]).to_numpy()
                y = sel["yield_before_peak_per_year"].to_numpy()
                ratio = y / base if base > 0 else np.where(np.isnan(y), np.nan, 0.0)
                ax.plot(x, ratio, color=colors[n], marker="o", markersize=5,
                        label=f"{n} exposure{'s' if n > 1 else ''}")
            ax.axhline(1, color="0.6", lw=0.8, ls=":")
        ax.set_title(f"{name} band varied")
        ax.set_xlabel(f"cadence in the {name} band (nights)")
        ax.set_xticks(CADENCES)
        ax.set_xlim(0.4, 7.6)
    handles, labels = axes[0].get_legend_handles_labels()
    if handles:
        fig.legend(handles, labels, loc="outside right center", fontsize=8, title="exposures\nin this filter",
                   title_fontsize=8)
    axes[0].set_ylabel("identified-before-peak yield\nrelative to the baseline")
    fig.suptitle("Importance of each filter (other two filters at the baseline: 3 nights, 1 exposure)", fontsize=10)
    _finish(fig, out_path)


def plot_area_depth(table, out_path):
    """Yield per year and yield before peak against exposures per visit, one line per cadence."""
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.5), sharex=True, constrained_layout=True)
    rows = _slice(table, "area_depth")
    if rows.empty:
        for ax in axes:
            _no_data(ax, "area_depth")
    cadences = sorted({c[0] for c in rows["cadence"]})
    colors = dict(zip(cadences, (BLUE, ORANGE, GREEN, PINK)))
    for ax, (rate, yld, title) in zip(axes, (("rate", "yield_per_year", "identified"),
                                              ("rate_before_peak", "yield_before_peak_per_year",
                                               "identified before peak"))):
        top_of_data = 0.0
        points = []  # (exposures, yield, area, colour) of every point, to place the area labels
        for c in cadences:
            sel = rows[rows["cadence"].map(lambda v: v[0] == c)].sort_values(
                "exposures", key=lambda e: e.map(lambda v: v[0]))
            x = sel["exposures"].map(lambda e: e[0]).to_numpy()
            y = sel[yld].to_numpy()
            err = sel[f"{rate}_se"].to_numpy() * sel["area_deg2"].to_numpy() / 1000.0
            _errorbar(ax, x, y, err, color=colors[c], marker="o", label=f"cadence {c:.0f} nights")
            top_of_data = max(top_of_data, np.nanmax(y + np.where(np.isfinite(err), err, 0), initial=0.0))
            points += list(zip(x, y, sel["area_deg2"], [colors[c]] * len(x)))
        for n in EXPOSURES:  # at each x the higher point's label goes above and right, the others' below and right
            here = sorted((p for p in points if p[0] == n), key=lambda p: -p[1])
            for rank, (xi, yi, area, color) in enumerate(here):
                ax.annotate(f"{area:.0f} deg²", xy=(xi, yi), xytext=(7, 6 if rank == 0 else -12),
                            textcoords="offset points", ha="left", fontsize=7, color=color)
        if top_of_data > 0:
            ax.set_ylim(0, 1.2 * top_of_data)
        ax.set_xticks(EXPOSURES)
        ax.set_xlabel("exposures per visit (units of the standard exposure)")
        ax.set_ylabel(f"{title} lensed SNe per year\n(whole survey)")
        if rows.size:
            ax.legend(fontsize=8, loc="upper right")
        ax.set_xlim(0.8, 4.9)
    fig.suptitle("Area against depth at fixed telescope time (labels: survey area)", fontsize=10)
    _finish(fig, out_path)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--table", required=True, type=Path, help="strategy_table.parquet from the report")
    parser.add_argument("--out", required=True, type=Path, help="directory to write the figures into")
    args = parser.parse_args(argv)
    table = pd.read_parquet(args.table)
    args.out.mkdir(parents=True, exist_ok=True)
    plot_common_cadence(table, args.out / "common_cadence.pdf")
    plot_filter_importance(table, args.out / "filter_importance.pdf")
    plot_area_depth(table, args.out / "area_depth.pdf")
    print(args.out)


if __name__ == "__main__":
    main()
