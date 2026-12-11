"""The three figures of the analysis, drawn from the table of ``report.py`` for one class or the classes summed.

``plot_common_cadence`` shows the effect of cadence, alone and at fixed telescope time;
``plot_filter_importance`` the yield before peak, relative to the reference strategy, when one filter's
cadence and exposures change; ``plot_area_depth`` the trade between area and depth, its two panels on one
y axis. Each names the class it draws in its title and prints under it the number of simulated systems
and the effective sample size of the reference strategy for that class. Error bars are the table's Monte
Carlo errors and are drawn only where the error is finite; a point whose effective sample size (of the
quantity drawn) is below ``ESS_MIN`` has an open symbol. A figure whose slice is absent from the table is
still written, with a note saying so. Only numpy, pandas, matplotlib and the light modules are imported.

Each figure can also be drawn as one of the spectroscopic set (``spectroscopic=True``): every rate,
yield and ratio then includes the efficiency of spectroscopic follow-up and the lead times are those of
the same sample, with the columns of ``SPECTROSCOPIC`` in place of the current ones; its titles, axis
labels and legends say so, and its note gives the efficiency and the reference strategy's effective
sample sizes of the two spectroscopic rates.

Run as ``python -m ztf_iv_forecasts.figures``; it writes ``common_cadence.pdf``,
``filter_importance.pdf`` and ``area_depth.pdf`` and the spectroscopic set ``common_cadence_spec.pdf``,
``filter_importance_spec.pdf`` and ``area_depth_spec.pdf``, with ``_<class>`` before ``.pdf`` for a class
other than ``all`` (``area_depth_spec_Ia.pdf``). For a table from before the spectroscopic columns were
added it writes the current three only, and prints a line saying so.
"""

import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from matplotlib.colors import to_rgba  # noqa: E402

from ztf_iv_forecasts.conditions import FILTERS  # noqa: E402
from ztf_iv_forecasts.identify import Cuts  # noqa: E402
from ztf_iv_forecasts.strategies import CADENCES, EXPOSURES, REFERENCE  # noqa: E402

BLUE, ORANGE, GREEN, PINK = "#0072B2", "#D55E00", "#009E73", "#CC79A7"  # Okabe-Ito, colour-blind safe
ESS_MIN = 10.0  # below this effective sample size a point is drawn with an open symbol
_LINESTYLE = {False: "-", True: "--"}
_MARKER = {False: "o", True: "s"}
_MODE = {False: "shared", True: "staggered"}
_OFFSET = {False: -0.1, True: 0.1}  # x offsets of shared and staggered points, so that their error bars do not overlap
# The column the spectroscopic set draws in place of each column of the current figures (each error, ``_se``,
# with its column): every rate includes the efficiency of spectroscopic follow-up, and the lead times are those
# of the same sample.
SPECTROSCOPIC = {
    "rate": "rate_spec", "yield_per_year": "yield_spec_per_year", "ess": "ess_spec",
    "rate_before_peak": "rate_spec_before_peak", "yield_before_peak_per_year": "yield_spec_before_peak_per_year",
    "ess_before_peak": "ess_spec_before_peak",
    "rate_before_peak_rel": "rate_spec_before_peak_rel",
    "dt_q16": "dt_spec_q16", "dt_q50": "dt_spec_q50", "dt_q84": "dt_spec_q84",
}
_SPEC = "× spectroscopic efficiency"  # the words that mark a quantity of the spectroscopic set


def _class_name(sn_class) -> str:
    return "all classes summed" if sn_class == "all" else f"SN {sn_class}"


def _column(name, spectroscopic) -> str:
    """The column drawn for `name`, a column of the current figures: its stand-in if `spectroscopic`."""
    return SPECTROSCOPIC[name] if spectroscopic else name


def _efficiency() -> list[str]:
    """The lines of the note of a spectroscopic figure that give the efficiency of spectroscopic follow-up;
    they follow the reference strategy's effective sample sizes."""
    cuts = Cuts()
    return ["in which, as in every quantity drawn in this figure, each identified system is weighted by its efficiency "
            "of spectroscopic follow-up,",
            f"1 / (1 + exp({cuts.spec_s:g} (m − {cuts.spec_m0:g}))) at its observed peak magnitude m (its brightest "
            "detection), with the defaults of identify.Cuts."]


def _slice(table, name, sn_class) -> pd.DataFrame:
    """The rows of slice `name` for `sn_class`, with the per-filter cadence and exposures as arrays."""
    rows = table[(table["slice"] == name) & (table["sn_class"] == sn_class)].copy()
    rows["cadence"] = rows["cadence"].map(lambda c: np.asarray(c, dtype=float))
    rows["exposures"] = rows["exposures"].map(lambda e: np.asarray(e, dtype=float))
    return rows


def _no_data(ax, name, sn_class):
    ax.text(0.5, 0.5, f"no data for the slice '{name}'\n({_class_name(sn_class)})", transform=ax.transAxes,
            ha="center", va="center", color="0.4")


def _draw(ax, x, y, err, ess, *, color, marker="o", ls="-", label=None, gid=None):
    """A line through the finite points of `y`, with error bars where `err` is finite and positive (a NaN
    error draws no bar) and markers that are filled where the effective sample size `ess` is at least
    ``ESS_MIN`` and open where it is below (or NaN). The line, the bars and the markers carry `gid`; an
    empty line carries `label`, so that the legend shows the line with a filled marker."""
    x, y, err, ess = (np.asarray(a, dtype=float) for a in (x, y, err, ess))
    finite = np.isfinite(y)
    x, y, err, ess = x[finite], y[finite], err[finite], ess[finite]
    ax.plot(x, y, color=color, ls=ls, lw=1.2, gid=gid)
    has_bar = np.isfinite(err) & (err > 0)
    if has_bar.any():
        bars = ax.errorbar(x[has_bar], y[has_bar], yerr=err[has_bar], fmt="none", ecolor=color, elinewidth=1.2,
                           capsize=3)
        bars.lines[2][0].set_gid(gid)
    faces = np.array([to_rgba(color) if e >= ESS_MIN else to_rgba("white") for e in ess]).reshape(-1, 4)
    ax.scatter(x, y, s=28, marker=marker, facecolors=faces, edgecolors=color, linewidths=1.2, zorder=3, gid=gid)
    if label is not None:
        ax.plot([], [], color=color, ls=ls, lw=1.2, marker=marker, markersize=5, label=label)


def _top_of(y, err) -> float:
    """The highest point an error bar reaches, 0 if there is none."""
    y, err = np.asarray(y, dtype=float), np.asarray(err, dtype=float)
    return float(np.nanmax(y + np.where(np.isfinite(err), err, 0.0), initial=0.0))


def _note(fig, table, sn_class, *lines, spectroscopic=False):
    """Print under the figure the number of simulated systems and the reference strategy's effective
    sample sizes for `sn_class`, what an open symbol means, and `lines`. For the spectroscopic set the
    effective sample sizes are those of the two spectroscopic rates, and the efficiency is given."""
    rows = table[table["sn_class"] == sn_class]
    systems = f"{int(rows['n_total'].iloc[0]):,} simulated systems" if len(rows) else "no rows in the table"
    reference = rows[rows["label"] == REFERENCE.label()]
    if len(reference):
        r = reference.iloc[0]
        ess = (f"effective sample size {r[_column('ess', spectroscopic)]:.1f} identified, "
               f"{r[_column('ess_before_peak', spectroscopic)]:.1f} before peak")
    else:
        ess = "not in the table"
    text = [f"{_class_name(sn_class)}: {systems}; reference strategy {REFERENCE.label()}: {ess}"
            + ("," if spectroscopic else "."),
            *(_efficiency() if spectroscopic else []),
            f"Open symbols: effective sample size below {ESS_MIN:g}, so the value and its error rest on a few systems.",
            *lines]
    fig.supxlabel("\n".join(text), fontsize=7, color="0.3")


def _finish(fig, out_path):
    fig.savefig(out_path)
    plt.close(fig)
    return fig


def _mode_rows(rows, staggered):
    return rows[rows["staggered"] == staggered].sort_values("cadence", key=lambda c: c.map(lambda v: v[0]))


def plot_common_cadence(table, out_path, sn_class="all", spectroscopic=False):
    """Three panels against the common cadence for `sn_class`; shared and staggered as line styles,
    offset slightly in x; the spectroscopic set if `spectroscopic`. Returns the (closed) figure."""
    fig, axes = plt.subplots(3, 1, figsize=(7.5, 11), sharex=True, constrained_layout=True)
    top, middle, bottom = axes
    series = [(label, *(_column(name, spectroscopic) for name in names), color)
              for label, names, color in (("identified", ("rate", "yield_per_year", "ess"), BLUE),
                                          ("identified before peak", ("rate_before_peak", "yield_before_peak_per_year",
                                                                      "ess_before_peak"), ORANGE))]
    q16, q50, q84, ess_q50 = (_column(name, spectroscopic) for name in ("dt_q16", "dt_q50", "dt_q84", "ess"))
    spec = f"\n{_SPEC}" if spectroscopic else ""  # the line that an axis label of the spectroscopic set adds

    cadence_only = _slice(table, "cadence_only", sn_class)
    if cadence_only.empty:
        _no_data(top, "cadence_only", sn_class)
    for staggered in (False, True):
        rows = _mode_rows(cadence_only, staggered)
        if rows.empty:
            continue
        x = rows["cadence"].map(lambda c: c[0]).to_numpy() + _OFFSET[staggered]
        for label, rate, _, ess, color in series:
            _draw(top, x, rows[rate], rows[f"{rate}_se"], rows[ess], color=color, ls=_LINESTYLE[staggered],
                  marker=_MARKER[staggered], label=f"{label}, {_MODE[staggered]}", gid=f"{rate} {_MODE[staggered]}")
    top.set_ylim(bottom=0)
    top.set_ylabel(f"identified lensed SNe{spec}\nper 1000 deg² per year\n(one exposure per visit)")
    top.set_title(f"{_class_name(sn_class)}: effect of cadence alone" + (f"\nrates {_SPEC}" if spectroscopic else ""))

    common = _slice(table, "common", sn_class)
    if common.empty:
        _no_data(middle, "common", sn_class)
        _no_data(bottom, "common", sn_class)
    top_of_data = 0.0
    for staggered in (False, True):
        rows = _mode_rows(common, staggered)
        if rows.empty:
            continue
        mode = _MODE[staggered]
        x = rows["cadence"].map(lambda c: c[0]).to_numpy() + _OFFSET[staggered]
        for label, _, yld, ess, color in series:
            _draw(middle, x, rows[yld], rows[f"{yld}_se"], rows[ess], color=color, ls=_LINESTYLE[staggered],
                  marker=_MARKER[staggered], label=f"{label}, {mode}", gid=f"{yld} {mode}")
            top_of_data = max(top_of_data, _top_of(rows[yld], rows[f"{yld}_se"]))
        color = "k" if not staggered else GREEN
        bottom.fill_between(x, rows[q16].to_numpy(dtype=float), rows[q84].to_numpy(dtype=float),
                            color="0.5" if not staggered else GREEN, alpha=0.2, lw=0,
                            label=f"16-84% range of the lead times, {mode}", gid=f"{q16} {q84} {mode}")
        _draw(bottom, x, rows[q50], rows[f"{q50}_se"], rows[ess_q50], color=color, ls=_LINESTYLE[staggered],
              marker=_MARKER[staggered], label=f"median, with the error of the median, {mode}", gid=f"{q50} {mode}")
    shared = _mode_rows(common, False)  # the exposure factor and the area are the same when staggered
    middle.set_ylim(0, 1.4 * top_of_data if top_of_data > 0 else None)
    for _, row in shared.iterrows():
        middle.annotate(f"×{row['exposures'][0]:.2f} exposure\n{row['area_deg2']:.0f} deg²",
                        xy=(row["cadence"][0], 0.98), xycoords=("data", "axes fraction"),
                        ha="center", va="top", fontsize=7, color="0.25")
    bottom.set_xlim(0.4, 7.6)
    middle.set_ylabel(f"identified lensed SNe per year{spec}\n(whole survey, fixed telescope time)")
    middle.set_title(f"{_class_name(sn_class)}: effect of cadence at fixed telescope time"
                     + (f"\nyields {_SPEC}" if spectroscopic else ""))
    bottom.axhline(0, color="0.7", lw=0.8)
    bottom.margins(y=0.25)
    bottom.set_ylabel("lead time before peak (days)\n" + ("of the spectroscopic sample\n" if spectroscopic else "")
                      + "(negative: identified after peak)")
    bottom.set_xlabel("cadence (nights between visits, all filters)")
    bottom.set_xticks(CADENCES)
    for ax in (top, middle):  # one legend for the two upper panels, which draw the same lines
        handles, labels = ax.get_legend_handles_labels()
        if handles:
            fig.legend(handles, labels, loc="outside upper center", ncols=2, fontsize=8,
                       title=f"rates and yields {_SPEC}" if spectroscopic else None, title_fontsize=8)
            break
    if bottom.get_legend_handles_labels()[0]:
        bottom.legend(fontsize=7, loc="upper right", title_fontsize=7,
                      title="lead times of the spectroscopic sample" if spectroscopic else None)
    _note(fig, table, sn_class, "Error bars: Monte Carlo errors.", spectroscopic=spectroscopic)
    return _finish(fig, out_path)


def plot_filter_importance(table, out_path, sn_class="all", spectroscopic=False):
    """One panel per filter: the yield before peak of `sn_class` relative to the reference strategy
    against that filter's cadence, the other two filters as in the reference; shared rows only, with
    the paired errors of the table; the spectroscopic set if `spectroscopic`. Returns the (closed) figure."""
    fig, axes = plt.subplots(1, 3, figsize=(12, 4.8), sharey=True, constrained_layout=True)
    rows = _slice(table, "one_filter", sn_class)
    rows = rows[~rows["staggered"].astype(bool)]
    reference_cadence = np.asarray(REFERENCE.cadence, dtype=float)
    reference_exposures = np.asarray(REFERENCE.exposures, dtype=float)
    colors = dict(zip(EXPOSURES, (BLUE, ORANGE, GREEN, PINK)))
    rel, ess = _column("rate_before_peak_rel", spectroscopic), _column("ess_before_peak", spectroscopic)
    legend = {}
    for k, (ax, name) in enumerate(zip(axes, FILTERS)):
        if rows.empty:
            _no_data(ax, "one_filter", sn_class)
        others = [j for j in range(3) if j != k]
        mine = rows[rows["cadence"].map(lambda c: np.all(c[others] == reference_cadence[others]))
                    & rows["exposures"].map(lambda e: np.all(e[others] == reference_exposures[others]))]
        for n in EXPOSURES:
            sel = mine[mine["exposures"].map(lambda e: e[k] == n)]
            if sel.empty:  # an exposure count without rows adds nothing to the legend
                continue
            sel = sel.sort_values("cadence", key=lambda c: c.map(lambda v: v[k]))
            # The ratio of the yields: the ratio of the rates per area times the ratio of the areas.
            scale = sel["area_deg2"].to_numpy(dtype=float) / REFERENCE.area()
            usable = sel["uses_budget"].to_numpy(dtype=bool)
            y = np.where(usable, sel[rel].to_numpy(dtype=float) * scale, np.nan)
            err = sel[f"{rel}_se"].to_numpy(dtype=float) * scale
            label = f"{n} exposure{'s' if n > 1 else ''}"
            _draw(ax, sel["cadence"].map(lambda c: c[k]), y, err, sel[ess], color=colors[n], label=label,
                  gid=f"{name} {n}")
            legend.setdefault(n, label)
        ax.axhline(1, color="0.6", lw=0.8, ls=":")
        ax.set_title(f"{name} band varied")
        ax.set_xlabel(f"cadence in the {name} band (nights)")
        ax.set_xticks(CADENCES)
        ax.set_xlim(0.4, 7.6)
    axes[0].set_ylim(bottom=0)
    handles = {label: handle for ax in axes for handle, label in zip(*ax.get_legend_handles_labels())}
    if legend:
        fig.legend([handles[legend[n]] for n in sorted(legend)], [legend[n] for n in sorted(legend)],
                   loc="outside right center", fontsize=8, title="exposures\nin this filter", title_fontsize=8)
    axes[0].set_ylabel("identified-before-peak yield\n"
                       + (f"{_SPEC},\n" if spectroscopic else "") + "relative to the reference")
    fig.suptitle(f"Importance of each filter{f', yields {_SPEC}' if spectroscopic else ''}: "
                 f"{_class_name(sn_class)} (other two filters as in the reference: 3 nights, 1 exposure)", fontsize=10)
    _note(fig, table, sn_class, "Error bars: paired errors of the ratio, from the systems both strategies share. "
          "Points are missing where a strategy would leave more than 5% of the telescope time unused.",
          spectroscopic=spectroscopic)
    return _finish(fig, out_path)


def plot_area_depth(table, out_path, sn_class="all", spectroscopic=False):
    """Yield per year and yield before peak of `sn_class` against exposures per visit, one line per
    cadence, the cadences offset slightly in x; the two panels share one y axis, from 0 to above the
    highest error bar of either, and both keep their tick labels. The spectroscopic set if `spectroscopic`.
    Returns the (closed) figure."""
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.9), sharex=True, constrained_layout=True)
    axes[1].sharey(axes[0])  # unlike sharey=True in plt.subplots, this leaves the right panel its tick labels
    rows = _slice(table, "area_depth", sn_class)
    if rows.empty:
        for ax in axes:
            _no_data(ax, "area_depth", sn_class)
    cadences = sorted({c[0] for c in rows["cadence"]})
    colors = dict(zip(cadences, (BLUE, ORANGE, GREEN, PINK)))
    offsets = {c: 2 * _OFFSET[True] * (i - (len(cadences) - 1) / 2) for i, c in enumerate(cadences)}
    spec = f"\n{_SPEC}" if spectroscopic else ""
    top_of_data = 0.0  # of both panels
    for ax, (yld, ess, ylabel) in zip(axes, (("yield_per_year", "ess", "lensed SNe identified per year"),
                                             ("yield_before_peak_per_year", "ess_before_peak",
                                              "lensed SNe identified before peak per year"))):
        yld, ess = _column(yld, spectroscopic), _column(ess, spectroscopic)
        for c in cadences:
            sel = rows[rows["cadence"].map(lambda v: v[0] == c)].sort_values(
                "exposures", key=lambda e: e.map(lambda v: v[0]))
            sel = sel[sel[yld].notna()]  # a missing yield gets neither a point nor a label
            if sel.empty:
                continue
            x = sel["exposures"].map(lambda e: e[0]).to_numpy() + offsets[c]
            y = sel[yld].to_numpy(dtype=float)
            _draw(ax, x, y, sel[f"{yld}_se"], sel[ess], color=colors[c], label=f"cadence {c:.0f} nights",
                  gid=f"{yld} {c:.0f}")
            top_of_data = max(top_of_data, _top_of(y, sel[f"{yld}_se"]))
            # Each label beside its point, on the side away from the other cadence, clear of the error bars.
            left = offsets[c] < 0
            for xi, yi, area in zip(x, y, sel["area_deg2"]):
                ax.annotate(f"{area:.0f} deg²", xy=(xi, yi), xytext=(-6 if left else 6, -3 if left else 3),
                            textcoords="offset points", ha="right" if left else "left", va="center", fontsize=7,
                            color=colors[c])
        ax.set_xticks(EXPOSURES)
        ax.set_xlabel("exposures per visit (units of the standard exposure)")
        ax.set_ylabel(f"{ylabel}{spec}")
        if ax.get_legend_handles_labels()[0]:
            ax.legend(fontsize=8, loc="upper right")
        ax.set_xlim(0.3, 4.8)
    axes[0].set_ylim(0, 1.2 * top_of_data if top_of_data > 0 else None)  # one limit for both: the larger panel's
    fig.suptitle(f"Area against depth at fixed telescope time, whole survey"
                 f"{f', yields {_SPEC}' if spectroscopic else ''}: {_class_name(sn_class)} (labels: survey area)",
                 fontsize=10)
    _note(fig, table, sn_class, "Error bars: Monte Carlo errors.", spectroscopic=spectroscopic)
    return _finish(fig, out_path)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--table", required=True, type=Path, help="strategy_table.parquet from the report")
    parser.add_argument("--out", required=True, type=Path, help="directory to write the figures into")
    parser.add_argument("--sn-class", default="all", help="the class drawn, or 'all' for the classes summed (default)")
    args = parser.parse_args(argv)
    table = pd.read_parquet(args.table)
    args.out.mkdir(parents=True, exist_ok=True)
    suffix = "" if args.sn_class == "all" else f"_{args.sn_class}"
    plots = {"common_cadence": plot_common_cadence, "filter_importance": plot_filter_importance,
             "area_depth": plot_area_depth}
    for name, plot in plots.items():
        plot(table, args.out / f"{name}{suffix}.pdf", args.sn_class)
    if set(SPECTROSCOPIC.values()) <= set(table.columns):
        for name, plot in plots.items():
            plot(table, args.out / f"{name}_spec{suffix}.pdf", args.sn_class, spectroscopic=True)
    else:
        print(f"{args.table} predates the spectroscopic columns: the spectroscopic set of figures "
              f"({', '.join(f'{name}_spec{suffix}.pdf' for name in plots)}) is left out")
    print(args.out)


if __name__ == "__main__":
    main()
