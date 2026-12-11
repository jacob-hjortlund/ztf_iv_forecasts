import numpy as np
import pandas as pd
import pytest
from matplotlib.collections import LineCollection, PathCollection
from matplotlib.colors import to_rgba

from ztf_iv_forecasts.figures import main, plot_area_depth, plot_common_cadence, plot_filter_importance
from ztf_iv_forecasts.report import COLUMNS
from ztf_iv_forecasts.strategies import REFERENCE, Strategy, named_slices

# Each class's rates are this share of the summed row's, so that a figure shows which class it draws.
SHARE = {"all": 1.0, "Ia": 0.6, "IIn": 0.4}
N_TOTAL = {"all": 7000, "Ia": 4000, "IIn": 3000}


def _values(s, sn_class, scale):
    """A row of every column of the report's table for strategy `s`, with values that depend on the strategy.

    The effective sample size is below 10 for cadences above 3 (identified), above 4 (spectroscopic) and above
    2 (before peak), and
    some errors are NaN: the yield errors at 7 nights, the ratio errors at 5 nights and the error of the
    median lead time at 4 nights.
    """
    rate = scale * SHARE[sn_class] / s.cost()
    reference_rate = scale * SHARE[sn_class] / REFERENCE.cost()
    per_year = s.area() / 1000 if s.is_kept() else np.nan
    slowest = max(s.cadence)
    rel = rate / reference_rate if reference_rate > 0 else np.nan
    return {
        "sn_class": sn_class, "label": s.label(), "cadence": s.cadence, "exposures": s.exposures,
        "staggered": s.staggered, "area_deg2": s.area(), "budget_used": s.budget_used(), "uses_budget": s.is_kept(),
        "n_total": N_TOTAL[sn_class], "rate": rate, "rate_se": 0.1 * rate, "rate_spec": 0.8 * rate,
        "rate_spec_se": 0.08 * rate, "rate_before_peak": 0.5 * rate, "rate_before_peak_se": 0.05 * rate,
        "ess": 5.0 if slowest > 3 else 20.0, "ess_spec": 6.0 if slowest > 4 else 15.0,
        "ess_before_peak": 4.0 if slowest > 2 else 12.0,
        "n_identified": 40, "top_share": 0.3, "yield_per_year": rate * per_year,
        "yield_per_year_se": np.nan if slowest == 7 else 0.1 * rate * per_year,
        "yield_spec_per_year": 0.8 * rate * per_year, "yield_spec_per_year_se": 0.08 * rate * per_year,
        "yield_before_peak_per_year": 0.5 * rate * per_year,
        "yield_before_peak_per_year_se": np.nan if slowest == 7 else 0.05 * rate * per_year,
        "dt_q16": 1.0 if scale else np.nan, "dt_q50": 3.0 + s.cadence[0] / 10 if scale else np.nan,
        "dt_q84": 6.0 if scale else np.nan, "dt_q16_se": 0.4, "dt_q50_se": np.nan if s.cadence[0] == 4 else 0.5,
        "dt_q84_se": 0.6, "rate_rel": rel, "rate_rel_se": 0.1 * rel,
        "rate_before_peak_rel": rel, "rate_before_peak_rel_se": np.nan if slowest == 5 else 0.1 * rel,
        **_spectroscopic_values(s, rate, per_year, rel, slowest, scale),
    }


def _spectroscopic_values(s, rate, per_year, rel, slowest, scale):
    """The columns added with the spectroscopic before-peak rate, with values unlike those of the columns they
    stand in for in the spectroscopic figures: the effective sample size of the before-peak rate is below 10
    for cadences above 1, and some errors are NaN at other cadences than theirs (the yield's at 5 nights, the
    ratio's at 4 nights and the median's at 5 nights)."""
    return {
        "rate_spec_before_peak": 0.35 * rate, "rate_spec_before_peak_se": 0.035 * rate,
        "ess_spec_before_peak": 3.0 if slowest > 1 else 11.0, "yield_spec_before_peak_per_year": 0.35 * rate * per_year,
        "yield_spec_before_peak_per_year_se": np.nan if slowest == 5 else 0.035 * rate * per_year,
        "dt_spec_q16": 0.5 if scale else np.nan, "dt_spec_q50": 2.0 + s.cadence[0] / 20 if scale else np.nan,
        "dt_spec_q84": 5.0 if scale else np.nan, "dt_spec_q16_se": 0.3,
        "dt_spec_q50_se": np.nan if s.cadence[0] == 5 else 0.45, "dt_spec_q84_se": 0.55,
        "rate_spec_rel": 0.95 * rel, "rate_spec_rel_se": 0.12 * rel,
        "rate_spec_before_peak_rel": 0.9 * rel, "rate_spec_before_peak_rel_se": np.nan if slowest == 4 else 0.08 * rel,
    }


def _table(scale=1.0):
    rows = [{"slice": name, **_values(s, sn_class, scale)} for name, strategies in named_slices().items()
            for s in strategies for sn_class in SHARE]
    # A staggered row in the filter slice, which the filter figure leaves out.
    rows += [{"slice": "one_filter", **_values(Strategy((2, 3, 3), (1, 1, 1), True), c, scale)} for c in SHARE]
    table = pd.DataFrame(rows)
    assert list(table.columns) == COLUMNS                     # every column of the real table
    return table


def _series(ax, gid):
    """(x, y, open, bars) of a drawn series: its points, whether each marker is open, and its error bars as
    (x, low, high) rows."""
    points, = [c for c in ax.collections if isinstance(c, PathCollection) and c.get_gid() == gid]
    xy = np.asarray(points.get_offsets())
    is_open = np.all(np.isclose(points.get_facecolors(), to_rgba("white")), axis=1)
    bars = [c for c in ax.collections if isinstance(c, LineCollection) and c.get_gid() == gid]
    segments = np.array([[s[0, 0], s[0, 1], s[1, 1]] for s in bars[0].get_segments()]) if bars else np.empty((0, 3))
    return xy[:, 0], xy[:, 1], is_open, segments


def _rows(table, name, sn_class, staggered=False):
    rows = table[(table["slice"] == name) & (table["sn_class"] == sn_class) & (table["staggered"] == staggered)]
    return rows.sort_values("cadence", key=lambda c: c.map(lambda v: v[0]))


@pytest.mark.parametrize("spectroscopic", [False, True])
@pytest.mark.parametrize("scale", [1.0, 0.0])
def test_each_figure_is_written(tmp_path, scale, spectroscopic):
    table = _table(scale)
    for plot, name in ((plot_common_cadence, "a.pdf"), (plot_filter_importance, "b.pdf"), (plot_area_depth, "c.pdf")):
        plot(table, tmp_path / name, spectroscopic=spectroscopic)
        assert (tmp_path / name).stat().st_size > 1000


def test_the_plots_accept_arrays_and_a_table_without_some_slices(tmp_path):
    table = _table(1.0)
    table["cadence"] = table["cadence"].map(np.array)
    table["exposures"] = table["exposures"].map(np.array)
    only_common = table[table["slice"] == "common"]
    for plot, name in ((plot_common_cadence, "a.pdf"), (plot_filter_importance, "b.pdf"), (plot_area_depth, "c.pdf")):
        plot(only_common, tmp_path / name)
        assert (tmp_path / name).stat().st_size > 1000


def test_the_command_writes_both_sets_for_the_class_chosen(tmp_path, capsys):
    _table(1.0).to_parquet(tmp_path / "strategy_table.parquet")
    main(["--table", str(tmp_path / "strategy_table.parquet"), "--out", str(tmp_path / "figs")])
    main(["--table", str(tmp_path / "strategy_table.parquet"), "--out", str(tmp_path / "figs"), "--sn-class", "Ia"])
    assert sorted(p.name for p in (tmp_path / "figs").iterdir()) == [
        "area_depth.pdf", "area_depth_Ia.pdf", "area_depth_spec.pdf", "area_depth_spec_Ia.pdf",
        "common_cadence.pdf", "common_cadence_Ia.pdf", "common_cadence_spec.pdf", "common_cadence_spec_Ia.pdf",
        "filter_importance.pdf", "filter_importance_Ia.pdf", "filter_importance_spec.pdf",
        "filter_importance_spec_Ia.pdf"]
    assert capsys.readouterr().out.splitlines() == [str(tmp_path / "figs")] * 2


def test_the_cadence_figure_draws_the_values_of_the_class_chosen(tmp_path):
    table = _table()
    fig = plot_common_cadence(table, tmp_path / "a.pdf", sn_class="Ia")
    top, middle, bottom = fig.axes[:3]
    assert "SN Ia" in top.get_title() and "SN Ia" in middle.get_title()
    note = fig.get_supxlabel()
    assert "4,000 simulated systems" in note and "below 10" in note
    assert "20.0 identified" in note and "4.0 before peak" in note        # the reference strategy's
    for staggered, mode, side in ((False, "shared", -1), (True, "staggered", 1)):
        rows = _rows(table, "common", "Ia", staggered)
        cadence = rows["cadence"].map(lambda c: c[0]).to_numpy()
        x, y, is_open, bars = _series(middle, f"yield_per_year {mode}")
        assert np.all(np.sign(x - cadence) == side) and np.allclose(np.round(x), cadence)
        np.testing.assert_allclose(y, rows["yield_per_year"])
        np.testing.assert_array_equal(is_open, rows["ess"] < 10)
        has_error = rows["yield_per_year_se"].notna().to_numpy()
        np.testing.assert_allclose(bars[:, 0], x[has_error])
        np.testing.assert_allclose(bars[:, 2] - bars[:, 1], 2 * rows["yield_per_year_se"][has_error])
        _, _, is_open, _ = _series(middle, f"yield_before_peak_per_year {mode}")
        np.testing.assert_array_equal(is_open, rows["ess_before_peak"] < 10)
        x, y, _, bars = _series(bottom, f"dt_q50 {mode}")
        np.testing.assert_allclose(y, rows["dt_q50"])
        has_error = rows["dt_q50_se"].notna().to_numpy()
        assert not has_error.all() and np.allclose(bars[:, 0], x[has_error])
        np.testing.assert_allclose(bars[:, 2] - bars[:, 1], 2 * rows["dt_q50_se"][has_error])
        _, y, _, _ = _series(top, f"rate {mode}")
        np.testing.assert_allclose(y, _rows(table, "cadence_only", "Ia", staggered)["rate"])
    labels = [t.get_text() for t in bottom.get_legend().get_texts()]
    assert any("16-84% range of the lead times" in t for t in labels)
    assert any("error of the median" in t for t in labels)
    assert top.get_ylim()[0] == 0 and middle.get_ylim()[0] == 0


def test_the_filter_figure_draws_the_yield_before_peak_relative_to_the_reference(tmp_path):
    table = _table()
    fig = plot_filter_importance(table, tmp_path / "b.pdf", sn_class="IIn")
    assert "SN IIn" in fig.get_suptitle() and "5%" in fig.get_supxlabel()
    g_panel = fig.axes[0]
    rows = table[(table["slice"] == "one_filter") & (table["sn_class"] == "IIn") & ~table["staggered"]]
    mine = rows[rows["cadence"].map(lambda c: c[1:] == (3, 3))
                & rows["exposures"].map(lambda e: e[0] == 1 and e[1:] == (1, 1))]
    mine = mine.sort_values("cadence", key=lambda c: c.map(lambda v: v[0]))
    x, y, is_open, bars = _series(g_panel, "g 1")
    np.testing.assert_allclose(x, mine["cadence"].map(lambda c: c[0]))
    scale = mine["area_deg2"].to_numpy() / REFERENCE.area()
    np.testing.assert_allclose(y, mine["rate_before_peak_rel"] * scale)
    np.testing.assert_array_equal(is_open, mine["ess_before_peak"] < 10)
    has_error = mine["rate_before_peak_rel_se"].notna().to_numpy()
    assert not has_error.all() and np.allclose(bars[:, 0], x[has_error])
    np.testing.assert_allclose(bars[:, 2] - bars[:, 1], 2 * (mine["rate_before_peak_rel_se"] * scale)[has_error])
    assert g_panel.get_ylim()[0] == 0


def test_the_area_figure_offsets_the_cadences_and_leaves_out_missing_yields(tmp_path):
    table = _table()
    missing = (table["slice"] == "area_depth") & (table["label"] == "g4x/3 r4x/3 i4x/3 shared")
    table.loc[missing, "yield_before_peak_per_year"] = np.nan
    fig = plot_area_depth(table, tmp_path / "c.pdf")
    left, right = fig.axes[:2]
    assert right.get_ylabel().startswith("lensed SNe identified before peak per year")
    assert "all classes" in fig.get_suptitle()
    for cadence, side in ((2, -1), (3, 1)):
        rows = table[(table["slice"] == "area_depth") & (table["sn_class"] == "all")
                     & table["cadence"].map(lambda c: c[0] == cadence)].sort_values(
            "exposures", key=lambda e: e.map(lambda v: v[0]))
        x, y, is_open, bars = _series(right, f"yield_before_peak_per_year {cadence}")
        kept = rows["yield_before_peak_per_year"].notna().to_numpy()
        assert len(x) == kept.sum() == (4 if cadence == 2 else 3)
        exposures = rows["exposures"].map(lambda e: e[0]).to_numpy()[kept]
        assert np.all(np.sign(x - exposures) == side)
        np.testing.assert_allclose(y, rows["yield_before_peak_per_year"][kept])
        np.testing.assert_array_equal(is_open, rows["ess_before_peak"][kept] < 10)
        assert len(bars) == len(x)
    labels = [a for a in right.texts if a.get_text().endswith("deg²")]
    assert len(labels) == 4 + 3                  # one per point drawn, none for the missing yield
    for label in labels:                         # beside its point, on the side away from the other cadence
        side = np.sign(label.xy[0] - round(label.xy[0]))
        assert np.sign(label.xyann[0]) == side and label.get_ha() == ("right" if side < 0 else "left")
    assert left.get_ylim()[0] == 0 and right.get_ylim()[0] == 0


def _subsets():
    table = _table(1.0)
    common = table[table["slice"] == "common"]
    one_filter = table[table["slice"] == "one_filter"]
    area_depth = table[table["slice"] == "area_depth"]
    return {
        "only_cadence_only": table[table["slice"] == "cadence_only"],
        "only_common": common,
        "neither": table[table["slice"] == "one_filter"],
        "empty": table.iloc[:0],
        "common_shared_only": common[~common["staggered"]],
        "one_filter_without_one_exposure_count": one_filter[one_filter["exposures"].map(lambda e: 3 not in e)],
        "one_filter_without_the_reference": one_filter[one_filter["label"] != REFERENCE.label()],
        "area_depth_with_one_cadence": area_depth[area_depth["cadence"].map(lambda c: c[0] == 2)],
    }


@pytest.mark.parametrize("name", list(_subsets()))
def test_every_figure_is_written_for_any_subset_of_slices(tmp_path, recwarn, name):
    table = _subsets()[name]
    for plot, file in ((plot_common_cadence, "a.pdf"), (plot_filter_importance, "b.pdf"), (plot_area_depth, "c.pdf")):
        for spectroscopic in (False, True):
            plot(table, tmp_path / file, spectroscopic=spectroscopic)
            assert (tmp_path / file).stat().st_size > 1000
    assert [str(w.message) for w in recwarn] == []


def test_an_exposure_count_with_no_rows_adds_nothing_to_the_legend(tmp_path):
    fig = plot_filter_importance(_subsets()["one_filter_without_one_exposure_count"], tmp_path / "b.pdf")
    labels = [t.get_text() for t in fig.legends[0].get_texts()]
    assert labels == ["1 exposure", "2 exposures", "4 exposures"]


# The shared y axis of the area figure, and the spectroscopic set of figures.

# The columns of the spectroscopic set that a table from before the spectroscopic before-peak rate lacks.
ADDED = [c for c in COLUMNS if c.startswith(("rate_spec_before_peak", "ess_spec_before_peak",
                                              "yield_spec_before_peak", "dt_spec_", "rate_spec_rel"))]


@pytest.mark.parametrize("spectroscopic", [False, True])
def test_the_two_panels_of_the_area_figure_share_one_y_axis_with_tick_labels_on_both(tmp_path, spectroscopic):
    table = _table()
    fig = plot_area_depth(table, tmp_path / "c.pdf", spectroscopic=spectroscopic)
    left, right = fig.axes[:2]
    assert left.get_shared_y_axes().joined(left, right)
    rows = table[(table["slice"] == "area_depth") & (table["sn_class"] == "all")]
    spec = "_spec" if spectroscopic else ""
    tops = [np.nanmax(rows[f"yield{spec}{part}_per_year"] + rows[f"yield{spec}{part}_per_year_se"].fillna(0.0))
            for part in ("", "_before_peak")]
    assert tops[0] > 1.2 * tops[1]                  # each panel's own limit would differ
    assert left.get_ylim() == right.get_ylim() == pytest.approx((0.0, 1.2 * max(tops)))
    labels = [[t.get_text() for t in ax.get_yticklabels()] for ax in (left, right)]
    assert len(labels[0]) > 2 and all(labels[0]) and labels[1] == labels[0]


def test_the_spectroscopic_cadence_figure_draws_the_spectroscopic_columns(tmp_path):
    table = _table()
    fig = plot_common_cadence(table, tmp_path / "a.pdf", sn_class="Ia", spectroscopic=True)
    top, middle, bottom = fig.axes[:3]
    for staggered, mode in ((False, "shared"), (True, "staggered")):
        rows = _rows(table, "common", "Ia", staggered)
        for column, ess in (("yield_spec_per_year", "ess_spec"),
                            ("yield_spec_before_peak_per_year", "ess_spec_before_peak")):
            x, y, is_open, bars = _series(middle, f"{column} {mode}")
            np.testing.assert_allclose(y, rows[column])
            np.testing.assert_array_equal(is_open, rows[ess] < 10)
            has_error = rows[f"{column}_se"].notna().to_numpy()
            np.testing.assert_allclose(bars[:, 0], x[has_error])
            np.testing.assert_allclose(bars[:, 2] - bars[:, 1], 2 * rows[f"{column}_se"][has_error])
        x, y, is_open, bars = _series(bottom, f"dt_spec_q50 {mode}")
        np.testing.assert_allclose(y, rows["dt_spec_q50"])
        np.testing.assert_array_equal(is_open, rows["ess_spec"] < 10)
        has_error = rows["dt_spec_q50_se"].notna().to_numpy()
        assert not has_error.all() and np.allclose(bars[:, 0], x[has_error])
        np.testing.assert_allclose(bars[:, 2] - bars[:, 1], 2 * rows["dt_spec_q50_se"][has_error])
        band, = [c for c in bottom.collections if c.get_gid() == f"dt_spec_q16 dt_spec_q84 {mode}"]
        heights = band.get_paths()[0].vertices[:, 1]
        assert (heights.min(), heights.max()) == pytest.approx((rows["dt_spec_q16"].min(), rows["dt_spec_q84"].max()))
        for column in ("rate_spec", "rate_spec_before_peak"):
            _, y, is_open, _ = _series(top, f"{column} {mode}")
            only = _rows(table, "cadence_only", "Ia", staggered)
            np.testing.assert_allclose(y, only[column])
            np.testing.assert_array_equal(is_open, only["ess_spec" if column == "rate_spec" else "ess_spec_before_peak"]
                                          < 10)
    # Every title, axis label and legend says that the rates include the spectroscopic efficiency.
    for ax in (top, middle, bottom):
        assert "spectroscopic" in ax.get_ylabel()
    assert "spectroscopic" in top.get_title() and "spectroscopic" in middle.get_title()
    assert "spectroscopic efficiency" in fig.legends[0].get_title().get_text()
    assert "spectroscopic sample" in bottom.get_legend().get_title().get_text()
    note = fig.get_supxlabel()
    assert "15.0 identified" in note and "3.0 before peak" in note      # the reference's two spectroscopic ones
    assert "1 / (1 + exp(4.5 (m − 19.5)))" in note and "identify.Cuts" in note
    current = plot_common_cadence(table, tmp_path / "b.pdf", sn_class="Ia")
    assert "spectroscopic" not in current.axes[0].get_title() + current.get_supxlabel()


def test_the_spectroscopic_filter_figure_draws_the_spectroscopic_ratio(tmp_path):
    table = _table()
    fig = plot_filter_importance(table, tmp_path / "b.pdf", sn_class="IIn", spectroscopic=True)
    g_panel = fig.axes[0]
    rows = table[(table["slice"] == "one_filter") & (table["sn_class"] == "IIn") & ~table["staggered"]]
    mine = rows[rows["cadence"].map(lambda c: c[1:] == (3, 3))
                & rows["exposures"].map(lambda e: e[0] == 1 and e[1:] == (1, 1))]
    mine = mine.sort_values("cadence", key=lambda c: c.map(lambda v: v[0]))
    x, y, is_open, bars = _series(g_panel, "g 1")
    scale = mine["area_deg2"].to_numpy() / REFERENCE.area()
    np.testing.assert_allclose(y, mine["rate_spec_before_peak_rel"] * scale)
    np.testing.assert_array_equal(is_open, mine["ess_spec_before_peak"] < 10)
    has_error = mine["rate_spec_before_peak_rel_se"].notna().to_numpy()
    assert not has_error.all() and np.allclose(bars[:, 0], x[has_error])
    np.testing.assert_allclose(bars[:, 2] - bars[:, 1], 2 * (mine["rate_spec_before_peak_rel_se"] * scale)[has_error])
    assert "spectroscopic" in fig.get_suptitle() and "spectroscopic" in g_panel.get_ylabel()
    note = fig.get_supxlabel()
    assert "15.0 identified" in note and "3.0 before peak" in note and "1 / (1 + exp(4.5 (m − 19.5)))" in note


def test_the_spectroscopic_area_figure_draws_the_spectroscopic_yields(tmp_path):
    table = _table()
    fig = plot_area_depth(table, tmp_path / "c.pdf", spectroscopic=True)
    left, right = fig.axes[:2]
    for ax, column, ess in ((left, "yield_spec_per_year", "ess_spec"),
                            (right, "yield_spec_before_peak_per_year", "ess_spec_before_peak")):
        assert "spectroscopic" in ax.get_ylabel()
        for cadence in (2, 3):
            rows = table[(table["slice"] == "area_depth") & (table["sn_class"] == "all")
                         & table["cadence"].map(lambda c: c[0] == cadence)].sort_values(
                "exposures", key=lambda e: e.map(lambda v: v[0]))
            x, y, is_open, bars = _series(ax, f"{column} {cadence}")
            np.testing.assert_allclose(y, rows[column])
            np.testing.assert_array_equal(is_open, rows[ess] < 10)
            np.testing.assert_allclose(bars[:, 2] - bars[:, 1], 2 * rows[f"{column}_se"])
    assert "spectroscopic" in fig.get_suptitle()
    assert "15.0 identified" in fig.get_supxlabel() and "3.0 before peak" in fig.get_supxlabel()


def test_a_table_from_before_the_spectroscopic_columns_gives_the_current_figures_only(tmp_path, capsys):
    old = _table(1.0).drop(columns=ADDED)
    assert len(ADDED) == 15 and "rate_spec" in old.columns
    old.to_parquet(tmp_path / "strategy_table.parquet")
    for sn_class in ("all", "Ia"):
        main(["--table", str(tmp_path / "strategy_table.parquet"), "--out", str(tmp_path / "figs"),
              "--sn-class", sn_class])
    assert sorted(p.name for p in (tmp_path / "figs").iterdir()) == [
        "area_depth.pdf", "area_depth_Ia.pdf", "common_cadence.pdf", "common_cadence_Ia.pdf",
        "filter_importance.pdf", "filter_importance_Ia.pdf"]
    lines = capsys.readouterr().out.splitlines()
    assert len(lines) == 4 and lines[1] == lines[3] == str(tmp_path / "figs")
    assert all("predates the spectroscopic columns" in line for line in lines[::2])
