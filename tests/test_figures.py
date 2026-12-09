import numpy as np
import pandas as pd
import pytest

from ztf_iv_forecasts.figures import main, plot_area_depth, plot_common_cadence, plot_filter_importance
from ztf_iv_forecasts.strategies import named_slices


def _table(scale):
    rows = []
    for name, strategies in named_slices().items():
        for s in strategies:
            for sn_class in ("Ia", "IIn", "all"):
                rate = scale / s.cost()
                per_year = s.area() / 1000 if s.is_kept() else np.nan
                rows.append({"slice": name, "sn_class": sn_class, "label": s.label(), "cadence": s.cadence,
                             "exposures": s.exposures, "staggered": s.staggered, "area_deg2": s.area(),
                             "uses_budget": s.is_kept(),
                             "rate": rate, "rate_se": 0.1 * rate, "rate_before_peak": 0.5 * rate,
                             "rate_before_peak_se": 0.05 * rate, "yield_per_year": rate * per_year,
                             "yield_before_peak_per_year": 0.5 * rate * per_year,
                             "dt_q16": 1.0 if scale else np.nan, "dt_q50": 3.0 if scale else np.nan,
                             "dt_q84": 6.0 if scale else np.nan})
    return pd.DataFrame(rows)


@pytest.mark.parametrize("scale", [1.0, 0.0])
def test_each_figure_is_written(tmp_path, scale):
    table = _table(scale)
    for plot, name in ((plot_common_cadence, "a.pdf"), (plot_filter_importance, "b.pdf"), (plot_area_depth, "c.pdf")):
        plot(table, tmp_path / name)
        assert (tmp_path / name).stat().st_size > 1000


def test_the_plots_accept_arrays_and_a_table_without_some_slices(tmp_path):
    table = _table(1.0)
    table["cadence"] = table["cadence"].map(np.array)
    table["exposures"] = table["exposures"].map(np.array)
    only_common = table[table["slice"] == "common"]
    for plot, name in ((plot_common_cadence, "a.pdf"), (plot_filter_importance, "b.pdf"), (plot_area_depth, "c.pdf")):
        plot(only_common, tmp_path / name)
        assert (tmp_path / name).stat().st_size > 1000


def test_the_command_writes_all_three(tmp_path):
    _table(1.0).to_parquet(tmp_path / "strategy_table.parquet")
    main(["--table", str(tmp_path / "strategy_table.parquet"), "--out", str(tmp_path / "figs")])
    assert sorted(p.name for p in (tmp_path / "figs").iterdir()) == [
        "area_depth.pdf", "common_cadence.pdf", "filter_importance.pdf"]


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
        "one_filter_without_the_baseline": one_filter[one_filter["label"] != "g1x/3 r1x/3 i1x/3 shared"],
        "area_depth_with_one_cadence": area_depth[area_depth["cadence"].map(lambda c: c[0] == 2)],
    }


@pytest.mark.parametrize("name", list(_subsets()))
def test_every_figure_is_written_for_any_subset_of_slices(tmp_path, recwarn, name):
    table = _subsets()[name]
    for plot, file in ((plot_common_cadence, "a.pdf"), (plot_filter_importance, "b.pdf"), (plot_area_depth, "c.pdf")):
        plot(table, tmp_path / file)
        assert (tmp_path / file).stat().st_size > 1000
    assert [str(w.message) for w in recwarn] == []
