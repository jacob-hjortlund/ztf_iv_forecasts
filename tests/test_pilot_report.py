import json
import warnings

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq
import pytest

from ztf_iv_forecasts.conditions import DEPTH_5SIGMA, MAX_EXPOSURES, SR_PER_1000_DEG2
from ztf_iv_forecasts.cosmology import distmod
from ztf_iv_forecasts.pilot_report import (
    M_CUT,
    convergence,
    effective_sample_size,
    magnification_survival,
    main,
    marginalised_bright_probability,
    summarise,
    write_summary,
)

_CONVERGENCE_COLUMNS = ["seeds", "n", "n_bright", "ess_bright", "bright_rate_per_1000deg2", "bright_rate_se",
                        "top_share_bright", "bright_rate_marg", "bright_rate_marg_se", "marg_tail_share"]
# The deepest stacked depth in each filter.
_DEPTH = {f: DEPTH_5SIGMA[f] + 1.25 * np.log10(MAX_EXPOSURES) for f in "gri"}


def _frame():
    """Four SN Ia systems of seed 1: 0 and 2 kept and bright, 1 failed, 3 bright but not kept."""
    dm = distmod(np.array([0.2, 0.4, 0.3, 0.5]))
    return pd.DataFrame({
        "sn_class": "Ia", "seed": 1, "weight": [4.0, 0.0, 2.0, 2.0], "weight_sis": [3.0, 1.0, 2.0, 2.0],
        "failed": [False, True, False, False], "kept": [True, False, True, False],
        "num_images": [2, 0, 4, 2], "mu_total": [3.0, np.nan, 8.0, 5.0],
        "z_source": [0.3, 0.9, 0.5, 1.5], "window_truncated": [False, False, True, False],
        "z_lens": [0.2, 0.4, 0.3, 0.5],
        "peak_mag_g": [np.inf, np.inf, dm[2] - 21.0, dm[3] - 21.0],
        "peak_mag_r": [dm[0] - 21.0, np.inf, np.inf, np.inf],
        "peak_mag_i": [np.inf, np.inf, np.inf, np.inf]})


def _ten_rows():
    """Ten rows whose only kept and bright systems are the first two, of weights 3 and 1."""
    bright = _frame().iloc[[0, 2]].assign(weight=[3.0, 1.0])
    return pd.concat([bright, *[_frame().iloc[[1, 3]]] * 4], ignore_index=True)


def _half(mu):
    """A survival function that is 0.5 everywhere and never switches to its tail."""
    return np.full(np.shape(mu), 0.5)


_half.mu_t = np.inf


def _peak(limit, mu_needed, mu_total):
    """The lensed peak of a system of total magnification ``mu_total`` that needs ``mu_needed`` to reach
    ``limit``."""
    return limit + 2.5 * np.log10(mu_needed) - 2.5 * np.log10(mu_total)


def test_effective_sample_size():
    assert effective_sample_size(np.array([1.0, 1.0, 1.0, 1.0])) == pytest.approx(4.0)
    assert effective_sample_size(np.array([4.0, 0.0, 2.0, 2.0])) == pytest.approx(64.0 / 24.0)
    assert effective_sample_size(np.zeros(3)) == 0.0


def test_summary_of_one_class():
    s = summarise(_frame())
    assert (s["n"], s["n_failed"], s["n_truncated"]) == (4, 1, 1)
    assert s["failed_share"] == pytest.approx(1.0 / 8.0) and s["kept_fraction"] == pytest.approx(0.5)
    assert s["ess_all"] == pytest.approx(64.0 / 24.0) and s["ess_kept"] == pytest.approx(36.0 / 20.0)
    assert s["n_bright"] == 2 and s["ess_bright"] == pytest.approx(36.0 / 20.0)
    assert s["lensed_rate_per_1000deg2"] == pytest.approx(0.30462 * 2.0, rel=1e-4)
    assert s["kept_rate_per_1000deg2"] == pytest.approx(0.30462 * 1.5, rel=1e-4)
    assert 0.3 <= s["z_source_q95_kept"] <= 0.5


def test_a_bright_system_passes_the_depth_and_the_magnitude_cut_in_one_filter():
    dm = float(distmod(0.44))                 # the g depth (21.63) lies above dm + M_CUT, the i depth (21.27) below
    assert M_CUT == -20.5
    frame = _frame().iloc[[0]].assign(z_lens=0.44, peak_mag_r=np.inf)
    # g is brighter than its depth but fails the cut; i passes the cut but is fainter than its depth.
    split = frame.assign(peak_mag_g=dm + M_CUT + 0.05, peak_mag_i=dm + M_CUT - 0.05)
    assert summarise(split)["n_bright"] == 0
    assert summarise(split.assign(peak_mag_g=dm + M_CUT - 0.05))["n_bright"] == 1


def test_the_written_summary_reports_the_failure_gate_and_what_ess_bright_bounds(tmp_path):
    path = tmp_path / "Ia_seed1_reduced.parquet"
    _frame().to_parquet(path)
    out = tmp_path / "summary.md"
    write_summary([path], out)
    text = out.read_text()
    assert "| Ia |" in text and "Failure gate: FAIL" in text      # 12.5% of the proxy rate failed
    assert "| ess_kept | n_bright | ess_bright |" in text and "upper bound" in text


def test_no_reduced_file_is_an_error(tmp_path):
    with pytest.raises(FileNotFoundError, match="no reduced tables"):
        write_summary([], tmp_path / "summary.md")
    with pytest.raises(SystemExit):
        main(["--run-dir", str(tmp_path), "--out", str(tmp_path / "summary.md")])
    assert not (tmp_path / "summary.md").exists()


def _write(path, frame):
    frame.to_parquet(path)
    return [path]


def test_the_plain_draw_is_compared_on_the_comparison_class_only(tmp_path):
    tilted = _write(tmp_path / "tilted.parquet", _frame())
    other = _frame().assign(sn_class="II", weight=100.0)
    plain = _write(tmp_path / "plain.parquet", pd.concat([_frame().assign(weight=1.0), other], ignore_index=True))
    write_summary(tilted, tmp_path / "summary.md", plain_paths=plain)
    text = (tmp_path / "summary.md").read_text()
    assert f"| plain | {0.30462 * 1.0:.4g} |" in text              # the II rows' weight of 100 is left out


def test_a_zero_combined_standard_error_does_not_divide_by_zero(tmp_path):
    flat = _frame().assign(weight=1.0)
    tilted = _write(tmp_path / "tilted.parquet", flat)
    plain = _write(tmp_path / "plain.parquet", flat)
    write_summary(tilted, tmp_path / "summary.md", plain_paths=plain)
    assert "the combined standard error is 0" in (tmp_path / "summary.md").read_text()


def test_a_missing_comparison_class_is_named(tmp_path):
    tilted = _write(tmp_path / "tilted.parquet", _frame().assign(sn_class="II"))
    plain = _write(tmp_path / "plain.parquet", _frame())
    with pytest.raises(ValueError, match="no Ia rows in the tilted tables"):
        write_summary(tilted, tmp_path / "summary.md", plain_paths=plain)


def test_the_magnification_survival_is_the_pool_then_a_mu_minus_two_tail():
    pool = np.arange(1.0, 1001.0)                         # tail fraction 10 / 1000 = 0.01
    survival = magnification_survival(pool)
    mu_t = np.quantile(pool, 0.99)
    assert survival.mu_t == pytest.approx(mu_t)          # the magnification it switches to the tail at
    assert survival(500.0) == pytest.approx(0.5)
    assert survival(mu_t) == pytest.approx(np.count_nonzero(pool > mu_t) / 1000.0)
    assert survival(2 * mu_t) == pytest.approx(0.01 / 4)
    assert survival(np.array([500.0, 2 * mu_t])) == pytest.approx([0.5, 0.01 / 4])


def test_the_tail_fraction_is_kept_between_half_a_percent_and_a_half():
    for size in (20, 10):                                 # 10 / 20 = 0.5, and 10 / 10 is lowered to 0.5
        pool = np.arange(1.0, size + 1.0)
        assert magnification_survival(pool)(2 * np.quantile(pool, 0.5)) == pytest.approx(0.5 / 4)
    pool = np.arange(1.0, 4001.0)                         # 10 / 4000 is raised to 0.005
    assert magnification_survival(pool)(2 * np.quantile(pool, 0.995)) == pytest.approx(0.005 / 4)


def test_the_survival_of_a_non_finite_magnification_or_of_an_empty_pool_is_zero():
    survival = magnification_survival(np.arange(1.0, 1001.0))
    assert survival(np.nan) == 0.0 and survival(np.inf) == 0.0
    empty = magnification_survival(np.array([]))
    assert empty(0.5) == 0.0 and empty(np.array([0.5, 2.0, np.inf])).tolist() == [0.0, 0.0, 0.0]


def test_the_marginalised_probability_is_the_survival_of_the_smallest_needed_magnification():
    survival = magnification_survival(np.arange(1.0, 1001.0))    # S(50.5) = 0.95, S(100.5) = 0.9, S(200.5) = 0.8
    far, near = 0.6, 0.2
    assert M_CUT + distmod(far) > max(_DEPTH.values())    # a far lens: the limit is the depth
    assert M_CUT + distmod(near) < min(_DEPTH.values())   # a near lens: the limit is the absolute-magnitude cut
    cut = float(M_CUT + distmod(near))
    frame = pd.DataFrame({
        # 0 is brighter than the depth unlensed; 1 failed; 2 has no finite peak; 3 needs less in r than in g;
        # 4 is near and needs 100.5 to reach the cut in i (but less than 40 to reach the i depth).
        "num_images": [2, 0, 2, 4, 2],
        "mu_total": [10.0, 0.0, 5.0, 4.0, 3.0],
        "z_lens": [far, far, far, far, near],
        "peak_mag_g": [_peak(_DEPTH["g"], 0.5, 10.0), 18.0, np.inf, _peak(_DEPTH["g"], 200.5, 4.0), np.inf],
        "peak_mag_r": [np.inf, 18.0, np.inf, _peak(_DEPTH["r"], 50.5, 4.0), np.inf],
        "peak_mag_i": [np.inf, np.inf, np.inf, np.inf, _peak(cut, 100.5, 3.0)],
    })
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        p = marginalised_bright_probability(frame, survival)
    assert isinstance(p, np.ndarray) and p.tolist() == pytest.approx([1.0, 0.0, 0.0, 0.95, 0.9])


def test_the_bright_rate_its_error_and_the_top_share():
    s = summarise(_ten_rows())
    keys = list(s)
    after = keys[keys.index("ess_bright") + 1:keys.index("ess_bright") + 8]
    assert after == ["top_share_bright", "bright_rate_per_1000deg2", "bright_rate_se", "bright_rate_marg",
                     "bright_rate_marg_se", "ess_bright_marg", "marg_tail_share"]
    assert s["n"] == 10 and s["n_bright"] == 2
    assert s["bright_rate_per_1000deg2"] == pytest.approx(SR_PER_1000_DEG2 * 4.0 / 10.0)
    assert s["bright_rate_se"] == pytest.approx(SR_PER_1000_DEG2 * np.sqrt((10.0 - 16.0 / 10.0) / 9.0 / 10.0))
    assert s["top_share_bright"] == pytest.approx(0.75)
    dark = summarise(_ten_rows().assign(kept=False))
    assert np.isnan(dark["top_share_bright"])
    assert dark["bright_rate_per_1000deg2"] == 0.0 and dark["bright_rate_se"] == 0.0
    assert summarise(_frame().iloc[[0]])["bright_rate_se"] == 0.0


def test_the_marginalised_rate_needs_a_survival_function():
    marginalised = ("bright_rate_marg", "bright_rate_marg_se", "ess_bright_marg", "marg_tail_share")
    assert all(np.isnan(summarise(_ten_rows())[k]) for k in marginalised)
    s = summarise(_ten_rows(), survival=_half)
    # p = 0.5 for every system with images and a finite peak, kept or not: y = 1.5, 0.5 and four times 1.0.
    assert s["bright_rate_marg"] == pytest.approx(SR_PER_1000_DEG2 * 6.0 / 10.0)
    assert s["bright_rate_marg_se"] == pytest.approx(SR_PER_1000_DEG2 * np.sqrt((6.5 - 36.0 / 10.0) / 9.0 / 10.0))
    assert s["ess_bright_marg"] == pytest.approx(36.0 / 6.5)
    nothing = summarise(_ten_rows(), survival=magnification_survival(np.array([])))   # a marginalised rate of 0
    assert nothing["ess_bright_marg"] == 0.0 and np.isnan(nothing["marg_tail_share"])


def test_the_tail_share_is_the_part_of_the_marginalised_rate_that_needs_more_than_the_switching_point():
    survival = magnification_survival(np.arange(1.0, 1001.0))
    mu_t = survival.mu_t                                  # 990.01; S(50.5) = 0.95 and S(2 mu_t) = 0.01 / 4
    # Two far systems (the limit is the g depth): one needs 50.5, one needs 2 mu_t; y = 1 * 0.95 and 1140 * 0.0025.
    frame = _frame().iloc[[0, 0]].assign(
        weight=[1.0, 1140.0], z_lens=0.6, mu_total=4.0, peak_mag_r=np.inf,
        peak_mag_g=[_peak(_DEPTH["g"], 50.5, 4.0), _peak(_DEPTH["g"], 2 * mu_t, 4.0)])
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        s = summarise(frame, survival)
    assert s["bright_rate_marg"] == pytest.approx(SR_PER_1000_DEG2 * 3.8 / 2.0)
    assert s["marg_tail_share"] == pytest.approx(2.85 / 3.8)
    assert summarise(frame.iloc[[0]], survival)["marg_tail_share"] == 0.0


def test_the_convergence_table_doubles_the_seeds_and_ends_with_all_of_them():
    sizes = {10: 4, 20: 2, 30: 4, 40: 1, 50: 3}
    frame = pd.concat([_frame().iloc[:sizes[s]].assign(seed=s) for s in (30, 50, 10, 40, 20)], ignore_index=True)
    table = convergence(frame, _half)
    assert list(table.columns) == _CONVERGENCE_COLUMNS
    assert table["seeds"].tolist() == [1, 2, 4, 5] and table["n"].tolist() == [4, 6, 11, 14]
    first = summarise(frame[frame["seed"] == 10], _half)
    assert table["bright_rate_per_1000deg2"].iloc[0] == pytest.approx(first["bright_rate_per_1000deg2"])
    assert table["bright_rate_marg"].iloc[-1] == pytest.approx(summarise(frame, _half)["bright_rate_marg"])
    one = convergence(_frame(), _half)
    assert one["seeds"].tolist() == [1] and one["n"].tolist() == [4]


def test_the_written_summary_ends_with_the_convergence_of_the_identifiable_rate(tmp_path):
    paths = []
    for sn_class, scale in (("Ia", 1.0), ("II", 10.0)):
        for seed in (1, 2):
            frame = _frame().assign(sn_class=sn_class, seed=seed, mu_total=_frame()["mu_total"] * scale * seed)
            paths += _write(tmp_path / f"{sn_class}_seed{seed}_reduced.parquet", frame)
    out = tmp_path / "summary.md"
    write_summary(paths, out)
    text = out.read_text()
    assert ("| ess_bright | top_share_bright | bright_rate_per_1000deg2 | bright_rate_se | bright_rate_marg "
            "| bright_rate_marg_se | ess_bright_marg | marg_tail_share | lensed_rate_per_1000deg2 |") in text
    heading = text.index("## Convergence of the identifiable rate")
    assert text.index("Failure gate: FAIL") < heading < text.index("### Ia") < text.index("### II")
    assert text.count("| " + " | ".join(_CONVERGENCE_COLUMNS) + " |") == 2
    assert text.index("### II") < text.index("How to read this") and "have not been drawn yet" in text
    reading = text.split("How to read this")[1]
    assert "a single drawn system is inflating the direct estimate" in reading
    # What the marginalised rate rests on, said truthfully (not "beyond the pooled sample", not "one image's peak").
    assert "rests on that law and not on drawn systems" in reading and "marg_tail_share" in reading
    assert "peak flux scales in proportion to its total magnification" in reading
    assert "beyond the pooled sample" not in text and "one image's peak" not in text
    assert "the upper bound on the identifiable ones defined above" in reading
    assert "divided by the number of simulated systems" in reading and "by several times its error" in reading
    assert "so it understates the uncertainty of that estimate" in reading and "most likely means" in reading
    cells = [c.strip() for line in text.splitlines() if line.startswith("|") for c in line.split("|")]
    assert "nan" not in cells                              # the survival function was passed
    # The pool holds the magnifications of both classes, not only of the class summarised.
    df = pd.concat([pd.read_parquet(p) for p in paths], ignore_index=True)
    with_images = df[df["num_images"] > 0]
    ia = df[df["sn_class"] == "Ia"]
    pooled = summarise(ia, magnification_survival(with_images["mu_total"]))["bright_rate_marg"]
    alone = summarise(ia, magnification_survival(with_images.loc[with_images["sn_class"] == "Ia", "mu_total"]))
    assert f"{pooled:.4g}" != f"{alone['bright_rate_marg']:.4g}"
    assert f"| {pooled:.4g} |" in next(line for line in text.splitlines() if line.startswith("| Ia |"))


def test_the_plain_draw_is_not_part_of_the_magnification_pool(tmp_path):
    tilted = _write(tmp_path / "tilted.parquet", _frame())
    plain = _write(tmp_path / "plain.parquet", _frame().assign(mu_total=1000.0))
    write_summary(tilted, tmp_path / "alone.md")
    write_summary(tilted, tmp_path / "compared.md", plain_paths=plain)
    alone, compared = ((tmp_path / name).read_text() for name in ("alone.md", "compared.md"))
    assert alone.split("Failure gate")[1] == compared.split("Failure gate")[1]
    assert alone.split("\n\n")[0] == compared.split("\n\n")[0]  # the main table


def _write_recorded(path, frame, **record):
    """Write ``frame`` to ``path`` with ``record`` as the JSON values of its schema metadata."""
    table = pa.Table.from_pandas(frame, preserve_index=False)
    metadata = {**(table.schema.metadata or {}), **{k.encode(): json.dumps(v).encode() for k, v in record.items()}}
    pq.write_table(table.replace_schema_metadata(metadata), path)
    return [path]


def test_the_summary_states_the_luminosity_function_model_of_each_class(tmp_path):
    paths = _write_recorded(tmp_path / "Ia_seed1_reduced.parquet", _frame())          # no record: vincenzi21
    paths += _write_recorded(tmp_path / "IIn_seed1_reduced.parquet", _frame().assign(sn_class="IIn"),
                             lf_model="goldstein19")
    write_summary(paths, tmp_path / "summary.md")
    lines = (tmp_path / "summary.md").read_text().splitlines()
    assert "| class | lf_model |" in "\n".join(lines)
    assert any(line.startswith("| Ia | vincenzi21 |") for line in lines)
    assert any(line.startswith("| IIn | goldstein19 |") for line in lines)


def test_the_summary_refuses_a_class_that_mixes_luminosity_function_models(tmp_path):
    paths = _write_recorded(tmp_path / "IIn_seed1_reduced.parquet", _frame().assign(sn_class="IIn"))
    paths += _write_recorded(tmp_path / "IIn_seed2_reduced.parquet", _frame().assign(sn_class="IIn", seed=2),
                             lf_model="goldstein19")
    with pytest.raises(ValueError, match="IIn.*lf_model"):
        write_summary(paths, tmp_path / "summary.md")
    assert not (tmp_path / "summary.md").exists()
    # A table without the key counts as vincenzi21, so it may be mixed with one that records it.
    _write_recorded(tmp_path / "IIn_seed2_reduced.parquet", _frame().assign(sn_class="IIn", seed=2),
                    lf_model="vincenzi21")
    write_summary(paths, tmp_path / "summary.md")


# A magnification-bounded run.

BOUNDED = {"sampling": "mu_bounded", "mu_cap": 30.0, "mu_margin_mag": 1.5, "mu_floor": 3.0, "m_cut": -20.5,
           "deepest_depth": {"g": 21.6326, "r": 21.4026, "i": 21.2726}}
NOT_DEFINED = ["ess_all", "ess_kept", "bright_rate_marg", "bright_rate_marg_se", "ess_bright_marg", "marg_tail_share",
               "lensed_rate_per_1000deg2", "lensed_rate_se", "kept_rate_per_1000deg2", "z_source_q95_kept"]


def _cells(text, first):
    """The cells of the first table row of ``text`` that starts with ``| first |``, keyed by the header."""
    lines = text.splitlines()
    row = next(i for i, line in enumerate(lines) if line.startswith(f"| {first} |"))
    header = next(lines[i] for i in range(row, -1, -1) if lines[i].startswith("| class |") or lines[i].startswith("| seeds |"))
    return dict(zip([c.strip() for c in header.strip("|").split("|")], [c.strip() for c in lines[row].strip("|").split("|")]))


def test_a_bounded_class_writes_what_it_cannot_estimate_as_not_available(tmp_path):
    paths = _write_recorded(tmp_path / "Ia_seed1_reduced.parquet", _ten_rows(), **BOUNDED)
    write_summary(paths, tmp_path / "summary.md")
    text = (tmp_path / "summary.md").read_text()
    cells = _cells(text, "Ia")
    assert all(cells[key] == "n/a" for key in NOT_DEFINED)
    assert cells["bright_rate_per_1000deg2"] == f"{SR_PER_1000_DEG2 * 4.0 / 10.0:.4g}" and cells["n_bright"] == "2"
    assert cells["ess_bright"] != "n/a" and cells["top_share_bright"] == "0.75" and cells["n_failed"] == "4"
    assert "not available" in text and "no source positions of low magnification" in text
    assert any(line.startswith("| Ia | vincenzi21 | mu_bounded |") for line in text.splitlines())
    convergence = _cells(text, "1")
    assert convergence["bright_rate_per_1000deg2"] != "n/a" and convergence["bright_rate_marg"] == "n/a"
    assert convergence["marg_tail_share"] == "n/a" and "Failure gate: FAIL" in text


def test_a_caustic_summary_says_nothing_of_a_bound(tmp_path):
    write_summary(_write_recorded(tmp_path / "Ia_seed1_reduced.parquet", _ten_rows()), tmp_path / "summary.md")
    text = (tmp_path / "summary.md").read_text()
    assert "n/a" not in text and "no source positions of low magnification" not in text


def test_the_magnification_pool_leaves_out_the_bounded_classes(tmp_path):
    caustic = _write_recorded(tmp_path / "Ia_seed1_reduced.parquet", _frame())
    bounded = _write_recorded(tmp_path / "II_seed1_reduced.parquet", _frame().assign(sn_class="II", mu_total=1000.0),
                              **BOUNDED)
    write_summary(caustic, tmp_path / "alone.md")
    write_summary(caustic + bounded, tmp_path / "both.md")
    alone, both = ((tmp_path / name).read_text() for name in ("alone.md", "both.md"))
    assert _cells(alone, "Ia")["bright_rate_marg"] == _cells(both, "Ia")["bright_rate_marg"] != "n/a"


@pytest.mark.parametrize("bounded_side", ["tilted", "plain"])
def test_the_tilted_versus_plain_comparison_is_not_available_for_a_bounded_run(tmp_path, bounded_side):
    tilted = _write_recorded(tmp_path / "tilted.parquet", _frame(), **(BOUNDED if bounded_side == "tilted" else {}))
    plain = _write_recorded(tmp_path / "plain.parquet", _frame(), **(BOUNDED if bounded_side == "plain" else {}))
    write_summary(tilted, tmp_path / "summary.md", plain_paths=plain)
    text = (tmp_path / "summary.md").read_text()
    assert "Tilted versus plain draw" in text and "| plain |" not in text and "Difference:" not in text
    comparison = text.split("Tilted versus plain draw")[1].split("\n\n")[0]
    assert "not available" in comparison and "magnification-bounded" in comparison


def test_the_summary_refuses_a_class_that_mixes_sampling_modes(tmp_path):
    paths = _write_recorded(tmp_path / "Ia_seed1_reduced.parquet", _frame())
    paths += _write_recorded(tmp_path / "Ia_seed2_reduced.parquet", _frame().assign(seed=2), **BOUNDED)
    with pytest.raises(ValueError, match="Ia.*sampling"):
        write_summary(paths, tmp_path / "summary.md")
    assert not (tmp_path / "summary.md").exists()


def test_the_summary_states_and_guards_the_reddening_recalibration(tmp_path):
    paths = _write_recorded(tmp_path / "Ia_seed1_reduced.parquet", _frame(), sfd_recalibration=0.86)
    write_summary(paths, tmp_path / "summary.md")
    text = (tmp_path / "summary.md").read_text()
    assert "| class | lf_model | sampling | sfd_recalibration |" in text and "| Ia | vincenzi21 | caustic | 0.86 |" in text
    paths += _write_recorded(tmp_path / "Ia_seed2_reduced.parquet", _frame().assign(seed=2))   # no record: 1.0
    with pytest.raises(ValueError, match="Ia.*sfd_recalibration"):
        write_summary(paths, tmp_path / "other.md")
