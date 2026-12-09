import numpy as np
import pandas as pd
import pytest

from ztf_iv_forecasts.cosmology import distmod
from ztf_iv_forecasts.pilot_report import M_CUT, effective_sample_size, main, summarise, write_summary


def _frame():
    """Four SN Ia systems: 0 and 2 kept and bright, 1 failed, 3 bright but not kept."""
    dm = distmod(np.array([0.2, 0.4, 0.3, 0.5]))
    return pd.DataFrame({
        "sn_class": "Ia", "weight": [4.0, 0.0, 2.0, 2.0], "weight_sis": [3.0, 1.0, 2.0, 2.0],
        "failed": [False, True, False, False], "kept": [True, False, True, False],
        "z_source": [0.3, 0.9, 0.5, 1.5], "window_truncated": [False, False, True, False],
        "z_lens": [0.2, 0.4, 0.3, 0.5],
        "peak_mag_g": [np.inf, np.inf, dm[2] - 21.0, dm[3] - 21.0],
        "peak_mag_r": [dm[0] - 21.0, np.inf, np.inf, np.inf],
        "peak_mag_i": [np.inf, np.inf, np.inf, np.inf]})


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
