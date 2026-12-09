import numpy as np
import pandas as pd
import pytest

from ztf_iv_forecasts.pilot_report import effective_sample_size, summarise, write_summary


def _frame():
    return pd.DataFrame({
        "sn_class": "Ia", "weight": [4.0, 0.0, 2.0, 2.0], "weight_sis": [3.0, 1.0, 2.0, 2.0],
        "failed": [False, True, False, False], "kept": [True, False, True, False],
        "z_source": [0.3, 0.9, 0.5, 1.5], "window_truncated": [False, False, True, False]})


def test_effective_sample_size():
    assert effective_sample_size(np.array([1.0, 1.0, 1.0, 1.0])) == pytest.approx(4.0)
    assert effective_sample_size(np.array([4.0, 0.0, 2.0, 2.0])) == pytest.approx(64.0 / 24.0)
    assert effective_sample_size(np.zeros(3)) == 0.0


def test_summary_of_one_class():
    s = summarise(_frame())
    assert (s["n"], s["n_failed"], s["n_truncated"]) == (4, 1, 1)
    assert s["failed_share"] == pytest.approx(1.0 / 8.0) and s["kept_fraction"] == pytest.approx(0.5)
    assert s["ess_all"] == pytest.approx(64.0 / 24.0) and s["ess_kept"] == pytest.approx(36.0 / 20.0)
    assert s["lensed_rate_per_1000deg2"] == pytest.approx(0.30462 * 2.0, rel=1e-4)
    assert s["kept_rate_per_1000deg2"] == pytest.approx(0.30462 * 1.5, rel=1e-4)
    assert 0.3 <= s["z_source_q95_kept"] <= 0.5


def test_the_written_summary_reports_the_failure_gate(tmp_path):
    path = tmp_path / "Ia_seed1_reduced.parquet"
    _frame().to_parquet(path)
    out = tmp_path / "summary.md"
    write_summary([path], out)
    text = out.read_text()
    assert "| Ia |" in text and "Failure gate: FAIL" in text      # 12.5% of the proxy rate failed
