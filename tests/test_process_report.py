"""scripts/process_report.py, the report with its evaluations spread over worker processes, gives the
threaded report's table, the columns of the spectroscopic before-peak rate included."""

import json
import os
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd

from ztf_iv_forecasts.conditions import FILTERS
from ztf_iv_forecasts.noise import mag_to_flux
from ztf_iv_forecasts.report import COLUMNS, main

ROOT = Path(__file__).resolve().parents[1]


def _write(path, sn_class, seed, n, rng):
    """`n` kept systems near the detection threshold, peaking on different nights, and as many not kept."""
    rows = []
    for _ in range(n):
        offset, peak_night, peak_mag = int(rng.integers(0, 10)), rng.uniform(3.0, 30.0), rng.uniform(18.8, 20.6)
        flux = mag_to_flux(peak_mag + 0.01 * (np.arange(40) - peak_night) ** 2).tolist()
        rows.append({"sn_class": sn_class, "kept": True, "weight": rng.exponential(1.0), "night0": 60300 + offset,
                     **{f"flux_{f}": flux for f in FILTERS}, "t_peak": 60300.0 + offset + peak_night,
                     "z_lens": rng.uniform(0.2, 0.32)})
    rows += [{"sn_class": sn_class, "kept": False, "weight": 1.0, "night0": -1, "flux_g": [], "flux_r": [],
              "flux_i": [], "t_peak": 60310.0, "z_lens": 0.3}] * n
    pd.DataFrame(rows).to_parquet(path / f"{sn_class}_seed{seed}_reduced.parquet")


def test_the_process_report_gives_the_threaded_reports_table(tmp_path):
    reduced = tmp_path / "reduced"
    reduced.mkdir()
    rng = np.random.default_rng(12)
    for sn_class, seed, n in (("Ia", 1, 20), ("Ia", 2, 15), ("IIn", 1, 18), ("II", 1, 12)):
        _write(reduced, sn_class, seed, n, rng)
    args = ["--reduced", str(reduced), "--seed", "3", "--slices", "cadence_only", "--n-realisations", "2",
            "--chunk-size", "7", "--num-jobs", "3"]
    main([*args, "--out", str(tmp_path / "threads")])
    env = os.environ | {"PYTHONPATH": str(ROOT / "src")}
    subprocess.run([sys.executable, str(ROOT / "scripts" / "process_report.py"), *args,
                    "--out", str(tmp_path / "processes")], cwd=tmp_path, env=env, check=True, capture_output=True)
    threads, processes = (pd.read_parquet(tmp_path / d / "strategy_table.parquet") for d in ("threads", "processes"))
    assert list(processes.columns) == list(threads.columns) == COLUMNS and len(processes) == 11 * 4
    for column in ("cadence", "exposures"):
        assert processes[column].map(tuple).tolist() == threads[column].map(tuple).tolist()
    others = [c for c in COLUMNS if c not in ("cadence", "exposures")]
    pd.testing.assert_frame_equal(processes[others], threads[others], check_exact=True)
    assert (threads["rate_spec_before_peak"] > 0).any() and threads["dt_spec_q50_se"].notna().any()
    meta = json.loads((tmp_path / "processes" / "report_meta.json").read_text())
    assert meta["evaluated_with"].startswith("scripts/process_report.py") and meta["table_rows"] == 11 * 4
