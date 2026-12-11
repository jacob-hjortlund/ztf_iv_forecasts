"""Record the report table of a small synthetic set of samples, as the code at commit 6d29f97 builds it.

This script wrote ``table_6d29f97.json`` next to it, run once on the package source of commit 6d29f97
(before the spectroscopic before-peak rate and its columns were added), from the repository root:

    PYTHONPATH=src python tests/data/record_table.py

``tests/test_recorded_table.py`` builds the same table with the current code and checks that every
column of the record keeps its name, its place and, row by row, its value exactly. The script refuses to
write unless the tracked source of the imported ``ztf_iv_forecasts`` package is that of commit 6d29f97
(``git diff`` against that commit shows nothing), since on any other code it would overwrite the record
with that code's table.

The samples (``samples()``) are three classes of synthetic systems near the detection threshold and the
absolute-magnitude cut, peaking on different nights, with nights missing at random and as many rows not
kept as kept, so that every rate, its spectroscopic share, the lead times and their bootstrap depend on
the random draws. ``build_table`` evaluates them with ``SLICES`` (the reference strategy among them, a
strategy that leaves telescope time unused, a strategy in both slices) and ``BUILD``.
"""

import json
import subprocess
from pathlib import Path

import numpy as np
import pandas as pd

from ztf_iv_forecasts import report
from ztf_iv_forecasts.conditions import FILTERS
from ztf_iv_forecasts.noise import mag_to_flux
from ztf_iv_forecasts.rates import ReducedSample
from ztf_iv_forecasts.strategies import REFERENCE, Strategy

# The commit whose table the record holds.
RECORD_COMMIT = "6d29f97423b7fa65b26d8ae42ee6633282233fad"
RECORD = Path(__file__).with_name("table_6d29f97.json")
# Kept systems per class; each class has as many rows that are not kept.
KEPT = {"Ia": 40, "II": 30, "IIn": 24}
SLICES = {
    "first": [REFERENCE, Strategy((1, 1, 1), (1, 1, 1), False), Strategy((2, 2, 2), (1, 1, 1), True)],
    "second": [Strategy((4, 4, 4), (2, 2, 2), False), Strategy((7, 7, 7), (1, 1, 1), False), REFERENCE],
}
BUILD = {"seed": 20261211, "n_realisations": 3, "chunk_size": 16}


def _frame(sn_class, n_kept, rng) -> pd.DataFrame:
    rows = []
    for _ in range(n_kept):
        n_nights, offset = int(rng.integers(20, 60)), int(rng.integers(0, 10))
        peak_night, peak_mag = rng.uniform(3.0, 35.0), rng.uniform(18.6, 20.6)
        curves = {}
        for f in FILTERS:
            flux = mag_to_flux(peak_mag + rng.uniform(-0.3, 0.3) + 0.008 * (np.arange(n_nights) - peak_night) ** 2)
            flux[rng.uniform(size=n_nights) < 0.1] = np.nan
            curves[f"flux_{f}"] = flux.tolist()
        rows.append({"sn_class": sn_class, "kept": True, "weight": rng.exponential(1.0), "night0": 60300 + offset,
                     **curves, "t_peak": 60300.0 + offset + peak_night, "z_lens": rng.uniform(0.2, 0.32)})
    rows += [{"sn_class": sn_class, "kept": False, "weight": 1.0, "night0": -1, "flux_g": [], "flux_r": [],
              "flux_i": [], "t_peak": 60310.0, "z_lens": 0.3}] * n_kept
    return pd.DataFrame(rows)


def samples() -> dict[str, ReducedSample]:
    """The synthetic samples, the same on every call."""
    rng = np.random.default_rng(1211)
    return {sn_class: ReducedSample.from_frame(_frame(sn_class, n_kept, rng)) for sn_class, n_kept in KEPT.items()}


def plain(value):
    """A table value as JSON keeps it exactly: a tuple as a list, numpy scalars as Python's."""
    if isinstance(value, (tuple, list, np.ndarray)):
        return [plain(v) for v in value]
    if isinstance(value, (bool, np.bool_)):
        return bool(value)
    if isinstance(value, (int, np.integer)):
        return int(value)
    if isinstance(value, (float, np.floating)):
        return float(value)
    return value


def main():
    package = Path(report.__file__).resolve().parent
    same = subprocess.run(["git", "diff", "--quiet", RECORD_COMMIT, "--", "."], cwd=package).returncode == 0
    if not same:
        raise SystemExit(f"refusing to write {RECORD.name}: the source of the ztf_iv_forecasts package imported here "
                         f"({package}) differs from commit {RECORD_COMMIT}, or git cannot compare it. The record "
                         "holds the table of the code at that commit, which the tests compare later code against.")
    table = report.build_table(samples(), SLICES, **BUILD)
    record = {"commit": RECORD_COMMIT[:7], "build_table": BUILD, "columns": list(table.columns),
              "rows": [[plain(v) for v in row] for row in table.itertuples(index=False)]}
    RECORD.write_text(json.dumps(record, indent=1) + "\n")
    print(RECORD)


if __name__ == "__main__":
    main()
