"""The total magnification of the systems identified under the reference strategy: weighted 16/50/84% quantiles of
mu_total per class and for all classes, each system weighted by its contribution to the identification rate. Backs the
"Magnifications" paragraph of docs/pilot/pilot-results.md. Run from the repository root as
`PYTHONPATH=src python docs/pilot/analysis/identified_magnifications.py`, with runs/pilot and runs/pilot_report.
"""

import math

import numpy as np
import pandas as pd

from ztf_iv_forecasts import report
from ztf_iv_forecasts.identify import Cuts
from ztf_iv_forecasts.rates import SAMPLE_COLUMNS, ReducedSample, evaluate_strategy, weighted_quantile
from ztf_iv_forecasts.reduced_io import load_reduced
from ztf_iv_forecasts.strategies import REFERENCE

# One detection brighter than the cut, the rule when the pilot report and its note were made (the default
# of identify.Cuts is now 3), so that this script still reproduces the numbers the note quotes.
CUTS = Cuts(min_brighter_than_cut=1)

table = pd.read_parquet("runs/pilot_report/strategy_table.parquet")
ref = table[(table["slice"] == "cadence_only") & (table["label"] == REFERENCE.label())]
files = report._reduced_files("runs/pilot")
all_mu, all_w = [], []
for cls, paths in files.items():
    frame = load_reduced(paths, columns=list(SAMPLE_COLUMNS) + ["mu_total", "num_images"])
    sample = ReducedSample.from_frame(frame)
    mu_kept = frame["mu_total"].to_numpy(dtype=float)[frame["kept"].to_numpy(dtype=bool)]
    # The report's own random stream for this class and seed 1, so the identified systems are the table's.
    result = evaluate_strategy(sample, REFERENCE, report._class_rng(1, cls), n_realisations=4, cuts=CUTS)
    table_rate = float(ref[ref["sn_class"] == cls]["rate"].iloc[0])
    per_system = np.bincount(result.dt_groups, weights=result.dt_weights, minlength=len(mu_kept))
    hit = per_system > 0
    q = [weighted_quantile(mu_kept[hit], per_system[hit], p) for p in (0.16, 0.5, 0.84)]
    print(f"{cls}: rate {result.rate:.6g} (table {table_rate:.6g}); identified systems {hit.sum()}; "
          f"mu_total weighted q16/q50/q84 = {q[0]:.3g} / {q[1]:.3g} / {q[2]:.3g}; "
          f"unweighted median {np.median(mu_kept[hit]) if hit.any() else math.nan:.3g}")
    all_mu.append(mu_kept[hit])
    all_w.append(per_system[hit])
mu, w = np.concatenate(all_mu), np.concatenate(all_w)
q = [weighted_quantile(mu, w, p) for p in (0.16, 0.5, 0.84)]
print(f"all: identified systems {len(mu)}; mu_total weighted q16/q50/q84 = {q[0]:.3g} / {q[1]:.3g} / {q[2]:.3g}")
