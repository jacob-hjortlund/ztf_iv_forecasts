"""Per system drawn in a magnification region, the rate of multiply imaged source positions whose total
magnification is at least that system's own ``mu_min``, bounded run against the pilot on the same seeds.

Written by the session's controller on 10 December 2026; its output on the complete paired run backs the
sentence on the region weights in the paired validation paragraph of the design document's "Amendments
of 2026-12-10". It is the most direct test of those weights: the bounded run samples exactly these
positions (each row weighted with its Monte Carlo area; multiply imaged rows only), while the pilot
samples the whole caustic region of the same system (rows matched on seed and sample_id), so there the
rate is the weight of the rows with ``mu_total >= mu_min``. Each line gives the number of region
systems, the pilot rows above their bounds, the ratio bounded over pilot with its paired standard
error, and the ratio with the contour area in place of the Monte Carlo area; for all region systems,
then by range of ``mu_min`` (the last range holds the systems at the cap of 30).

Run from the repository root, with the pilot directory and the bounded directory (it reads
``Ia_seed*_reduced.parquet`` in each, the pilot's for the bounded run's seeds):

    PYTHONPATH=src python docs/pilot/analysis/mu_bounded_own_bound.py runs/pilot runs/mu_bounded_paired
"""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd

parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
parser.add_argument("pilot_dir", type=Path, help="directory of the pilot's reduced tables (runs/pilot)")
parser.add_argument("bounded_dir", type=Path, help="directory of the bounded run's SN Ia reduced tables")
args = parser.parse_args()
cols = ["seed", "sample_id", "weight", "mu_total", "num_images", "failed"]


def load(d, extra=()):
    f = [pd.read_parquet(p, columns=cols + list(extra)) for p in sorted(Path(d).glob("Ia_seed*_reduced.parquet"))]
    return pd.concat(f, ignore_index=True).sort_values(["seed", "sample_id"], kind="stable").reset_index(drop=True)


b = load(args.bounded_dir, ["mu_min", "area_arcsec2", "area_contour_arcsec2"])
p = load(args.pilot_dir, ["area_arcsec2"])
p = p[p.seed.isin(b.seed.unique())].reset_index(drop=True)
assert (b[["seed", "sample_id"]].to_numpy() == p[["seed", "sample_id"]].to_numpy()).all()
n = len(b)
mu_min = b.mu_min.to_numpy(float)
region = np.isfinite(mu_min)
yb = np.where(region & (b.num_images >= 2) & ~b.failed, b.weight, 0.0)
yp = np.where(region & (p.mu_total >= np.where(region, mu_min, np.inf)) & ~p.failed, p.weight, 0.0)
yb_c = np.where(region & (b.num_images >= 2) & ~b.failed, b.weight * b.area_contour_arcsec2 / b.area_arcsec2, 0.0)


def line(label, sel):
    xb, xp, xc = np.where(sel, yb, 0.0), np.where(sel, yp, 0.0), np.where(sel, yb_c, 0.0)
    mb, mp, mc = xb.mean(), xp.mean(), xc.mean()
    d = xb - xp
    sd = d.std(ddof=1) / np.sqrt(n)
    print(f"{label:>22}: {int(sel.sum()):5d} systems | pilot rows above the bound {int((xp > 0).sum()):5d} | bounded/pilot "
          f"{mb / mp:.3f} +- {sd / mp:.3f} (paired) | with the contour area instead {mc / mp:.3f}")


line("all region systems", region)
for lo, hi in ((3, 5), (5, 10), (10, 20), (20, 30), (30, 30.0001)):
    line(f"mu_min in [{lo}, {hi:g})", region & (mu_min >= lo) & (mu_min < hi))
