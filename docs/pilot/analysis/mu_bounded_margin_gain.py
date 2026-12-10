"""Estimate, from the pilot, how the effective sample of bright systems would change under
magnification-bounded sampling, for several margins and floors of the bound (cap 30).

Written by the session's controller on 10 December 2026; it backs the table of estimated gains in the
design document's "Amendments of 2026-12-10" and the runbook.

Per system, with caustic-mode weight w, needed magnification mu_need and the pooled survival function S
of the total magnification (``pilot_report.magnification_survival`` over the magnifications of every
class): the bright rate is sum(w S(mu_need)). Drawing in a region mu >= mu_min multiplies the weight by
S(mu_min) and divides the chance of a bright draw by it, so the system's share of the variance,
w^2 S(mu_need), is multiplied by S(mu_min) (1 in caustic mode). The gain in effective sample per
simulated system is sum(w^2 S(need)) / sum(w^2 S(need) S(mu_min)). It prints, per class and setting,
the gain and in brackets the share of systems that would be drawn in a region, then each class's share
of the bright rate by needed magnification, then S at a few magnifications.

Run from the repository root (it reads ``<class>_seed*_reduced.parquet`` of every class in the pilot
directory, ``runs/pilot``):

    PYTHONPATH=src python docs/pilot/analysis/mu_bounded_margin_gain.py runs/pilot
"""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from ztf_iv_forecasts.conditions import SN_CLASSES
from ztf_iv_forecasts.pilot_report import _magnification_pool, _needed_magnification, magnification_survival

COLUMNS = ["weight", "mu_total", "num_images", "z_lens", "peak_mag_g", "peak_mag_r", "peak_mag_i", "failed"]
# (margin in mag, floor, cap) of each setting estimated.
SETTINGS = [(1.5, 3.0, 30.0), (1.0, 3.0, 30.0), (0.75, 3.0, 30.0), (0.5, 3.0, 30.0), (0.75, 2.0, 30.0),
            (0.5, 2.0, 30.0)]


def mu_min(need, margin, floor, cap):
    """The bound's minimum magnification for these settings, NaN where the system stays in caustic mode."""
    m = np.minimum(cap, need / 10 ** (0.4 * margin))
    return np.where(np.isfinite(need) & (m >= floor), m, np.nan)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("pilot_dir", type=Path, help="directory of the pilot's reduced tables (runs/pilot)")
    args = parser.parse_args(argv)
    frames = {c: pd.concat([pd.read_parquet(p, columns=COLUMNS)
                            for p in sorted(args.pilot_dir.glob(f"{c}_seed*_reduced.parquet"))], ignore_index=True)
              for c in SN_CLASSES}
    survival = magnification_survival(_magnification_pool(pd.concat(frames.values(), ignore_index=True)))

    print("gain in effective sample of bright systems per simulated system; in brackets the share of systems "
          "drawn in a region")
    print("class  " + "  ".join(f"m{m:g}/f{f:g}".rjust(14) for m, f, _ in SETTINGS)
          + "   share of bright rate by mu_need <6 / 6-12 / 12-30 / 30-120 / >120")
    for c, df in frames.items():
        need = _needed_magnification(df)
        ok = np.isfinite(need) & ~df["failed"].to_numpy(bool)
        w, need = df["weight"].to_numpy(float)[ok], need[ok]
        p = survival(need)
        base = (w**2 * p).sum()
        cells = []
        for margin, floor, cap in SETTINGS:
            mm = mu_min(need, margin, floor, cap)
            factor = np.where(np.isfinite(mm), survival(np.where(np.isfinite(mm), mm, 1.0)), 1.0)
            cells.append(f"{base / (w**2 * p * factor).sum():7.1f} [{np.isfinite(mm).mean():.2f}]".rjust(14))
        r = w * p
        edges = [0, 6, 12, 30, 120, np.inf]
        shares = [r[(need >= lo) & (need < hi)].sum() / r.sum() for lo, hi in zip(edges[:-1], edges[1:])]
        print(f"{c:6} " + "  ".join(cells) + "   " + " / ".join(f"{s:.2f}" for s in shares))
    print(f"S(3) = {survival(3.0):.3f}, S(6) = {survival(6.0):.3f}, S(12) = {survival(12.0):.4f}, "
          f"S(30) = {survival(30.0):.5f}")


if __name__ == "__main__":
    main()
