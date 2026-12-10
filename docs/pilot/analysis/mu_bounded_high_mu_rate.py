"""The rate of multiply imaged systems above a total magnification of 30, 50, 100 and 300, bounded run
against the pilot, for one class.

Written by the session's controller on 10 December 2026; it backs the bounded-over-pilot ratios of the
rates above a magnification of 30, 50 and 100 in the paired validation paragraph of the design document's
"Amendments of 2026-12-10" (which leaves out the line above 300, where the pilot has a single system). A magnification-bounded run samples these systems completely (every
minimum magnification is at most 30), so the two runs estimate the same rate. Each line gives both
rates (the mean weight per simulated system, in yr^-1 sr^-1, of the multiply imaged, solved systems
above the magnification) with their standard errors, numbers of systems and effective sample sizes,
the ratio bounded over pilot and the difference in combined standard errors.

Run from the repository root, with the class, the pilot directory and the bounded directory (it reads
``<class>_seed*_reduced.parquet`` in each):

    PYTHONPATH=src python docs/pilot/analysis/mu_bounded_high_mu_rate.py Ia runs/pilot runs/mu_bounded_paired
"""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd

COLS = ["weight", "mu_total", "num_images", "failed", "seed"]


def load(directory, sn_class, extra=()):
    paths = sorted(Path(directory).glob(f"{sn_class}_seed*_reduced.parquet"))
    return pd.concat([pd.read_parquet(p, columns=COLS + list(extra)) for p in paths], ignore_index=True)


def rate(df, x):
    y = np.where((df.mu_total >= x) & (df.num_images >= 2) & ~df.failed, df.weight, 0.0)
    n = len(y)
    mean, se = y.mean(), y.std(ddof=1) / np.sqrt(n)
    ess = y.sum() ** 2 / (y**2).sum() if y.any() else 0.0
    return mean, se, ess, int((y > 0).sum())


parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
parser.add_argument("sn_class", help="the supernova class, e.g. Ia")
parser.add_argument("pilot_dir", type=Path, help="directory of the pilot's reduced tables (runs/pilot)")
parser.add_argument("bounded_dir", type=Path, help="directory of the bounded run's reduced tables")
args = parser.parse_args()
cls = args.sn_class
pilot = load(args.pilot_dir, cls)
b = load(args.bounded_dir, cls, extra=["mu_min"])
print(f"== {cls}: pilot {len(pilot)} systems, bounded {len(b)} systems "
      f"({int(b.mu_min.notna().sum())} in a region)")
for x in (30, 50, 100, 300):
    mp, sp, ep, kp = rate(pilot, x)
    mb, sb, eb, kb = rate(b, x)
    z = (mb - mp) / np.hypot(sp, sb)
    print(f"  mu >= {x:>3}: pilot {mp:.4e} +- {sp:.1e} (n {kp}, ess {ep:.0f}) | bounded {mb:.4e} +- {sb:.1e} "
          f"(n {kb}, ess {eb:.0f}) | ratio {mb / mp:.3f} +- {mb / mp * np.hypot(sp / mp, sb / mb):.3f} | {z:+.2f} s.e.")
