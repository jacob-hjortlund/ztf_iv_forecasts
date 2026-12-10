"""The magnification-bounded SN Ia run on the pilot's own seeds against the pilot, system by system.

Written by the session's controller on 10 December 2026; its output on the complete run (seeds 1 to 8,
16,000 systems) backs the paired validation paragraph of the design document's "Amendments of
2026-12-10". Rows are matched on (seed, sample_id). A system the bounded run drew in caustic mode
repeats the pilot's draw, so the two runs differ only in the systems drawn in a magnification region.

It prints: whether the sources, lenses and caustic-mode draws repeat the pilot's; the bounded run's
failed and singly imaged rows, Monte Carlo over contour areas, ``n_draws`` and ``mu_total / mu_min``;
the bright rate of both runs and the pilot's magnification-marginalised estimate (pooled over the
magnifications of every pilot class), with paired differences, overall and split into region and
caustic-mode systems; the reference strategy's identified, before-peak and spectroscopic rates of both
runs (the report's random stream for SN Ia and seed 1, four realisations), the paired difference and
the gain in effective sample; the identified rate by total magnification; where the variance of the
bounded run's identified rate sits (by sampling mode and by needed magnification); and per-seed rates.

Run from the repository root, with the pilot directory (``Ia_seed<n>_reduced.parquet`` and the
reduced tables of every class, whose magnifications form the pool) and the bounded directory
(``Ia_seed<n>_reduced.parquet`` for the same seeds):

    PYTHONPATH=src python docs/pilot/analysis/mu_bounded_paired.py runs/pilot runs/mu_bounded_paired
"""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from ztf_iv_forecasts.conditions import SN_CLASSES, SR_PER_1000_DEG2
from ztf_iv_forecasts.pilot_report import (
    _bright,
    _magnification_pool,
    _needed_magnification,
    _probability,
    magnification_survival,
)
from ztf_iv_forecasts.identify import Cuts
from ztf_iv_forecasts.rates import SAMPLE_COLUMNS, ReducedSample, evaluate_strategy
from ztf_iv_forecasts.strategies import REFERENCE

# One detection brighter than the cut, the rule when the pilot report and this comparison were made (the
# default of identify.Cuts is now 3), so that this script still reproduces the numbers the design quotes.
CUTS = Cuts(min_brighter_than_cut=1)

parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
parser.add_argument("pilot_dir", type=Path, help="directory of the pilot's reduced tables (runs/pilot)")
parser.add_argument("bounded_dir", type=Path, help="directory of the bounded run's SN Ia reduced tables")
args = parser.parse_args()
pilot_dir, bounded_dir = args.pilot_dir, args.bounded_dir
EXTRA = ["seed", "sample_id", "mu_total", "num_images", "failed", "z_source", "sigma_vd", "area_arcsec2",
         "peak_mag_g", "peak_mag_r", "peak_mag_i"]
COLS = list(dict.fromkeys(list(SAMPLE_COLUMNS) + EXTRA))


def seed_of(path):
    return int(path.name.split("seed")[1].split("_")[0])


def load(paths, extra=()):
    frames = [pd.read_parquet(p, columns=COLS + list(extra)) for p in paths]
    return pd.concat(frames, ignore_index=True).sort_values(["seed", "sample_id"], kind="stable").reset_index(drop=True)


bounded_paths = sorted(bounded_dir.glob("Ia_seed*_reduced.parquet"), key=seed_of)
seeds = [seed_of(p) for p in bounded_paths]
pilot_paths = [pilot_dir / f"Ia_seed{s}_reduced.parquet" for s in seeds]
b = load(bounded_paths, extra=["mu_min", "area_contour_arcsec2", "n_draws"])
p = load(pilot_paths)
assert (b[["seed", "sample_id"]].to_numpy() == p[["seed", "sample_id"]].to_numpy()).all()
n = len(b)
region = np.isfinite(b["mu_min"].to_numpy(float))
print(f"seeds {seeds}; {n} systems; region {region.sum()} ({region.mean():.4f}), caustic {(~region).sum()}")

# 1. Are the sources and lenses the same, and the caustic-mode draws the pilot's?
for col in ("z_source", "z_lens", "sigma_vd"):
    same = np.isclose(b[col], p[col], rtol=1e-12, atol=0)
    print(f"  {col}: identical in {same.sum()} of {n} rows")
for label, sel in (("caustic", ~region), ("region", region)):
    same_mu = np.isclose(b["mu_total"], p["mu_total"], rtol=1e-9, atol=0, equal_nan=True)[sel]
    same_n = (b["num_images"] == p["num_images"]).to_numpy()[sel]
    print(f"  {label}: mu_total identical in {same_mu.sum()} of {sel.sum()}, num_images identical in {same_n.sum()}")
dm = (b["peak_mag_r"] - p["peak_mag_r"]).to_numpy(float)[~region]
dm = dm[np.isfinite(dm)]
print(f"  caustic rows, peak_mag_r bounded - pilot: median {np.median(dm):+.4f}, 5-95% {np.quantile(dm, 0.05):+.4f} to "
      f"{np.quantile(dm, 0.95):+.4f} (the recalibrated reddening brightens)")

# 2. The bounded run's own diagnostics.
failed = b["failed"].to_numpy(bool)
single = (b["num_images"].to_numpy() == 1) & ~failed
ok = region & ~failed
ratio = (b["area_arcsec2"] / b["area_contour_arcsec2"]).to_numpy(float)[ok]
mu_ratio = (b["mu_total"] / b["mu_min"]).to_numpy(float)[ok]
print(f"failed {failed.sum()} (region {(failed & region).sum()}); singly imaged {single.sum()} (kept {(single & b['kept']).sum()}); "
      f"pilot failed {p['failed'].sum()}")
print(f"mc_area / contour area: median {np.median(ratio):.4f}, mean {ratio.mean():.4f}, range {ratio.min():.3f} to {ratio.max():.3f}")
print(f"n_draws in regions: median {np.median(b['n_draws'][ok]):.0f}, 99% {np.quantile(b['n_draws'][ok], 0.99):.0f}, max {b['n_draws'][ok].max()}")
print(f"mu_total / mu_min in regions: min {mu_ratio.min():.4f}; at the cap: {(b['mu_min'] == 30).sum()}")


def stat(x, sel=None):
    """SR times the mean over all n rows of x (zeroed outside sel), and its standard error."""
    y = x if sel is None else np.where(sel, x, 0.0)
    return SR_PER_1000_DEG2 * y.mean(), SR_PER_1000_DEG2 * y.std(ddof=1) / np.sqrt(len(y))


def ess(x, sel=None):
    y = x if sel is None else np.where(sel, x, 0.0)
    return y.sum() ** 2 / (y**2).sum() if y.any() else 0.0


def compare(name, xb, xp, reference=None):
    print(f"-- {name} (per 1000 deg2 per year)")
    for label, sel in (("all", None), ("region systems", region), ("caustic systems", ~region)):
        vb, eb = stat(xb, sel)
        vp, ep = stat(xp, sel)
        d = xb - xp if sel is None else np.where(sel, xb - xp, 0.0)
        vd, ed = SR_PER_1000_DEG2 * d.mean(), SR_PER_1000_DEG2 * d.std(ddof=1) / np.sqrt(n)
        print(f"   {label:>15}: bounded {vb:.4f} +- {eb:.4f} (ess {ess(xb, sel):.1f}) | pilot {vp:.4f} +- {ep:.4f} "
              f"(ess {ess(xp, sel):.1f}) | paired difference {vd:+.4f} +- {ed:.4f} ({vd / ed if ed > 0 else 0:+.2f} s.e.)")
        if reference is not None:
            vr, er = stat(reference, sel)
            z = (vb - vr) / np.hypot(eb, er)
            print(f"   {'':>15}  pilot, marginalised over magnification: {vr:.4f} +- {er:.4f} | bounded - marginalised "
                  f"{vb - vr:+.4f} ({z:+.2f} s.e.), ratio {vb / vr:.3f} +- {vb / vr * np.hypot(eb / vb, er / vr):.3f}")


# 3. Bright systems: direct in both, and the pilot's marginalised estimate as a low-noise reference.
wb, wp = b["weight"].to_numpy(float), p["weight"].to_numpy(float)
bright_b = np.where(b["kept"].to_numpy(bool) & _bright(b), wb, 0.0)
bright_p = np.where(p["kept"].to_numpy(bool) & _bright(p), wp, 0.0)
pool_paths = sorted(pilot_dir.glob("*_seed*_reduced.parquet"))
pool = pd.concat([pd.read_parquet(q, columns=["mu_total", "num_images"]) for q in pool_paths], ignore_index=True)
survival = magnification_survival(_magnification_pool(pool))
marg_p = wp * _probability(_needed_magnification(p), survival)
print(f"magnification pool: {len(pool)} pilot systems of all classes; tail from mu_t = {survival.mu_t:.1f}")
compare("bright rate", bright_b, bright_p, reference=marg_p)

# 4. The reference strategy, each run evaluated with the same generator, the report's for SN Ia and seed 1.
# Its draws follow the kept systems in order, which differ between the runs, so a system kept in both does not
# get the same phases and noise in both: the paired differences include independent realisations, not only
# the recalibrated reddening.
rng_seed = [1, SN_CLASSES.index("Ia")]


def contributions(df):
    sample = ReducedSample.from_frame(df[list(SAMPLE_COLUMNS)])
    res = evaluate_strategy(sample, REFERENCE, np.random.default_rng(rng_seed), cuts=CUTS)
    kept = np.flatnonzero(df["kept"].to_numpy(bool))
    full = np.zeros(len(df))
    full[kept] = np.bincount(res.dt_groups, weights=res.dt_weights, minlength=len(kept))
    return res, full * len(df)


res_b, cb = contributions(b)
res_p, cp = contributions(p)
print(f"reference strategy {REFERENCE.label()}: bounded {res_b.rate:.4f} +- {res_b.rate_se:.4f} "
      f"(ess {res_b.ess:.1f}, n identified {res_b.n_identified}, top share {res_b.top_share:.3f}) | pilot {res_p.rate:.4f} +- "
      f"{res_p.rate_se:.4f} (ess {res_p.ess:.1f}, n identified {res_p.n_identified}, top share {res_p.top_share:.3f})")
print(f"   before peak: bounded {res_b.rate_before_peak:.4f} +- {res_b.rate_before_peak_se:.4f} | pilot "
      f"{res_p.rate_before_peak:.4f} +- {res_p.rate_before_peak_se:.4f}")
print(f"   spectroscopic: bounded {res_b.rate_spec:.4f} +- {res_b.rate_spec_se:.4f} | pilot {res_p.rate_spec:.4f} +- {res_p.rate_spec_se:.4f}")
z = (res_b.rate - res_p.rate) / np.hypot(res_b.rate_se, res_p.rate_se)
print(f"   unpaired difference {res_b.rate - res_p.rate:+.4f} ({z:+.2f} combined s.e.); ess per system: bounded "
      f"{res_b.ess / n:.5f}, pilot {res_p.ess / n:.5f}, gain {res_b.ess / res_p.ess:.1f}x")
compare("identified rate, reference strategy", cb, cp)
mu_b = b["mu_total"].to_numpy(float)
mu_p = p["mu_total"].to_numpy(float)
for lo, hi in ((0, 10), (10, 30), (30, 100), (100, np.inf)):
    sb, sp = (mu_b >= lo) & (mu_b < hi), (mu_p >= lo) & (mu_p < hi)
    vb, eb = stat(cb, sb)
    vp, ep = stat(cp, sp)
    print(f"   identified rate from mu_total in [{lo}, {hi}): bounded {vb:.4f} +- {eb:.4f} ({int((cb[sb] > 0).sum())} systems) | "
          f"pilot {vp:.4f} +- {ep:.4f} ({int((cp[sp] > 0).sum())} systems)")

# 4b. Where the variance of the bounded sample's identified rate sits.
need_b = _needed_magnification(b)
x2 = cb**2
print("share of the bounded sample's sum of squared contributions to the identified rate (its variance):")
print(f"   region systems {x2[region].sum() / x2.sum():.3f}, caustic systems {x2[~region].sum() / x2.sum():.3f}")
for lo, hi in ((0, 6), (6, 12), (12, 30), (30, 120), (120, np.inf)):
    sel = (need_b >= lo) & (need_b < hi)
    print(f"   needed magnification in [{lo}, {hi}): variance share {x2[sel].sum() / x2.sum():.3f}, rate share "
          f"{cb[sel].sum() / cb.sum():.3f}, identified systems {int((cb[sel] > 0).sum())}")

# 5. Per seed.
for s in seeds:
    sel = (b["seed"] == s).to_numpy()
    k = sel.sum()
    print(f"   seed {s}: identified bounded {SR_PER_1000_DEG2 * cb[sel].sum() / k:.4f}, pilot {SR_PER_1000_DEG2 * cp[sel].sum() / k:.4f}; "
          f"bright bounded {SR_PER_1000_DEG2 * bright_b[sel].sum() / k:.4f}, pilot {SR_PER_1000_DEG2 * bright_p[sel].sum() / k:.4f}, "
          f"marginalised {SR_PER_1000_DEG2 * marg_p[sel].sum() / k:.4f}")
