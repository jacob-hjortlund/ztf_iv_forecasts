"""The rules of the magnification-bounded sampling of source positions.

In a magnification-bounded run (the default of ``build_setup``; ``mu_bounded=False`` draws in the
caustics instead) the lens node draws each
system's source position uniformly where the total magnification is at least ``mu_min``, a minimum set
from the supernova's unlensed peak magnitudes before the position is drawn:

1. ``needed_magnification``: ``mu_need``, the smallest total magnification at which the system could be
   bright enough for the deepest strategy and the absolute-magnitude cut, the minimum over the filters
   of ``10 ** (0.4 * (m_unl_f - lim_f))`` with the limits of ``magnitude_limits``.
2. ``bounded_mu_min``: ``mu_min = min(MU_CAP, mu_need / 10 ** (0.4 * mu_margin_mag))``, or NaN (the
   source drawn inside the caustics, as in the default mode) where that is below ``MU_FLOOR`` or not
   finite. The margin ``mu_margin_mag`` is a run option, at least ``conditions.MIN_MARGIN_MAG``, and
   ``MU_MARGIN_MAG``, that smallest margin of 0.5 mag, by default: a smaller margin draws more systems in
   a region and spends more of each region's draws where the system is bright, but leaves less room for
   a brightening ``--class-mag-shift`` in the report (a margin m allows shifts down to
   -(m - MIN_MARGIN_MAG) mag, so the default allows none).

A system needs ``mu_total >= mu_need`` to be bright in some filter, since its lensed peak is at most
``mu_total`` times its unlensed one, so a draw that leaves out the positions below ``mu_min`` loses no
identifiable system as long as the margin covers the noise and the approximations of the unlensed
peaks. The summary (``pilot_report``) computes the same ``mu_need`` from simulated peaks.

Only numpy and the light modules are imported, so that the simulation and the post-processing share
these definitions without the simulation stack.
"""

import numpy as np

from ztf_iv_forecasts.conditions import DEEPEST_DEPTH, FILTERS, M_CUT, MIN_MARGIN_MAG
from ztf_iv_forecasts.cosmology import distmod

# The largest minimum magnification of a region, the author's instruction: a trial on 30 of this
# project's lens systems found the traced regions exact to about 1% up to a minimum of 10, single
# systems' contours off by up to 20% at 30 (with an unbiased Monte Carlo area), and degraded regions
# at 100 and above.
MU_CAP = 30.0
# The default margin, in magnitudes, by which mu_min lies below the needed magnification, so that noise
# and the approximations of the unlensed peaks cannot push an identifiable system under the bound: the
# smallest margin allowed, conditions.MIN_MARGIN_MAG (0.5 mag), the author's choice of 10 December 2026.
# In the pilot the noise needed about 0.2 mag of a margin. With this default the report accepts no
# brightening --class-mag-shift on a bounded sample; a run may choose a larger margin.
MU_MARGIN_MAG = MIN_MARGIN_MAG
# The smallest mu_min of a magnification region: below about 2 the region would not be bounded, and at
# 3 the trial's regions were exact. A system whose mu_min would be lower is drawn in caustic mode.
MU_FLOOR = 3.0

_DEEPEST_DEPTH = np.array([DEEPEST_DEPTH[f] for f in FILTERS])


def magnitude_limits(z_lens) -> np.ndarray:
    """The faintest peak magnitude in each of g, r and i at which a system can still pass both the
    deepest stacked depth and the absolute-magnitude cut: ``min(DEEPEST_DEPTH_f, M_CUT + distmod(z_lens))``,
    with shape ``np.shape(z_lens) + (3,)``."""
    lens_distmod = distmod(np.asarray(z_lens, dtype=float))[..., np.newaxis]
    return np.minimum(_DEEPEST_DEPTH, M_CUT + lens_distmod)


def needed_magnification(unlensed_peak_mags, z_lens) -> np.ndarray:
    """``mu_need``: the smallest total magnification at which a system would be bright in some filter.

    ``unlensed_peak_mags`` are the unlensed peak AB magnitudes in g, r and i (last axis), and
    ``z_lens`` the lens redshift (the other axes). The result is the minimum over the filters of
    ``10 ** (0.4 * (m_unl_f - lim_f))`` with ``lim_f`` from ``magnitude_limits``; a non-finite
    magnitude (no flux in that filter) needs an infinite magnification, so a system without a finite
    peak gets ``inf``.
    """
    peaks = np.asarray(unlensed_peak_mags, dtype=float)
    peaks = np.where(np.isfinite(peaks), peaks, np.inf)
    return (10.0 ** (0.4 * (peaks - magnitude_limits(z_lens)).min(axis=-1)))[()]


def check_mu_margin(mu_margin_mag):
    """Raise ValueError unless the margin ``mu_margin_mag`` (mag) is finite and at least
    ``conditions.MIN_MARGIN_MAG``."""
    if not (np.isfinite(mu_margin_mag) and mu_margin_mag >= MIN_MARGIN_MAG):
        raise ValueError(f"mu_margin_mag must be finite and at least {MIN_MARGIN_MAG} mag, got {mu_margin_mag}: "
                         "a smaller margin leaves the noise at the detection and magnitude limits no room.")


def bounded_mu_min(mu_need, mu_margin_mag=MU_MARGIN_MAG) -> np.ndarray:
    """``mu_min = min(MU_CAP, mu_need / 10 ** (0.4 * mu_margin_mag))``, or NaN where that is below
    ``MU_FLOOR`` or ``mu_need`` is not finite; NaN means that the system is drawn in caustic mode.

    Raises ValueError for a margin that ``check_mu_margin`` refuses.
    """
    check_mu_margin(mu_margin_mag)
    mu_need = np.asarray(mu_need, dtype=float)
    finite = np.isfinite(mu_need)
    mu_min = np.minimum(MU_CAP, np.where(finite, mu_need, 0.0) / 10.0 ** (0.4 * mu_margin_mag))
    return np.where(finite & (mu_min >= MU_FLOOR), mu_min, np.nan)[()]


def system_bound(peak_mag_g, peak_mag_r, peak_mag_i, lens_redshift, mu_margin_mag=MU_MARGIN_MAG):
    """The bound of each system from its unlensed peak magnitudes in g, r and i and its lens redshift,
    with the margin ``mu_margin_mag``: ``(mu_need, mu_min, estimate_mc_area)``, with ``estimate_mc_area``
    true exactly where ``mu_min`` is set (finite), so that a system drawn in a magnification region gets
    a Monte Carlo area."""
    peaks = np.stack([np.asarray(m, dtype=float) for m in (peak_mag_g, peak_mag_r, peak_mag_i)], axis=-1)
    mu_need = needed_magnification(peaks, lens_redshift)
    mu_min = bounded_mu_min(mu_need, mu_margin_mag)
    return mu_need, mu_min, np.isfinite(mu_min)


def bound_settings(mu_margin_mag=MU_MARGIN_MAG) -> dict:
    """What a magnification-bounded run's metadata records about its bound: ``mu_cap``, the margin it
    used ``mu_margin_mag``, ``mu_floor``, the absolute-magnitude cut ``m_cut`` and the deepest depth per
    filter ``deepest_depth``. Raises ValueError for a margin that ``check_mu_margin`` refuses."""
    check_mu_margin(mu_margin_mag)
    return {"mu_cap": MU_CAP, "mu_margin_mag": float(mu_margin_mag), "mu_floor": MU_FLOOR, "m_cut": M_CUT,
            "deepest_depth": dict(DEEPEST_DEPTH)}
