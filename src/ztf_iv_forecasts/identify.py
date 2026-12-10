"""Detection and identification of a lensed supernova, and the efficiency of its spectroscopic follow-up.

A light curve has shape (E, 3): E nights, each observed in g, then r, then i, so flattening it
in C order puts its epochs in time order. Only numpy and the shared constants are imported, so
the post-processing can run without the simulation stack.
"""

import math
from dataclasses import dataclass

import numpy as np

from ztf_iv_forecasts.conditions import FILTERS, M_CUT
from ztf_iv_forecasts.noise import flux_to_mag

N_FILTERS = len(FILTERS)
# Spans are compared with this tolerance, so that two epochs exactly min_span_days apart count.
SPAN_TOLERANCE_DAYS = 1e-6


@dataclass(frozen=True)
class Cuts:
    """The detection and identification cuts, and the spectroscopic selection.

    An epoch is a detection when flux / sigma > ``snr``. A system is identified at the first detection
    at which the detections so far number at least ``min_detections``, cover at least ``min_filters``
    filters, span at least ``min_span_days`` days and include at least ``min_brighter_than_cut``
    detections brighter than ``m_cut`` at the lens distance modulus (measured magnitude minus the lens
    distance modulus below ``m_cut``, in any filter). ``min_brighter_than_cut`` is 3 by default (the
    author's choice of 10 December 2026); 1 is the rule before it existed, and 0 switches the
    magnitude requirement off. ``spec_s`` and ``spec_m0`` set the spectroscopic efficiency (``eps_spec``).
    """

    snr: float = 5.0
    min_detections: int = 5
    min_filters: int = 2
    min_span_days: float = 5.0
    m_cut: float = M_CUT
    min_brighter_than_cut: int = 3
    spec_s: float = 4.5
    spec_m0: float = 19.5


def identify_one(times, flux, sigma, distmod_lens, cuts=Cuts()) -> tuple[float, float]:
    """(t_identify, m_peak_obs) for one system, with `times`, `flux` and `sigma` of shape (E, 3).

    The reference implementation: a plain loop over the epochs in time order. An epoch is a
    detection when its flux and sigma are finite and flux / sigma > cuts.snr. The system is
    identified at the first detection at which the detections so far number at least
    min_detections, cover at least min_filters filters, span at least min_span_days and include at
    least min_brighter_than_cut brighter than m_cut at the lens distance modulus (0 asks for none).
    t_identify is NaN if that never happens; m_peak_obs is the brightest magnitude over all
    detections, inf if there is none.
    """
    times = np.asarray(times, dtype=float).ravel()
    flux = np.asarray(flux, dtype=float).ravel()
    sigma = np.asarray(sigma, dtype=float).ravel()
    mag = flux_to_mag(flux)
    n_detections, filters, t_first, n_bright = 0, set(), None, 0
    t_identify, m_peak = math.nan, math.inf
    for epoch in range(flux.size):
        f, s = flux[epoch], sigma[epoch]
        if not (math.isfinite(f) and math.isfinite(s) and f / s > cuts.snr):
            continue
        n_detections += 1
        filters.add(epoch % N_FILTERS)
        if t_first is None:
            t_first = times[epoch]
        n_bright += bool(mag[epoch] - distmod_lens < cuts.m_cut)
        m_peak = min(m_peak, mag[epoch])
        if (
            math.isnan(t_identify)
            and n_detections >= cuts.min_detections
            and len(filters) >= cuts.min_filters
            and times[epoch] - t_first >= cuts.min_span_days - SPAN_TOLERANCE_DAYS
            and n_bright >= cuts.min_brighter_than_cut
        ):
            t_identify = times[epoch]
    return float(t_identify), float(m_peak)


def _first(mask):
    """The first index along axis 1 where `mask` holds, or the length of that axis where it never does."""
    return np.where(mask.any(axis=1), mask.argmax(axis=1), mask.shape[1])


def identify_batch(times, flux, sigma, distmod_lens, cuts=Cuts()) -> tuple[np.ndarray, np.ndarray]:
    """(t_identify, m_peak_obs) for S systems; agrees exactly with `identify_one`.

    `flux` and `sigma` have shape (S, E, 3), `times` (S, E, 3) or (E, 3) and `distmod_lens` (S,).
    S = 0 gives empty results, and E = 0 leaves every system unidentified with no detection.
    The count, filter and brightness conditions (at least min_detections detections, min_filters
    filters and min_brighter_than_cut detections brighter than m_cut so far) only ever turn from false
    to true as detections accumulate, so each is found as the first epoch from which it holds; the
    system is identified at the first detection at or after all three whose span from the first
    detection is long enough.
    """
    flux = np.asarray(flux, dtype=float)
    shape = flux.shape
    n_systems, n_epochs = shape[0], shape[1] * shape[2]
    if n_epochs == 0:  # no nights: nothing is detected
        return np.full(n_systems, np.nan), np.full(n_systems, np.inf)
    times = np.broadcast_to(np.asarray(times, dtype=float), shape).reshape(n_systems, n_epochs)
    sigma = np.asarray(sigma, dtype=float).reshape(n_systems, n_epochs)
    flux = flux.reshape(n_systems, n_epochs)
    distmod_lens = np.asarray(distmod_lens, dtype=float).reshape(n_systems, 1)

    detected = np.isfinite(flux) & np.isfinite(sigma)
    snr = np.divide(flux, sigma, out=np.zeros(flux.shape), where=detected)
    detected &= snr > cuts.snr
    del snr

    mag = np.full(flux.shape, np.inf)
    mag[detected] = flux_to_mag(flux[detected])
    m_peak = mag.min(axis=1)
    mag -= distmod_lens  # the absolute magnitude at the lens redshift; inf where not detected
    from_bright = _first(np.cumsum(mag < cuts.m_cut, axis=1, dtype=np.int32) >= cuts.min_brighter_than_cut)
    del mag

    from_count = _first(np.cumsum(detected, axis=1, dtype=np.int32) >= cuts.min_detections)

    epoch = np.arange(n_epochs)
    per_filter = detected.reshape(shape)
    first_in_filter = _first(per_filter) * N_FILTERS + np.arange(N_FILTERS)  # (S, 3) flat epoch, >= n_epochs if never
    n_filters = np.zeros(flux.shape, dtype=np.int8)
    for k in range(N_FILTERS):
        n_filters += epoch >= first_in_filter[:, k, None]
    from_filters = _first(n_filters >= cuts.min_filters)
    del n_filters

    ready = np.maximum(np.maximum(from_count, from_filters), from_bright)
    t_first = np.take_along_axis(times, detected.argmax(axis=1)[:, None], axis=1)
    identified = detected & (epoch >= ready[:, None])
    identified &= times - t_first >= cuts.min_span_days - SPAN_TOLERANCE_DAYS
    at = _first(identified)

    t_identify = np.full(n_systems, np.nan)
    hit = at < n_epochs
    t_identify[hit] = times[hit, at[hit]]
    return t_identify, m_peak


def eps_spec(m_peak_obs, cuts=Cuts()) -> np.ndarray:
    """The efficiency of spectroscopic follow-up at observed peak magnitude `m_peak_obs`; 0 where it is inf."""
    m = np.asarray(m_peak_obs, dtype=float)
    eps = np.zeros(m.shape)
    seen = ~np.isposinf(m)
    eps[seen] = 1.0 / (1.0 + np.exp(cuts.spec_s * (m[seen] - cuts.spec_m0)))
    return eps
