"""Rates, yields and the discovery lead time of one survey strategy for one supernova class.

A class's reduced table (see ``reduce.py``) is loaded into a ``ReducedSample``: the rate weights and
nightly light curves of its kept systems, and the number of all its systems. ``evaluate_strategy``
places each kept system at random in the strategy's cycle, adds noise, keeps the nights the strategy
observes and finds when the system is identified. The weighted outcomes give rates per 1000 deg^2
per year with their Monte Carlo errors, yields per year over the strategy's area and the distribution
of the lead time Δt_disc = t_peak - t_identify (days, positive when identified before the peak), also
for the spectroscopic sample, in which every identified system is weighted by its efficiency of
spectroscopic follow-up.
``paired_ratio`` compares two strategies' rates estimated on the same systems.

Only numpy and the light modules are imported, so the post-processing can run without the
simulation stack.
"""

import math
from dataclasses import dataclass

import numpy as np

from ztf_iv_forecasts.conditions import FILTERS, NIGHT_FRACTION, SR_PER_1000_DEG2
from ztf_iv_forecasts.cosmology import distmod
from ztf_iv_forecasts.identify import Cuts, eps_spec, identify_batch
from ztf_iv_forecasts.noise import noise_sigma
from ztf_iv_forecasts.strategies import PHASE_PERIOD, Strategy, observed

DT_QUANTILES = (0.16, 0.5, 0.84)
# Systems evaluated at once: about 70 MB of temporaries for light curves of 850 nights, at the speed of
# larger chunks. The chunks fix the order of the random draws, so a run records its chunk size.
CHUNK_SIZE = 500
# The columns of a reduced table that ``ReducedSample.from_frame`` uses.
SAMPLE_COLUMNS = ("sn_class", "kept", "weight", "night0", "t_peak", "z_lens") + tuple(f"flux_{f}" for f in FILTERS)
_NIGHT_FRACTION = np.array([NIGHT_FRACTION[f] for f in FILTERS])


@dataclass
class ReducedSample:
    """The kept systems of one class's reduced table, and ``n_total``, the number of all its systems.

    ``flux`` has shape (K, E, 3): each kept system's nightly noise-free flux (nJy) from its first
    night ``night0``, NaN where a night has no epoch in a filter and after the end of its light curve.
    """

    sn_class: str
    n_total: int
    weight: np.ndarray
    night0: np.ndarray
    flux: np.ndarray
    t_peak: np.ndarray
    distmod_lens: np.ndarray

    @classmethod
    def from_frame(cls, df) -> "ReducedSample":
        """The sample from a reduced table holding one class; it uses the columns ``SAMPLE_COLUMNS`` and
        ignores any other."""
        classes = df["sn_class"].unique()
        if len(classes) != 1:
            raise ValueError(f"a sample holds exactly one SN class, the frame has {len(classes)}: {list(classes)}")
        kept = df["kept"].to_numpy(dtype=bool)
        curves = [df[f"flux_{f}"].to_numpy()[kept] for f in FILTERS]
        lengths = np.fromiter(map(len, curves[0]), dtype=np.int64, count=len(curves[0]))
        n_nights = int(lengths.max(initial=0))
        flux = np.full((len(lengths), n_nights, len(FILTERS)), np.nan, dtype=np.float32)
        if flux.size:
            # In C order the True entries of in_curve follow the concatenated light curves, row by row.
            in_curve = np.arange(n_nights) < lengths[:, None]
            for k, curve in enumerate(curves):
                flux[..., k][in_curve] = np.concatenate(curve)
        return cls(
            sn_class=str(classes[0]),
            n_total=len(df),
            weight=df["weight"].to_numpy(dtype=float)[kept],
            night0=df["night0"].to_numpy(dtype=np.int64)[kept],
            flux=flux,
            t_peak=df["t_peak"].to_numpy(dtype=float)[kept],
            distmod_lens=distmod(df["z_lens"].to_numpy(dtype=float)[kept]),
        )


def _quantile_of_sorted(values, cum_weights, q) -> float:
    """The q quantile of `values` in ascending order, given their cumulative weights; NaN if none is positive."""
    total = cum_weights[-1]
    if not total > 0:
        return math.nan
    i = int(np.searchsorted(cum_weights, q * total, side="left"))
    return float(values[min(i, values.size - 1)])


def _values_and_weights(values, weights) -> tuple[np.ndarray, np.ndarray]:
    """`values` and `weights` as float arrays; ValueError if their shapes differ."""
    values = np.asarray(values, dtype=float)
    weights = np.asarray(weights, dtype=float)
    if values.shape != weights.shape:
        raise ValueError(f"weights has shape {weights.shape}, the values have shape {values.shape}")
    return values, weights


def weighted_quantile(values, weights, q) -> float:
    """The smallest value at which the weighted cumulative distribution of `values` reaches q.

    This is the inverted cumulative distribution (numpy's ``inverted_cdf`` method with weights).
    NaN when there are no values or no positive weight. ValueError if `values` and `weights` differ in
    shape.
    """
    values, weights = _values_and_weights(values, weights)
    if values.size == 0:
        return math.nan
    order = np.argsort(values)
    return _quantile_of_sorted(values[order], np.cumsum(weights[order]), q)


def weighted_quantile_errors(values, weights, qs, rng, n_boot=100, groups=None) -> list[float]:
    """The bootstrap standard errors of ``weighted_quantile`` at each of `qs`, from one set of resamplings.

    Each error is the sample standard deviation (ddof=1) of its quantile over the same `n_boot`
    resamplings with replacement. `groups` gives an integer label per value, and the independent units
    resampled are the groups: each resampling draws as many groups as there are distinct labels, and a
    group drawn k times brings all its values k times. Without `groups` every value is its own group.
    A resampling is drawn as the number of times each group is picked, which multiplies the weights of
    its values, so the values are sorted only once.

    Every error is NaN when fewer than two distinct groups carry positive weight (without `groups`:
    fewer than two values with positive weight): the quantiles then rest on one system, and the sample
    cannot tell how far they could be off. ValueError if `values`, `weights` and `groups` differ in shape.
    """
    values, weights = _values_and_weights(values, weights)
    n = values.size
    labels = np.arange(n) if groups is None else np.asarray(groups)
    if groups is not None and labels.shape != values.shape:
        raise ValueError(f"groups has shape {labels.shape}, the values have shape {values.shape}")
    if np.unique(labels[weights > 0]).size < 2:
        return [math.nan] * len(qs)
    order = np.argsort(values)
    values, weights = values[order], weights[order]
    if groups is None:
        group_of, n_groups = None, n
    else:
        _, group_of = np.unique(labels[order], return_inverse=True)  # each value's group, from 0
        n_groups = int(group_of.max()) + 1
    boot = np.empty((len(qs), n_boot))  # one row per quantile
    for b in range(n_boot):
        picks = np.bincount(rng.integers(0, n_groups, size=n_groups), minlength=n_groups)
        if group_of is not None:
            picks = picks[group_of]
        cum_weights = np.cumsum(weights * picks)
        boot[:, b] = [_quantile_of_sorted(values, cum_weights, q) for q in qs]
    # Measured from the first resampling, so that resamplings that all agree give exactly 0.
    return [float(np.std(row - row[0], ddof=1)) for row in boot]


def weighted_quantile_se(values, weights, q, rng, n_boot=100, groups=None) -> float:
    """The bootstrap standard error of ``weighted_quantile`` at one quantile `q`; see
    ``weighted_quantile_errors``, of which this is the one-quantile form."""
    return weighted_quantile_errors(values, weights, (q,), rng, n_boot, groups)[0]


def paired_ratio(contributions, reference, n_totals) -> tuple[float, float]:
    """The ratio of two rates estimated on the same systems, and its delta-method error over systems.

    For each class k, ``contributions[k]`` and ``reference[k]`` hold each of its kept systems'
    contributions α_ki and β_ki to the two rates: its weight times its probability, over the class's
    number of systems ``n_totals[k]`` (N_k); the systems that are not kept contribute 0 to both, and a
    scale common to every class cancels. With A = Σ_k Σ_i α_ki, B = Σ_k Σ_i β_ki, R = A / B and
    δ_ki = α_ki − R β_ki::

        se² = Σ_k [N_k / (N_k − 1)] · [Σ_i δ_ki² − (Σ_i δ_ki)² / N_k] / B²

    where the sums over i run over all N_k systems; a class with fewer than two systems adds nothing,
    as in ``_rate``. Both are NaN when B is 0. A rate compared with itself gives exactly (1, 0).
    """
    a = sum(float(np.sum(alpha)) for alpha in contributions)
    b = sum(float(np.sum(beta)) for beta in reference)
    if not b > 0:
        return math.nan, math.nan
    ratio = a / b
    variance = 0.0
    for alpha, beta, n in zip(contributions, reference, n_totals):
        if n < 2:
            continue
        delta = np.asarray(alpha, dtype=float) - ratio * np.asarray(beta, dtype=float)
        variance += n / (n - 1) * (float(delta @ delta) - float(delta.sum()) ** 2 / n)
    # Clipped at 0: rounding can leave a tiny negative variance when every δ is equal.
    return ratio, math.sqrt(max(variance, 0.0)) / b


@dataclass
class StrategyResult:
    """One strategy's outcome for one class.

    Rates are per 1000 deg^2 per year, with their Monte Carlo errors (``_se``); ``ess``,
    ``ess_spec`` and ``ess_before_peak`` are the effective sample sizes of the identification,
    spectroscopic and before-peak rates (0 when the rate is 0). ``n_identified`` is the number of
    systems identified in at least one realisation, and ``top_share`` the largest share of the
    identification rate that a single system carries (NaN when the rate is 0). Yields are per year
    over ``area_deg2``, with their errors, and NaN when the strategy leaves telescope time unused
    (``uses_budget`` false). ``dt_values`` holds Δt_disc (days) for every identified system and
    realisation, with ``dt_weights`` summing to the rate over SR_PER_1000_DEG2 and ``dt_groups``
    giving each entry's system, as its index among the sample's kept systems. ``dt_q16``, ``dt_q50``
    and ``dt_q84`` are the weighted quantiles of Δt_disc, with errors from a bootstrap over systems
    (NaN when fewer than two systems are identified).

    The spectroscopic sample weights every identified system and realisation by its efficiency of
    spectroscopic follow-up, ``dt_eps`` (``identify.eps_spec`` of its observed peak magnitude, one per
    entry of ``dt_values``). ``rate_spec_before_peak`` is the rate of the systems identified before peak,
    each so weighted, with its error, its effective sample size ``ess_spec_before_peak`` and its yield
    ``yield_spec_before_peak_per_year``; ``dt_spec_q16``, ``dt_spec_q50`` and ``dt_spec_q84`` are the
    quantiles of Δt_disc with the weights ``dt_weights * dt_eps``, with errors from a bootstrap over
    systems drawn after that of ``dt_q16`` to ``dt_q84``.
    """

    sn_class: str
    label: str
    cadence: tuple[int, int, int]
    exposures: tuple[float, float, float]
    staggered: bool
    area_deg2: float
    budget_used: float
    uses_budget: bool
    n_total: int
    rate: float
    rate_se: float
    rate_spec: float
    rate_spec_se: float
    rate_before_peak: float
    rate_before_peak_se: float
    ess: float
    ess_spec: float
    ess_before_peak: float
    n_identified: int
    top_share: float
    yield_per_year: float
    yield_per_year_se: float
    yield_spec_per_year: float
    yield_spec_per_year_se: float
    yield_before_peak_per_year: float
    yield_before_peak_per_year_se: float
    dt_q16: float
    dt_q50: float
    dt_q84: float
    dt_q16_se: float
    dt_q50_se: float
    dt_q84_se: float
    # Added with the spectroscopic before-peak rate; the report's table puts their columns after all the others.
    rate_spec_before_peak: float
    rate_spec_before_peak_se: float
    ess_spec_before_peak: float
    yield_spec_before_peak_per_year: float
    yield_spec_before_peak_per_year_se: float
    dt_spec_q16: float
    dt_spec_q50: float
    dt_spec_q84: float
    dt_spec_q16_se: float
    dt_spec_q50_se: float
    dt_spec_q84_se: float
    dt_values: np.ndarray
    dt_weights: np.ndarray
    dt_groups: np.ndarray
    dt_eps: np.ndarray


def _rate(weight, p, n_total) -> tuple[float, float, float]:
    """The rate, its Monte Carlo error and the effective sample size of x = weight * p over the kept
    systems, the n_total - K systems that are not kept having x = 0."""
    x = weight * p
    sum_x, sum_x2 = float(x.sum()), float((x * x).sum())
    rate = SR_PER_1000_DEG2 * sum_x / n_total
    if n_total < 2:
        rate_se = 0.0
    else:
        # Clipped at 0: rounding can leave a tiny negative variance when every x is equal.
        variance = max(sum_x2 - sum_x**2 / n_total, 0.0) / (n_total - 1)
        rate_se = SR_PER_1000_DEG2 * math.sqrt(variance) / math.sqrt(n_total)
    ess = sum_x**2 / sum_x2 if sum_x > 0 else 0.0
    return rate, rate_se, ess


def evaluate_strategy(
    sample: ReducedSample,
    strategy: Strategy,
    rng: np.random.Generator,
    *,
    n_realisations: int = 4,
    cuts: Cuts = Cuts(),
    mag_shift: float = 0.0,
    chunk_size: int = CHUNK_SIZE,
) -> StrategyResult:
    """Rates, yields and Δt_disc of `strategy` for the class in `sample`.

    Each realisation draws every kept system's phase in the strategy's cycle and the noise of every
    epoch from `rng`. `mag_shift` makes the whole class fainter by that many magnitudes. Systems are
    processed in chunks of at most `chunk_size`; the true flux, its noise and the epoch times of a
    chunk are computed once and shared by its realisations. `sample` is only read. The draws depend on
    the sample and `chunk_size` but not on `strategy`, so two strategies evaluated with generators in
    the same state give each system the same phases and standard-normal noise.

    Raises
    ------
    ValueError
        If `n_realisations` or `chunk_size` is less than 1.
    """
    if n_realisations < 1:
        raise ValueError(f"n_realisations must be at least 1, got {n_realisations}")
    if chunk_size < 1:
        raise ValueError(f"chunk_size must be at least 1, got {chunk_size}")
    n_kept, n_nights = sample.flux.shape[:2]
    brightness = 10.0 ** (-0.4 * mag_shift)
    # Per kept system, summed over realisations.
    identified = np.zeros(n_kept)
    spectroscopic = np.zeros(n_kept)
    before_peak = np.zeros(n_kept)
    spec_before_peak = np.zeros(n_kept)
    dt_values, dt_weights, dt_groups, dt_eps = [], [], [], []
    for start in range(0, n_kept, chunk_size):
        chunk = slice(start, min(start + chunk_size, n_kept))
        true_flux = np.multiply(sample.flux[chunk], brightness, dtype=float)
        sigma = noise_sigma(true_flux, strategy.exposures)
        nights = sample.night0[chunk, None] + np.arange(n_nights)
        times = nights[:, :, None] + _NIGHT_FRACTION
        for _ in range(n_realisations):
            phase = rng.integers(0, PHASE_PERIOD, size=nights.shape[0])
            seen = observed(strategy, nights, phase)
            flux = rng.standard_normal(true_flux.shape)
            flux *= sigma
            flux += true_flux
            flux[~seen] = np.nan
            t_identify, m_peak_obs = identify_batch(
                times, flux, np.where(seen, sigma, np.nan), sample.distmod_lens[chunk], cuts
            )
            hit = np.isfinite(t_identify)
            dt = sample.t_peak[chunk] - t_identify  # NaN where not identified, which is never > 0
            eps = eps_spec(m_peak_obs, cuts)
            identified[chunk] += hit
            spectroscopic[chunk] += np.where(hit, eps, 0.0)
            before_peak[chunk] += dt > 0
            spec_before_peak[chunk] += np.where(dt > 0, eps, 0.0)
            dt_values.append(dt[hit])
            dt_weights.append(sample.weight[chunk][hit])
            dt_groups.append(np.arange(chunk.start, chunk.stop)[hit])
            dt_eps.append(eps[hit])

    n_total = sample.n_total
    rate, rate_se, ess = _rate(sample.weight, identified / n_realisations, n_total)
    rate_spec, rate_spec_se, ess_spec = _rate(sample.weight, spectroscopic / n_realisations, n_total)
    rate_before_peak, rate_before_peak_se, ess_before_peak = _rate(sample.weight, before_peak / n_realisations, n_total)
    rate_spec_before_peak, rate_spec_before_peak_se, ess_spec_before_peak = _rate(
        sample.weight, spec_before_peak / n_realisations, n_total)
    per_system = sample.weight * identified
    top_share = float(per_system.max() / per_system.sum()) if per_system.sum() > 0 else math.nan
    uses_budget = bool(strategy.is_kept())
    area_1000_deg2 = strategy.area() / 1000.0 if uses_budget else math.nan  # NaN: no yield

    dt_values = np.concatenate(dt_values) if dt_values else np.empty(0)
    dt_weights = np.concatenate(dt_weights) / (n_total * n_realisations) if dt_weights else np.empty(0)
    dt_groups = np.concatenate(dt_groups) if dt_groups else np.empty(0, dtype=np.int64)
    dt_eps = np.concatenate(dt_eps) if dt_eps else np.empty(0)
    dt_q = [weighted_quantile(dt_values, dt_weights, q) for q in DT_QUANTILES]
    # The systems are the independent units: their realisations are resampled together.
    dt_q_se = weighted_quantile_errors(dt_values, dt_weights, DT_QUANTILES, rng, groups=dt_groups)
    # The spectroscopic sample's, drawn after those above so that they keep the draws they had before it existed.
    spec_weights = dt_weights * dt_eps
    dt_spec_q = [weighted_quantile(dt_values, spec_weights, q) for q in DT_QUANTILES]
    dt_spec_q_se = weighted_quantile_errors(dt_values, spec_weights, DT_QUANTILES, rng, groups=dt_groups)

    return StrategyResult(
        sn_class=sample.sn_class,
        label=strategy.label(),
        cadence=strategy.cadence,
        exposures=strategy.exposures,
        staggered=strategy.staggered,
        area_deg2=strategy.area(),
        budget_used=strategy.budget_used(),
        uses_budget=uses_budget,
        n_total=n_total,
        rate=rate,
        rate_se=rate_se,
        rate_spec=rate_spec,
        rate_spec_se=rate_spec_se,
        rate_before_peak=rate_before_peak,
        rate_before_peak_se=rate_before_peak_se,
        ess=ess,
        ess_spec=ess_spec,
        ess_before_peak=ess_before_peak,
        n_identified=int(np.count_nonzero(identified)),
        top_share=top_share,
        yield_per_year=rate * area_1000_deg2,
        yield_per_year_se=rate_se * area_1000_deg2,
        yield_spec_per_year=rate_spec * area_1000_deg2,
        yield_spec_per_year_se=rate_spec_se * area_1000_deg2,
        yield_before_peak_per_year=rate_before_peak * area_1000_deg2,
        yield_before_peak_per_year_se=rate_before_peak_se * area_1000_deg2,
        dt_q16=dt_q[0],
        dt_q50=dt_q[1],
        dt_q84=dt_q[2],
        dt_q16_se=dt_q_se[0],
        dt_q50_se=dt_q_se[1],
        dt_q84_se=dt_q_se[2],
        rate_spec_before_peak=rate_spec_before_peak,
        rate_spec_before_peak_se=rate_spec_before_peak_se,
        ess_spec_before_peak=ess_spec_before_peak,
        yield_spec_before_peak_per_year=rate_spec_before_peak * area_1000_deg2,
        yield_spec_before_peak_per_year_se=rate_spec_before_peak_se * area_1000_deg2,
        dt_spec_q16=dt_spec_q[0],
        dt_spec_q50=dt_spec_q[1],
        dt_spec_q84=dt_spec_q[2],
        dt_spec_q16_se=dt_spec_q_se[0],
        dt_spec_q50_se=dt_spec_q_se[1],
        dt_spec_q84_se=dt_spec_q_se[2],
        dt_values=dt_values,
        dt_weights=dt_weights,
        dt_groups=dt_groups,
        dt_eps=dt_eps,
    )
