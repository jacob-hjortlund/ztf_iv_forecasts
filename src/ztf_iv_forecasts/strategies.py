"""Survey strategies, the nightly time budget and the nights a strategy observes.

This module imports nothing from the simulation side, so the post-processing can use it.
"""

from dataclasses import dataclass
from itertools import product
from math import log10
from numbers import Integral

import numpy as np

from ztf_iv_forecasts.conditions import MAX_EXPOSURES

CADENCES = (1, 2, 3, 4, 5, 7)
EXPOSURES = tuple(range(1, MAX_EXPOSURES + 1))
NIGHTLY_COVERAGE_DEG2 = 15000.0
AREA_CAP_DEG2 = 17400.0
MIN_BUDGET_USED = 0.95
PHASE_PERIOD = 420  # the least common multiple of the cadences
STAGGER_OFFSETS = (0, 1, 2)


def _times(x: float) -> str:
    return f"{x:.0f}" if float(x).is_integer() else f"{x:.2f}"


@dataclass(frozen=True)
class Strategy:
    """Nights between visits and exposure factor in each filter, and whether the filters are staggered.

    Raises ValueError for a cadence that is not a positive whole number (an integer type, at least 1)
    or an exposure factor that is not positive.
    """

    cadence: tuple[int, int, int]
    exposures: tuple[float, float, float]
    staggered: bool

    def __post_init__(self):
        if not all(isinstance(c, Integral) and c >= 1 for c in self.cadence):
            raise ValueError(f"every cadence must be a positive whole number of nights, got {self.cadence}")
        if not all(n > 0 for n in self.exposures):
            raise ValueError(f"every exposure factor must be positive, got {self.exposures}")

    def cost(self) -> float:
        return sum(n / c for n, c in zip(self.exposures, self.cadence))

    def uncapped_area(self) -> float:
        return NIGHTLY_COVERAGE_DEG2 / self.cost()

    def area(self) -> float:
        return min(self.uncapped_area(), AREA_CAP_DEG2)

    def budget_used(self) -> float:
        return self.area() * self.cost() / NIGHTLY_COVERAGE_DEG2

    def is_kept(self) -> bool:
        return self.budget_used() >= MIN_BUDGET_USED

    def depth_gain(self) -> tuple[float, float, float]:
        return tuple(1.25 * log10(n) for n in self.exposures)

    def label(self) -> str:
        parts = [f"{f}{_times(n)}x/{c}" for f, n, c in zip("gri", self.exposures, self.cadence)]
        return " ".join(parts + ["staggered" if self.staggered else "shared"])


# The strategy every row of the report is compared with: one exposure in each filter every third night,
# shared. It is in every named slice and in the grid.
REFERENCE = Strategy((3, 3, 3), (1, 1, 1), False)


def budget_filling_exposure(cadence: int) -> float:
    """The smallest equal exposure factor, at least 1, with which three filters at this cadence use the whole budget."""
    return max(1.0, cadence * NIGHTLY_COVERAGE_DEG2 / (3 * AREA_CAP_DEG2))


def strategy_grid() -> list[Strategy]:
    """Every kept combination of cadences and exposures per filter, shared and (unless all cadences are 1) staggered."""
    pairs = list(product(CADENCES, EXPOSURES))
    grid = []
    for (c0, n0), (c1, n1), (c2, n2) in product(pairs, repeat=3):
        cadence, exposures = (c0, c1, c2), (n0, n1, n2)
        for staggered in (False, True):
            if staggered and cadence == (1, 1, 1):
                continue
            s = Strategy(cadence, exposures, staggered)
            if s.is_kept():
                grid.append(s)
    return grid


def observed(strategy: Strategy, nights: np.ndarray, phase: np.ndarray) -> np.ndarray:
    """Boolean (S, E, 3): whether each filter is observed on each night of each system."""
    nights = np.asarray(nights)
    phase = np.asarray(phase)
    offsets = STAGGER_OFFSETS if strategy.staggered else (0, 0, 0)
    out = np.empty(nights.shape + (3,), dtype=bool)
    for k in range(3):
        out[..., k] = (nights - phase[:, None] - offsets[k]) % strategy.cadence[k] == 0
    return out


def _cadence_variants(exposure) -> list[Strategy]:
    out = []
    for c in CADENCES:
        e = exposure(c)
        for staggered in (False, True):
            if staggered and c == 1:
                continue
            out.append(Strategy((c, c, c), (e, e, e), staggered))
    return out


def named_slices() -> dict[str, list[Strategy]]:
    one_filter = [REFERENCE]  # one filter's cadence and exposures varied, the other two at the reference's
    for k in range(3):
        for c, n in product(CADENCES, EXPOSURES):
            cadence = REFERENCE.cadence[:k] + (c,) + REFERENCE.cadence[k + 1:]
            exposures = REFERENCE.exposures[:k] + (n,) + REFERENCE.exposures[k + 1:]
            s = Strategy(cadence, exposures, False)
            if s.is_kept() and s not in one_filter:
                one_filter.append(s)
    return {
        "cadence_only": _cadence_variants(lambda c: 1),
        "common": _cadence_variants(budget_filling_exposure),
        "one_filter": one_filter,
        "area_depth": [Strategy((c, c, c), (n, n, n), False) for c in (2, 3) for n in EXPOSURES],
    }
