import numpy as np
import pytest

from ztf_iv_forecasts.strategies import (
    REFERENCE,
    Strategy,
    budget_filling_exposure,
    named_slices,
    observed,
    strategy_grid,
)


def S(c, n, staggered=False):
    return Strategy(tuple(c), tuple(n), staggered)


@pytest.mark.parametrize("c,n,area,used,kept", [
    ((1, 1, 1), (1, 1, 1), 5000.0, 1.0, True),
    ((3, 3, 3), (1, 1, 1), 15000.0, 1.0, True),
    ((2, 2, 4), (1, 1, 1), 12000.0, 1.0, True),
    ((4, 4, 4), (1, 1, 1), 17400.0, 0.87, False),      # the design's dropped example
    ((4, 4, 4), (1, 1, 2), 15000.0, 1.0, True),
    ((7, 7, 7), (2, 2, 2), 17400.0, 0.994, True),
])
def test_the_budget_examples_from_the_design(c, n, area, used, kept):
    s = S(c, n)
    assert s.area() == pytest.approx(area)
    assert s.budget_used() == pytest.approx(used, abs=1e-3)
    assert s.is_kept() is kept


def test_cost_depth_and_label():
    s = S((3, 3, 4), (1, 1, 2), True)
    assert s.cost() == pytest.approx(1 / 3 + 1 / 3 + 2 / 4)
    assert s.depth_gain() == pytest.approx((0.0, 0.0, 0.3763), abs=1e-4)
    assert s.label() == "g1x/3 r1x/3 i2x/4 staggered"
    assert S((3, 3, 3), (1, 1, 1)).label() == "g1x/3 r1x/3 i1x/3 shared"


def test_the_grid():
    grid = strategy_grid()
    assert len(grid) == 27332 and len(set(grid)) == 27332
    assert sum(not s.staggered for s in grid) == 13698
    assert all(s.is_kept() for s in grid)
    assert S((1, 1, 1), (1, 1, 1), True) not in grid and S((1, 1, 1), (1, 1, 1), False) in grid


def test_shared_and_staggered_patterns():
    nights = np.arange(7)[None, :]
    shared = observed(S((3, 3, 3), (1, 1, 1), False), nights, np.array([0]))[0]
    stag = observed(S((3, 3, 3), (1, 1, 1), True), nights, np.array([0]))[0]
    assert shared.shape == (7, 3)
    assert [np.flatnonzero(shared[:, k]).tolist() for k in range(3)] == [[0, 3, 6]] * 3
    assert [np.flatnonzero(stag[:, k]).tolist() for k in range(3)] == [[0, 3, 6], [1, 4], [2, 5]]


def test_phase_and_mixed_cadences():
    nights = np.stack([np.arange(100, 112), np.arange(200, 212)])
    obs = observed(S((1, 2, 7), (1, 1, 1), False), nights, np.array([0, 3]))
    assert obs.shape == (2, 12, 3) and obs[:, :, 0].all()
    assert nights[0][obs[0, :, 1]].tolist() == [100, 102, 104, 106, 108, 110]
    assert nights[1][obs[1, :, 1]].tolist() == [201, 203, 205, 207, 209, 211]
    assert nights[0][obs[0, :, 2]].tolist() == [105] and nights[1][obs[1, :, 2]].tolist() == [206]


CADENCE_ORDER = [(1, False), (2, False), (2, True), (3, False), (3, True), (4, False), (4, True),
                 (5, False), (5, True), (7, False), (7, True)]


def test_the_cadence_only_slice_has_one_exposure_at_every_cadence():
    only = named_slices()["cadence_only"]
    assert [(s.cadence[0], s.staggered) for s in only] == CADENCE_ORDER
    assert all(s.exposures == (1, 1, 1) and len(set(s.cadence)) == 1 for s in only)
    assert [s.is_kept() for s in only if not s.staggered] == [True, True, True, False, False, False]


def test_the_common_slice_fills_the_budget_with_a_longer_exposure():
    assert [budget_filling_exposure(c) for c in (1, 2, 3)] == [1.0, 1.0, 1.0]
    assert [budget_filling_exposure(c) for c in (4, 5, 7)] == pytest.approx([1.1494, 1.4368, 2.0115], abs=1e-4)
    common = named_slices()["common"]
    assert [(s.cadence[0], s.staggered) for s in common] == CADENCE_ORDER
    for s in common:
        c = s.cadence[0]
        assert s.cadence == (c, c, c) and s.exposures == (budget_filling_exposure(c),) * 3
        assert s.budget_used() == pytest.approx(1.0) and s.is_kept()
        assert s.area() == pytest.approx({1: 5000.0, 2: 10000.0, 3: 15000.0}.get(c, 17400.0))
    gain = {s.cadence[0]: s.depth_gain()[0] for s in common}
    assert [gain[c] for c in (3, 4, 5, 7)] == pytest.approx([0.0, 0.0756, 0.1967, 0.3794], abs=1e-4)
    assert S((4, 4, 4), (budget_filling_exposure(4),) * 3).label() == "g1.15x/4 r1.15x/4 i1.15x/4 shared"
    assert S((3, 3, 3), (1.0, 1.0, 1.0)).label() == "g1x/3 r1x/3 i1x/3 shared"
    assert S((3, 3, 3), (1.0, 1.0, 1.0)) == S((3, 3, 3), (1, 1, 1))


def test_the_reference_strategy_is_in_every_named_slice_and_in_the_grid():
    assert REFERENCE == S((3, 3, 3), (1, 1, 1), False)
    assert all(REFERENCE in members for members in named_slices().values())
    assert named_slices()["one_filter"][0] is REFERENCE and REFERENCE in strategy_grid()


def test_the_other_slices():
    slices = named_slices()
    assert list(slices) == ["cadence_only", "common", "one_filter", "area_depth"]
    one = slices["one_filter"]
    assert one.count(S((3, 3, 3), (1, 1, 1))) == 1 and all(s.is_kept() and not s.staggered for s in one)
    assert all(sum(a != 3 or b != 1 for a, b in zip(s.cadence, s.exposures)) <= 1 for s in one)
    assert S((3, 3, 5), (1, 1, 1)) in one and S((1, 3, 3), (4, 1, 1)) in one
    assert S((3, 3, 7), (1, 1, 1)) not in one          # uses only 94% of the budget
    assert slices["area_depth"] == [S((c, c, c), (n, n, n)) for c in (2, 3) for n in (1, 2, 3, 4)]


@pytest.mark.parametrize("cadence, exposures", [
    ((0, 3, 3), (1, 1, 1)), ((3, -1, 3), (1, 1, 1)), ((3, 3, 2.5), (1, 1, 1)), ((3, 3, 3.0), (1, 1, 1)),
    ((3, 3, 3), (0, 1, 1)), ((3, 3, 3), (1, -0.5, 1)), ((3, 3, 3), (1, 1, float("nan"))),
])
def test_a_cadence_must_be_a_positive_whole_number_and_an_exposure_factor_positive(cadence, exposures):
    with pytest.raises(ValueError):
        Strategy(cadence, exposures, False)


def test_valid_strategies_are_accepted():
    assert Strategy((np.int64(2), 7, 1), (0.5, 1, 4.0), True).cost() == pytest.approx(0.25 + 1 / 7 + 4)


def test_staggering_with_a_phase_and_mixed_cadences_together():
    nights = np.stack([np.arange(60300, 60315), np.arange(60302, 60317)])
    phase = np.array([60298 % 420, 5])
    obs = observed(S((2, 3, 4), (1, 1, 1), True), nights, phase)
    for i in range(2):                           # filter k is observed when (night - phase - k) % cadence == 0
        for k, cadence in enumerate((2, 3, 4)):
            expected = [n for n in nights[i] if (n - phase[i] - k) % cadence == 0]
            assert nights[i][obs[i, :, k]].tolist() == expected
    assert nights[0][obs[0, :, 0]].tolist() == [60300, 60302, 60304, 60306, 60308, 60310, 60312, 60314]
    assert nights[0][obs[0, :, 1]].tolist() == [60302, 60305, 60308, 60311, 60314]
    assert nights[0][obs[0, :, 2]].tolist() == [60300, 60304, 60308, 60312]
    shared = observed(S((2, 3, 4), (1, 1, 1), False), nights, phase)
    assert nights[0][shared[0, :, 1]].tolist() == [60301, 60304, 60307, 60310, 60313]
