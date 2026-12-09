# Lensed-SN Post-processing Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Turn the reduced simulation records into rates, yields and Δt_disc for every survey strategy, as a table and figures, and run it on the pilot output.

**Architecture:** Pure numpy post-processing on the reduced files from the simulation plan. A strategy is a mask on the nightly light curves plus a number of exposures per filter. For each strategy the noise is drawn from the noise-free fluxes, the identification rules are applied to all systems at once, and weighted sums give the rates. A report command evaluates chosen slices of the strategy grid, and a figure command plots the resulting table.

**Tech Stack:** Python 3.12, numpy, pandas, pyarrow, matplotlib (Agg backend), pytest.

**Spec:** `docs/superpowers/specs/2026-12-09-lensed-sn-forecast-design.md` (sections 6 and 7).

**Depends on:** `docs/superpowers/plans/2026-12-09-simulation-pipeline.md`. This plan reads the reduced files that plan's Task 12 defines, and imports `conditions.py`, `cosmology.py`, `survey.py`, `weights.py` and `reduce.py` from it.

## Global Constraints

- **Interpreter.** `PY=/home/jacob/PhD/Projects/JOLTEON/.mamba/envs/JOLTEON/bin/python`. Never install, upgrade or remove packages. Run from the repository root.
- **Branch.** Work on `feat/postprocessing`, created from the branch that holds the finished simulation pipeline (`main` once it is merged). One commit per task.
- **Units.** Flux in nJy, AB magnitude `31.4 − 2.5 log10(F)`, time in days (MJD), area in deg², rates per year per 1000 deg².
- **Exposures.** Whole numbers in the strategy grid. The common-cadence slice uses an exposure factor that need not be whole (a longer exposure), so everything that takes `exposures` accepts floats.
- **Filter order.** Every array with a filter axis has length 3 in the order g, r, i (`conditions.FILTERS`).
- **Randomness.** Every noise and phase draw comes from a `numpy.random.Generator` passed in. A report is fixed by its `--seed` and does not depend on the number of worker processes.
- **Vectorised over systems.** The evaluation path has no Python loop over systems. Loops over strategies, realisations and chunks of systems are fine.
- **Figures.** matplotlib with the `Agg` backend; scripts write files and never open a window.
- **Budget numbers,** exact: 15,000 deg² of single-filter coverage per night, a cap of 17,400 deg², and a minimum budget use of 0.95.
- **Identification numbers,** exact defaults: SNR > 5, at least 5 detections, at least 2 filters, a span of at least 5 days, M_cut = −20.5, s = 4.5, m_0 = 19.5.

## Review Focus

1. **A strategy under which a system has no observed epoch at all.** It is not identified and nothing raises. (Tasks 3, 4)
2. **Noisy fluxes that are zero or negative.** They are not detections, and no NaN magnitude reaches a result. (Tasks 1, 3)
3. **A class with no identified system,** which is likely for core-collapse classes in a small pilot. Its rate is 0, its error 0, its quantiles NaN, and the table and figures still build. (Tasks 4, 5, 6)
4. **Reduced files from several seeds in which most rows carry no light curve.** N counts every row, kept or not. (Tasks 4, 5)
5. **A system identified exactly at peak.** Δt_disc = 0 does not count as before peak. (Task 4)

---

### Task 1: Noise

**Files:**
- Create: `src/ztf_iv_forecasts/noise.py`
- Test: `tests/test_noise.py`

**Interfaces:**
- Consumes: `FILTERS`, `DEPTH_5SIGMA`, `ZERO_POINT`, `GAIN`, `AB_ZP_NJY` from `conditions.py`.
- Produces:
  - `mag_to_flux(mag) -> np.ndarray` in nJy
  - `flux_to_mag(flux) -> np.ndarray`: `inf` where the flux is zero, negative or NaN
  - `SKY_SIGMA: np.ndarray`, shape (3,): the sky noise of one exposure, `mag_to_flux(depth) / 5`
  - `FLUX_PER_ELECTRON: np.ndarray`, shape (3,): `mag_to_flux(zero_point) / GAIN`
  - `noise_sigma(flux, exposures) -> np.ndarray`: for `flux` of shape `(..., 3)` and `exposures` of length 3,
    `sqrt((SKY_SIGMA**2 + clip(flux, 0, None) * FLUX_PER_ELECTRON) / exposures)`; NaN where `flux` is NaN

- [ ] **Step 1: Create the branch and write the failing test**

```bash
git switch -c feat/postprocessing
```

```python
import numpy as np
import pytest

from ztf_iv_forecasts import noise


def test_magnitudes():
    assert noise.flux_to_mag(noise.mag_to_flux(np.array([15.0, 20.0, 31.4]))) == pytest.approx([15.0, 20.0, 31.4])
    assert noise.mag_to_flux(31.4) == pytest.approx(1.0)
    assert np.all(np.isinf(noise.flux_to_mag(np.array([0.0, -5.0, np.nan]))))


def test_single_exposure_noise_constants():
    assert noise.SKY_SIGMA == pytest.approx([3228.7, 3990.5, 4498.1], rel=1e-4)
    assert noise.FLUX_PER_ELECTRON == pytest.approx([19.391, 19.935, 30.733], rel=1e-4)


def test_a_source_at_the_depth_is_just_under_five_sigma_once_shot_noise_is_added():
    at_depth = noise.mag_to_flux(np.array([20.88, 20.65, 20.52]))
    assert at_depth / noise.SKY_SIGMA == pytest.approx(5.0)
    assert at_depth / noise.noise_sigma(at_depth, (1, 1, 1)) == pytest.approx([4.927, 4.939, 4.917], abs=2e-3)


def test_exposures_and_bad_fluxes():
    flux = np.array([[1000.0, 1000.0, 1000.0], [-50.0, 0.0, np.nan]])
    one, four = noise.noise_sigma(flux, (1, 1, 1)), noise.noise_sigma(flux, (4, 4, 4))
    assert four[0] == pytest.approx(one[0] / 2.0)
    assert one[1, :2] == pytest.approx(noise.SKY_SIGMA[:2]) and np.isnan(one[1, 2])
    assert noise.noise_sigma(flux, (1, 2, 4))[0] == pytest.approx(one[0] / np.sqrt([1, 2, 4]))
    assert noise.noise_sigma(flux, (1.15, 1.15, 1.15))[0] == pytest.approx(one[0] / np.sqrt(1.15))
```

- [ ] **Step 2: Run it to see it fail**

Run: `$PY -m pytest tests/test_noise.py -q`
Expected: FAIL with `ImportError` on `noise`

- [ ] **Step 3: Implement `noise.py`** to the interfaces above.

- [ ] **Step 4: Run the tests**

Run: `$PY -m pytest tests/test_noise.py -q`
Expected: 4 passed

- [ ] **Step 5: Commit**

```bash
git add src/ztf_iv_forecasts/noise.py tests/test_noise.py
git commit -m "Add the noise model for post-processing"
```

---

### Task 2: Strategies and the time budget

**Files:**
- Create: `src/ztf_iv_forecasts/strategies.py`
- Test: `tests/test_strategies.py`

**Interfaces:**
- Produces:
  - `CADENCES = (1, 2, 3, 4, 5, 7)`, `EXPOSURES = (1, 2, 3, 4)`
  - `NIGHTLY_COVERAGE_DEG2 = 15000.0`, `AREA_CAP_DEG2 = 17400.0`, `MIN_BUDGET_USED = 0.95`
  - `PHASE_PERIOD = 420` (the least common multiple of the cadences)
  - `@dataclass(frozen=True) class Strategy` with fields `cadence: tuple[int, int, int]`, `exposures: tuple[float, float, float]`, `staggered: bool`, and methods:
    - `cost() -> float`: `Σ exposures[k] / cadence[k]`
    - `uncapped_area() -> float`: `NIGHTLY_COVERAGE_DEG2 / cost()`
    - `area() -> float`: the smaller of `uncapped_area()` and `AREA_CAP_DEG2`
    - `budget_used() -> float`: `area() * cost() / NIGHTLY_COVERAGE_DEG2`
    - `is_kept() -> bool`: `budget_used() >= MIN_BUDGET_USED`
    - `depth_gain() -> tuple[float, float, float]`: `1.25 log10(exposures[k])`
    - `label() -> str`: for example `"g1x/3 r1x/3 i2x/4 shared"` or `"... staggered"`. A whole number of exposures prints without decimals, whether it is stored as an int or a float; any other value prints with two (`1.15x`).
  - `budget_filling_exposure(cadence: int) -> float`: `max(1.0, cadence * NIGHTLY_COVERAGE_DEG2 / (3 * AREA_CAP_DEG2))`, the smallest equal exposure factor of at least 1 with which three filters at that cadence use the whole budget
  - `strategy_grid() -> list[Strategy]`: every kept combination of `CADENCES` and `EXPOSURES` per filter, in the shared variant, and in the staggered variant unless all three cadences are 1
  - `observed(strategy, nights, phase) -> np.ndarray`: for integer `nights` of shape `(S, E)` and integer `phase` of shape `(S,)`, a boolean array of shape `(S, E, 3)`. Filter k is observed on night K when `(K − phase − offset[k]) % cadence[k] == 0`, with `offset = (0, 1, 2)` when staggered and `(0, 0, 0)` when not.
  - `named_slices() -> dict[str, list[Strategy]]` with keys:
    - `"cadence_only"`: for each cadence c in `CADENCES`, shared and then staggered (staggered omitted at c = 1), all three filters at c with one exposure. Those at 4, 5 and 7 nights do not use the budget and are included all the same: this slice is a per-area diagnostic of cadence alone.
    - `"common"`: the same cadences and variants in the same order, with all three filters at `budget_filling_exposure(c)`
    - `"one_filter"`: from the baseline `Strategy((3, 3, 3), (1, 1, 1), False)`, every kept strategy obtained by replacing one filter's cadence and exposures with each pair from `CADENCES × EXPOSURES`; the baseline appears once
    - `"area_depth"`: `Strategy((c, c, c), (n, n, n), False)` for c in (2, 3) and n in `EXPOSURES`

- [ ] **Step 1: Write the failing tests**

```python
import numpy as np
import pytest

from ztf_iv_forecasts.strategies import Strategy, budget_filling_exposure, named_slices, observed, strategy_grid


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


def test_the_other_slices():
    slices = named_slices()
    assert list(slices) == ["cadence_only", "common", "one_filter", "area_depth"]
    one = slices["one_filter"]
    assert one.count(S((3, 3, 3), (1, 1, 1))) == 1 and all(s.is_kept() and not s.staggered for s in one)
    assert all(sum(a != 3 or b != 1 for a, b in zip(s.cadence, s.exposures)) <= 1 for s in one)
    assert S((3, 3, 5), (1, 1, 1)) in one and S((1, 3, 3), (4, 1, 1)) in one
    assert S((3, 3, 7), (1, 1, 1)) not in one          # uses only 94% of the budget
    assert slices["area_depth"] == [S((c, c, c), (n, n, n)) for c in (2, 3) for n in (1, 2, 3, 4)]
```

- [ ] **Step 2: Run them to see them fail**

Run: `$PY -m pytest tests/test_strategies.py -q`
Expected: FAIL with `ImportError` on `strategies`

- [ ] **Step 3: Implement `strategies.py`** to the interfaces above.

- [ ] **Step 4: Run the tests**

Run: `$PY -m pytest tests/test_strategies.py -q`
Expected: 13 passed

- [ ] **Step 5: Commit**

```bash
git add src/ztf_iv_forecasts/strategies.py tests/test_strategies.py
git commit -m "Add survey strategies and the time budget"
```

---

### Task 3: Detection and identification

**Files:**
- Create: `src/ztf_iv_forecasts/identify.py`
- Test: `tests/test_identify.py`

**Interfaces:**
- Consumes: `flux_to_mag` (Task 1).
- Produces:
  - `@dataclass(frozen=True) class Cuts` with `snr: float = 5.0`, `min_detections: int = 5`, `min_filters: int = 2`, `min_span_days: float = 5.0`, `m_cut: float = -20.5`, `spec_s: float = 4.5`, `spec_m0: float = 19.5`
  - `identify_one(times, flux, sigma, distmod_lens, cuts=Cuts()) -> tuple[float, float]`: the reference implementation for one system, a plain loop over epochs in time order. `times`, `flux` and `sigma` have shape `(E, 3)`.
  - `identify_batch(times, flux, sigma, distmod_lens, cuts=Cuts()) -> tuple[np.ndarray, np.ndarray]`: the same for `S` systems at once, with `flux` and `sigma` of shape `(S, E, 3)`, `times` of shape `(S, E, 3)` or `(E, 3)`, and `distmod_lens` of shape `(S,)`. No Python loop over systems.
  - `eps_spec(m_peak_obs, cuts=Cuts()) -> np.ndarray`: `1 / (1 + exp(spec_s * (m − spec_m0)))`, and 0 where `m_peak_obs` is `inf`

Both `identify_*` return `(t_identify, m_peak_obs)`. The rules:
- An epoch is a **detection** when its flux and sigma are finite and `flux / sigma > cuts.snr`. An unobserved epoch has NaN flux.
- Epochs are ordered in time. Within a night that is g, then r, then i, so flattening `(E, 3)` in C order gives time order.
- At a detection, taking all detections up to and including it, the system is **identified** when all hold:
  - there are at least `min_detections` of them;
  - they cover at least `min_filters` different filters;
  - the time from the first to this one is at least `min_span_days`, compared with a tolerance of 1e-6 days, so that two epochs exactly five nights apart in the same filter count;
  - at least one has `flux_to_mag(flux) − distmod_lens < m_cut`.
- `t_identify` is the time of the first detection at which the system is identified, NaN if there is none.
- `m_peak_obs` is the brightest magnitude over **all** detections, `inf` if there is none.

- [ ] **Step 1: Write the failing tests**

```python
import numpy as np
import pytest

from ztf_iv_forecasts.identify import Cuts, eps_spec, identify_batch, identify_one
from ztf_iv_forecasts.noise import mag_to_flux

FRACTION = np.array([0.30, 0.32, 0.34])
MU = 40.0                                  # lens distance modulus
BRIGHT, DIM = mag_to_flux(19.0), mag_to_flux(19.8)     # M = -21.0 and -20.2


def _lc(n_nights, per_filter):
    """Times and fluxes for n_nights; per_filter gives each filter's flux (or None for unobserved)."""
    times = np.arange(n_nights)[:, None] + FRACTION[None, :]
    flux = np.full((n_nights, 3), np.nan)
    for k, value in enumerate(per_filter):
        if value is not None:
            flux[:, k] = value
    return times, flux, np.where(np.isfinite(flux), 100.0, np.nan)


def test_all_four_conditions_must_hold_and_the_span_is_the_last_to_be_met():
    times, flux, sigma = _lc(10, (BRIGHT, BRIGHT, None))
    t_id, m_peak = identify_one(times, flux, sigma, MU)
    assert t_id == pytest.approx(5.30)          # fifth detection is on night 2, but the span reaches 5 d on night 5
    assert m_peak == pytest.approx(19.0)


def test_one_filter_is_never_enough():
    times, flux, sigma = _lc(30, (BRIGHT, None, None))
    assert np.isnan(identify_one(times, flux, sigma, MU)[0])


def test_the_magnitude_cut_needs_one_bright_detection_so_far():
    times, flux, sigma = _lc(10, (DIM, DIM, None))
    assert np.isnan(identify_one(times, flux, sigma, MU)[0])
    flux[1, 1] = BRIGHT                          # one bright epoch on night 1
    assert identify_one(times, flux, sigma, MU)[0] == pytest.approx(5.30)
    flux[1, 1], flux[8, 0] = DIM, BRIGHT         # the bright epoch comes late
    assert identify_one(times, flux, sigma, MU)[0] == pytest.approx(8.30)


def test_what_does_not_count_as_a_detection():
    times, flux, sigma = _lc(10, (BRIGHT, BRIGHT, None))
    sigma[:] = flux / 4.99                       # SNR just under 5 is not a detection
    assert identify_one(times, flux, sigma, MU) == pytest.approx((np.nan, np.inf), nan_ok=True)
    times, flux, sigma = _lc(10, (BRIGHT, BRIGHT, -BRIGHT))
    flux[0:3, 0] = 0.0                           # zero and negative fluxes are ignored
    t_id, m_peak = identify_one(times, flux, sigma, MU)
    assert t_id == pytest.approx(5.32) and m_peak == pytest.approx(19.0)


def test_no_observed_epoch_at_all():
    times, flux, sigma = _lc(10, (None, None, None))
    assert identify_one(times, flux, sigma, MU) == pytest.approx((np.nan, np.inf), nan_ok=True)
    t_id, m_peak = identify_batch(times, flux[None], sigma[None], np.array([MU]))
    assert np.isnan(t_id[0]) and np.isinf(m_peak[0])


def test_the_observed_peak_is_the_brightest_detection_even_after_identification():
    times, flux, sigma = _lc(12, (BRIGHT, BRIGHT, None))
    flux[10, 1] = mag_to_flux(18.2)
    t_id, m_peak = identify_one(times, flux, sigma, MU)
    assert t_id == pytest.approx(5.30) and m_peak == pytest.approx(18.2)


def test_the_batch_version_matches_the_reference():
    rng = np.random.default_rng(0)
    n_sys, n_nights = 300, 40
    times = 60000.0 + np.arange(n_nights)[:, None] + FRACTION[None, :]
    flux = mag_to_flux(rng.uniform(18.0, 22.5, (n_sys, n_nights, 3))) * rng.normal(1.0, 0.3, (n_sys, n_nights, 3))
    flux[rng.uniform(size=flux.shape) < rng.uniform(0.0, 1.0, (n_sys, 1, 1))] = np.nan
    sigma = np.where(np.isfinite(flux), 4000.0, np.nan)
    mu = rng.uniform(38.0, 42.0, n_sys)
    t_b, m_b = identify_batch(times, flux, sigma, mu)
    ref = np.array([identify_one(times, flux[i], sigma[i], mu[i]) for i in range(n_sys)])
    np.testing.assert_allclose(t_b, ref[:, 0], equal_nan=True)
    np.testing.assert_allclose(m_b, ref[:, 1])
    assert 20 < np.isfinite(t_b).sum() < 280     # the case mixes identified and unidentified systems


def test_spectroscopic_selection():
    assert eps_spec(np.array([19.5, 18.5, np.inf])) == pytest.approx([0.5, 0.98901, 0.0], abs=1e-5)
    assert Cuts() == Cuts(5.0, 5, 2, 5.0, -20.5, 4.5, 19.5)
```

- [ ] **Step 2: Run them to see them fail**

Run: `$PY -m pytest tests/test_identify.py -q`
Expected: FAIL with `ImportError` on `identify`

- [ ] **Step 3: Implement `identify.py`.** Write `identify_one` first, as the plain statement of the rules. Then write `identify_batch` with cumulative operations along the flattened epoch axis.

- [ ] **Step 4: Run the tests**

Run: `$PY -m pytest tests/test_identify.py -q`
Expected: 8 passed

- [ ] **Step 5: Commit**

```bash
git add src/ztf_iv_forecasts/identify.py tests/test_identify.py
git commit -m "Add detection and identification"
```

---

### Task 4: Rates, yields and Δt_disc for one strategy

**Files:**
- Create: `src/ztf_iv_forecasts/rates.py`
- Test: `tests/test_rates.py`

**Interfaces:**
- Consumes: `noise_sigma` (Task 1); `Strategy`, `observed`, `PHASE_PERIOD` (Task 2); `identify_batch`, `eps_spec`, `Cuts` (Task 3); `SR_PER_1000_DEG2` (`weights.py`); `distmod` (`cosmology.py`); `NIGHT_FRACTION` (`survey.py`); the reduced columns `sn_class`, `kept`, `weight`, `night0`, `flux_g`, `flux_r`, `flux_i`, `t_peak`, `z_lens`.
- Produces:
  - `@dataclass class ReducedSample` with `sn_class: str`, `n_total: int`, `weight: np.ndarray (K,)`, `night0: np.ndarray (K,)`, `flux: np.ndarray (K, E, 3) float32`, `t_peak: np.ndarray (K,)`, `distmod_lens: np.ndarray (K,)`, and `@classmethod from_frame(cls, df) -> ReducedSample`. K is the number of kept rows and `n_total` the number of **all** rows. `flux` is padded with NaN to the longest light curve. A frame with more than one class raises `ValueError`; a frame with no kept row gives K = 0.
  - `weighted_quantile(values, weights, q) -> float`: NaN when there are no values or no positive weight
  - `weighted_quantile_se(values, weights, q, rng, n_boot=100) -> float`: the standard deviation of `weighted_quantile` over `n_boot` resamplings of the (value, weight) pairs with replacement; NaN when there are no values
  - `@dataclass class StrategyResult` with `sn_class`, `label`, `cadence`, `exposures`, `staggered`, `area_deg2`, `budget_used`, `uses_budget`, `n_total`, `rate`, `rate_se`, `rate_spec`, `rate_spec_se`, `rate_before_peak`, `rate_before_peak_se`, `ess`, `yield_per_year`, `yield_spec_per_year`, `yield_before_peak_per_year`, `dt_q16`, `dt_q50`, `dt_q84`, `dt_q16_se`, `dt_q50_se`, `dt_q84_se`, and the arrays `dt_values`, `dt_weights`
  - `evaluate_strategy(sample, strategy, rng, *, n_realisations=4, cuts=Cuts(), mag_shift=0.0, chunk_size=5000) -> StrategyResult`

For each realisation, on chunks of at most `chunk_size` systems:
1. Draw one integer phase per system, uniform on `[0, PHASE_PERIOD)`.
2. The true flux is `sample.flux * 10 ** (-0.4 * mag_shift)`. `mag_shift` rescales a class's brightness after the run.
3. `sigma = noise_sigma(true_flux, strategy.exposures)`, and the noisy flux is `true_flux + sigma * standard_normal`.
4. Set flux and sigma to NaN wherever `observed(...)` is false. Night numbers are `night0 + arange(E)` and epoch times are the night plus `NIGHT_FRACTION`.
5. `identify_batch` gives `t_identify` and `m_peak_obs`.

Per system, averaged over realisations: `p` is the fraction identified, `p_spec` the mean of `identified * eps_spec(m_peak_obs)`, and `p_before` the fraction with `t_peak − t_identify > 0`. With `x = weight * p` over the kept systems and `N = n_total`:

```
rate    = SR_PER_1000_DEG2 * Σx / N
rate_se = SR_PER_1000_DEG2 * sqrt((Σx² − (Σx)² / N) / (N − 1)) / sqrt(N)        (0 when N < 2)
ess     = (Σx)² / Σx²                                                           (0 when Σx = 0)
```

The spectroscopic and before-peak versions use `p_spec` and `p_before`. `uses_budget` is `strategy.is_kept()`. Each yield is its rate times `strategy.area() / 1000` when the strategy uses the budget, and NaN when it does not: a strategy that leaves telescope time unused has a rate per 1000 deg² but no yield. `dt_values` holds `t_peak − t_identify` for every identified system and realisation, with `dt_weights = weight / (N * n_realisations)`; the three quantiles are `weighted_quantile` at 0.16, 0.5 and 0.84, and their errors are `weighted_quantile_se`.

- [ ] **Step 1: Write the failing tests**

```python
import numpy as np
import pandas as pd
import pytest

from ztf_iv_forecasts.cosmology import distmod
from ztf_iv_forecasts.noise import mag_to_flux
from ztf_iv_forecasts.rates import ReducedSample, evaluate_strategy, weighted_quantile, weighted_quantile_se
from ztf_iv_forecasts.strategies import Strategy

SR = 0.3046174
NIGHTLY = Strategy((1, 1, 1), (1, 1, 1), False)


def _row(weight, mag, n_nights, *, kept=True, t_peak_offset=10.0, sn_class="Ia"):
    flux = [] if not kept else [float(mag_to_flux(mag))] * n_nights
    return {"sn_class": sn_class, "kept": kept, "weight": weight, "night0": 60300 if kept else -1,
            "flux_g": flux, "flux_r": flux, "flux_i": flux, "t_peak": 60300.0 + t_peak_offset, "z_lens": 0.3}


def _sample(*rows):
    return ReducedSample.from_frame(pd.DataFrame(list(rows)))


def test_from_frame_counts_every_row_and_pads_light_curves():
    s = _sample(_row(2.0, 15.0, 30), _row(3.0, 15.0, 12), _row(5.0, 15.0, 0, kept=False))
    assert s.n_total == 3 and s.flux.shape == (2, 30, 3) and s.flux.dtype == np.float32
    assert np.isnan(s.flux[1, 12:]).all() and np.isfinite(s.flux[1, :12]).all()
    assert s.weight.tolist() == [2.0, 3.0] and s.distmod_lens == pytest.approx(float(distmod(0.3)))
    with pytest.raises(ValueError):
        _sample(_row(1.0, 15.0, 5), _row(1.0, 15.0, 5, sn_class="IIn"))
    assert _sample(_row(5.0, 15.0, 0, kept=False)).flux.shape[0] == 0


def test_weighted_quantile():
    assert weighted_quantile(np.array([1.0, 2.0, 3.0]), np.array([1.0, 1.0, 2.0]), 0.5) == pytest.approx(2.5, abs=0.5)
    assert weighted_quantile(np.array([4.0]), np.array([2.0]), 0.16) == 4.0
    assert np.isnan(weighted_quantile(np.array([]), np.array([]), 0.5))
    assert np.isnan(weighted_quantile(np.array([1.0]), np.array([0.0]), 0.5))
    rng = np.random.default_rng(0)
    assert weighted_quantile_se(np.full(50, 3.0), np.ones(50), 0.5, rng) == 0.0
    assert np.isnan(weighted_quantile_se(np.array([]), np.array([]), 0.5, rng))
    spread = weighted_quantile_se(rng.normal(0.0, 1.0, 400), np.ones(400), 0.5, rng)
    assert 0.03 < spread < 0.12                  # about 1.25 / sqrt(400) for a median


def test_a_bright_system_is_identified_on_night_five():
    # one bright system, one too faint to detect, one without a light curve
    s = _sample(_row(2.0, 15.0, 30), _row(3.0, 27.0, 30), _row(5.0, 15.0, 0, kept=False))
    r = evaluate_strategy(s, NIGHTLY, np.random.default_rng(0), n_realisations=3)
    assert r.n_total == 3 and r.area_deg2 == 5000.0 and r.budget_used == pytest.approx(1.0) and r.uses_budget is True
    assert r.rate == pytest.approx(SR * 2.0 / 3.0, rel=1e-6)
    assert r.rate_se == pytest.approx(SR * 2.0 / 3.0, rel=1e-6)       # x = [2, 0, 0]
    assert r.ess == pytest.approx(1.0)
    assert r.rate_spec == pytest.approx(r.rate, rel=1e-6)             # m_peak = 15, far brighter than m_0
    assert r.rate_before_peak == pytest.approx(r.rate)
    assert r.yield_per_year == pytest.approx(r.rate * 5.0)
    assert (r.dt_q16, r.dt_q50, r.dt_q84) == pytest.approx((4.70, 4.70, 4.70), abs=1e-6)
    assert (r.dt_q16_se, r.dt_q50_se, r.dt_q84_se) == (0.0, 0.0, 0.0)
    assert len(r.dt_values) == 3 and r.dt_weights.sum() == pytest.approx(2.0 / 3.0)
    assert r.label == "g1x/1 r1x/1 i1x/1 shared" and r.sn_class == "Ia"


def test_identification_exactly_at_peak_is_not_before_peak():
    s = _sample(_row(2.0, 15.0, 30, t_peak_offset=5.30))
    r = evaluate_strategy(s, NIGHTLY, np.random.default_rng(0), n_realisations=2)
    assert r.rate > 0.0 and r.rate_before_peak == 0.0 and r.dt_q50 == pytest.approx(0.0, abs=1e-6)


def test_a_sparse_strategy_and_a_light_curve_too_short_to_identify():
    sparse = Strategy((7, 7, 7), (2, 2, 2), False)
    long = evaluate_strategy(_sample(_row(2.0, 15.0, 30)), sparse, np.random.default_rng(1), n_realisations=8)
    assert long.rate == pytest.approx(SR * 2.0) and long.area_deg2 == 17400.0
    assert -3.4 < long.dt_q50 < 2.7             # identified at the second visit, 7.32 to 13.32 nights in; peak at 10
    assert 0.0 <= long.rate_before_peak <= long.rate
    short = evaluate_strategy(_sample(_row(2.0, 15.0, 1)), sparse, np.random.default_rng(1), n_realisations=8)
    assert (short.rate, short.rate_se, short.ess, short.rate_spec) == (0.0, 0.0, 0.0, 0.0)
    assert np.isnan(short.dt_q50) and len(short.dt_values) == 0


def test_no_kept_system_and_a_brightness_shift():
    empty = evaluate_strategy(_sample(_row(5.0, 15.0, 0, kept=False)), NIGHTLY, np.random.default_rng(2))
    assert empty.rate == 0.0 and empty.rate_se == 0.0 and np.isnan(empty.dt_q16)
    s = _sample(_row(2.0, 15.0, 30))
    assert evaluate_strategy(s, NIGHTLY, np.random.default_rng(2), mag_shift=30.0).rate == 0.0
    assert evaluate_strategy(s, NIGHTLY, np.random.default_rng(2), mag_shift=0.5).rate > 0.0


def test_a_strategy_that_leaves_budget_unused_has_a_rate_but_no_yield():
    s = _sample(_row(2.0, 15.0, 40))
    sparse = evaluate_strategy(s, Strategy((4, 4, 4), (1, 1, 1), False), np.random.default_rng(4))
    assert sparse.rate == pytest.approx(SR * 2.0) and sparse.uses_budget is False
    assert sparse.budget_used == pytest.approx(0.87) and sparse.area_deg2 == 17400.0
    assert all(np.isnan(v) for v in (sparse.yield_per_year, sparse.yield_spec_per_year,
                                     sparse.yield_before_peak_per_year))
    n = 4 * 15000.0 / (3 * 17400.0)              # the exposure factor that fills the budget
    filled = evaluate_strategy(s, Strategy((4, 4, 4), (n, n, n), False), np.random.default_rng(4))
    assert filled.uses_budget is True and filled.area_deg2 == pytest.approx(17400.0)
    assert filled.yield_per_year == pytest.approx(filled.rate * 17.4)


def test_chunking_does_not_change_the_answer_for_a_bright_sample():
    s = _sample(*[_row(1.0 + i, 15.0, 20) for i in range(7)])
    a = evaluate_strategy(s, NIGHTLY, np.random.default_rng(3), chunk_size=2)
    b = evaluate_strategy(s, NIGHTLY, np.random.default_rng(3), chunk_size=100)
    assert a.rate == pytest.approx(b.rate) and a.dt_q50 == pytest.approx(b.dt_q50)
```

- [ ] **Step 2: Run them to see them fail**

Run: `$PY -m pytest tests/test_rates.py -q`
Expected: FAIL with `ImportError` on `rates`

- [ ] **Step 3: Implement `rates.py`** to the interfaces and the procedure above.

- [ ] **Step 4: Run the tests**

Run: `$PY -m pytest tests/test_rates.py -q`
Expected: 8 passed

- [ ] **Step 5: Commit**

```bash
git add src/ztf_iv_forecasts/rates.py tests/test_rates.py
git commit -m "Add rates, yields and discovery lead time per strategy"
```

---

### Task 5: The report table

**Files:**
- Create: `src/ztf_iv_forecasts/report.py`
- Test: `tests/test_report.py`

**Interfaces:**
- Consumes: `load_reduced` (`reduce.py`); `ReducedSample`, `evaluate_strategy`, `weighted_quantile` (Task 4); `named_slices`, `strategy_grid` (Task 2).
- Produces:
  - `load_samples(reduced_dir) -> dict[str, ReducedSample]`: every `*_reduced.parquet` in the directory, grouped by class, with the seeds of a class concatenated
  - `build_table(samples, slices, *, seed, n_realisations=4, num_jobs=1, class_mag_shift=None) -> pandas.DataFrame`, where `slices` maps a slice name to its list of strategies
  - `main(argv=None)` with `--reduced`, `--out`, `--seed`, `--slices` (any of `cadence_only`, `common`, `one_filter`, `area_depth`; default all four), `--full-grid` (the single slice `{"grid": strategy_grid()}`), `--n-realisations`, `--num-jobs`, `--class-mag-shift` (repeatable, `CLASS=MAG`); run as `python -m ztf_iv_forecasts.report`

`build_table` returns one row per slice, strategy and class, with a `slice` column and every scalar field of `StrategyResult` as a column. A strategy that appears in more than one slice is evaluated once and appears once per slice with the same numbers. For each strategy it adds a row with `sn_class == "all"`:
- rates and yields are the sums over classes, so a yield stays NaN for a strategy that does not use the budget;
- each standard error is the root of the summed squares;
- `ess` is NaN and `n_total` the sum;
- the Δt_disc quantiles and their errors come from `weighted_quantile` and `weighted_quantile_se` over the classes' concatenated `dt_values` and `dt_weights`.

Each distinct strategy, in order of first appearance, gets its own generator from `numpy.random.SeedSequence(seed).spawn(...)`, and each class within it a child of that, so the table does not depend on `num_jobs`. With `num_jobs > 1` strategies are evaluated in a `concurrent.futures.ProcessPoolExecutor` with the `spawn` start method. `class_mag_shift` maps a class to the `mag_shift` passed to `evaluate_strategy`.

`main` writes `strategy_table.parquet`, `strategy_table.csv` and `report_meta.json` (the arguments, the number of rows per class and the classes found) into `--out`.

- [ ] **Step 1: Write the failing tests**

```python
import json

import numpy as np
import pandas as pd
import pytest

from ztf_iv_forecasts.noise import mag_to_flux
from ztf_iv_forecasts.report import build_table, load_samples, main
from ztf_iv_forecasts.strategies import Strategy, named_slices


def _write(path, sn_class, seed, mags, weights):
    rows = []
    for i, (mag, w) in enumerate(zip(mags, weights)):
        kept = mag is not None
        flux = [float(mag_to_flux(mag))] * 30 if kept else []
        rows.append({"sn_class": sn_class, "seed": seed, "sample_id": i, "kept": kept, "weight": w,
                     "night0": 60300 if kept else -1, "flux_g": flux, "flux_r": flux, "flux_i": flux,
                     "t_peak": 60310.0, "z_lens": 0.3})
    pd.DataFrame(rows).to_parquet(path / f"{sn_class}_seed{seed}_reduced.parquet")


@pytest.fixture
def reduced(tmp_path):
    _write(tmp_path, "Ia", 1, [15.0, None, None], [2.0, 3.0, 5.0])
    _write(tmp_path, "Ia", 2, [15.0, 27.0], [4.0, 1.0])
    _write(tmp_path, "IIn", 1, [27.0, None], [1.0, 1.0])           # nothing identifiable
    return tmp_path


SLICES = {"test": [Strategy((1, 1, 1), (1, 1, 1), False), Strategy((3, 3, 3), (1, 1, 1), True)]}
SR = 0.3046174


def test_seeds_are_concatenated_per_class(reduced):
    samples = load_samples(reduced)
    assert sorted(samples) == ["IIn", "Ia"]
    assert samples["Ia"].n_total == 5 and len(samples["Ia"].weight) == 3
    assert samples["IIn"].n_total == 2


def test_table_rows_and_the_sum_over_classes(reduced):
    table = build_table(load_samples(reduced), SLICES, seed=1)
    assert len(table) == 2 * 3 and set(table["sn_class"]) == {"Ia", "IIn", "all"} and (table["slice"] == "test").all()
    nightly = table[table["label"] == "g1x/1 r1x/1 i1x/1 shared"].set_index("sn_class")
    assert nightly.loc["Ia", "rate"] == pytest.approx(SR * 6.0 / 5.0, rel=1e-6)
    assert nightly.loc["IIn", "rate"] == 0.0 and nightly.loc["IIn", "rate_se"] == 0.0
    assert np.isnan(nightly.loc["IIn", "dt_q50"])
    assert nightly.loc["all", "rate"] == pytest.approx(nightly.loc["Ia", "rate"])
    assert nightly.loc["all", "rate_se"] == pytest.approx(nightly.loc["Ia", "rate_se"])
    assert nightly.loc["all", "n_total"] == 7 and np.isnan(nightly.loc["all", "ess"])
    assert nightly.loc["all", "dt_q50"] == pytest.approx(nightly.loc["Ia", "dt_q50"])
    assert nightly.loc["all", "yield_per_year"] == pytest.approx(nightly.loc["Ia", "rate"] * 5.0)


def test_the_table_is_reproducible_and_independent_of_the_number_of_jobs(reduced):
    samples = load_samples(reduced)
    cols = ["rate", "rate_spec", "dt_q50"]
    a = build_table(samples, SLICES, seed=7)[cols].to_numpy()
    b = build_table(samples, SLICES, seed=7, num_jobs=2)[cols].to_numpy()
    np.testing.assert_array_equal(a, b)


def test_a_class_brightness_shift_is_applied(reduced):
    table = build_table(load_samples(reduced), {"test": SLICES["test"][:1]}, seed=1, class_mag_shift={"Ia": 30.0})
    assert (table["rate"] == 0.0).all()


def test_per_area_rows_have_no_yield_and_a_strategy_in_two_slices_agrees(reduced):
    slices = {name: named_slices()[name] for name in ("cadence_only", "common")}
    table = build_table(load_samples(reduced), slices, seed=1)
    assert len(table) == (11 + 11) * 3
    for sn_class in ("Ia", "all"):
        rows = table[table["sn_class"] == sn_class]
        sparse = rows[(rows["slice"] == "cadence_only") & (rows["label"] == "g1x/7 r1x/7 i1x/7 shared")].iloc[0]
        assert not sparse["uses_budget"] and np.isnan(sparse["yield_per_year"]) and sparse["rate"] > 0.0
        both = rows[rows["label"] == "g1x/3 r1x/3 i1x/3 shared"]
        assert sorted(both["slice"]) == ["cadence_only", "common"] and both["rate"].nunique() == 1
        assert both["uses_budget"].all() and both["yield_per_year"].notna().all()


def test_the_command_writes_the_table_for_named_slices(reduced, tmp_path):
    out = tmp_path / "report"
    main(["--reduced", str(reduced), "--out", str(out), "--seed", "3", "--slices", "area_depth",
          "--n-realisations", "2"])
    table = pd.read_parquet(out / "strategy_table.parquet")
    assert len(table) == len(named_slices()["area_depth"]) * 3 and (table["slice"] == "area_depth").all()
    assert (out / "strategy_table.csv").exists()
    meta = json.loads((out / "report_meta.json").read_text())
    assert meta["seed"] == 3 and meta["rows_per_class"] == {"IIn": 2, "Ia": 5}
```

- [ ] **Step 2: Run them to see them fail**

Run: `$PY -m pytest tests/test_report.py -q`
Expected: FAIL with `ImportError` on `report`

- [ ] **Step 3: Implement `report.py`** to the interfaces above.

- [ ] **Step 4: Run the tests**

Run: `$PY -m pytest tests/test_report.py -q`
Expected: 6 passed

- [ ] **Step 5: Commit**

```bash
git add src/ztf_iv_forecasts/report.py tests/test_report.py
git commit -m "Add the strategy report table"
```

---

### Task 6: Figures

**Files:**
- Create: `src/ztf_iv_forecasts/figures.py`
- Test: `tests/test_figures.py`

**Interfaces:**
- Consumes: the table from Task 5 (columns `slice`, `sn_class`, `cadence`, `exposures`, `staggered`, `area_deg2`, `uses_budget`, the rates, the yields, the rate errors, `dt_q16`, `dt_q50`, `dt_q84`).
- Produces:
  - `plot_common_cadence(table, out_path)`: three panels against the common cadence, class `all`, with shared and staggered as different line styles.
    - Top, from slice `cadence_only`: the rate per 1000 deg² at one exposure, for all identified and for identified before peak, with error bars. This is the effect of cadence alone; the y-axis label says it is per 1000 deg².
    - Middle, from slice `common`: the yield per year at fixed budget, for all identified and for identified before peak, with error bars from the rate errors scaled by area. Each point is annotated with its exposure factor and its area.
    - Bottom, from slice `common`: the median Δt_disc with the 16–84% range as a band.
  - `plot_filter_importance(table, out_path)`: rows of slice `one_filter`. One panel per filter. Yield before peak, relative to the baseline strategy, against that filter's cadence, with one line per number of exposures.
  - `plot_area_depth(table, out_path)`: rows of slice `area_depth`. Yield per year and yield before peak against exposures per visit, one line per cadence, with each point annotated with its area in deg².
  - `main(argv=None)` with `--table`, `--out`; run as `python -m ztf_iv_forecasts.figures`. It writes `common_cadence.pdf`, `filter_importance.pdf` and `area_depth.pdf`.

`import matplotlib; matplotlib.use("Agg")` comes before any `pyplot` import. After a parquet round trip the `cadence` and `exposures` columns hold arrays instead of tuples; the plots accept either. A table with every rate at zero and every quantile NaN still gives three files; a ratio to a zero baseline is drawn as zero.

- [ ] **Step 1: Write the failing tests**

```python
import numpy as np
import pandas as pd
import pytest

from ztf_iv_forecasts.figures import main, plot_area_depth, plot_common_cadence, plot_filter_importance
from ztf_iv_forecasts.strategies import named_slices


def _table(scale):
    rows = []
    for name, strategies in named_slices().items():
        for s in strategies:
            for sn_class in ("Ia", "IIn", "all"):
                rate = scale / s.cost()
                per_year = s.area() / 1000 if s.is_kept() else np.nan
                rows.append({"slice": name, "sn_class": sn_class, "label": s.label(), "cadence": s.cadence,
                             "exposures": s.exposures, "staggered": s.staggered, "area_deg2": s.area(),
                             "uses_budget": s.is_kept(),
                             "rate": rate, "rate_se": 0.1 * rate, "rate_before_peak": 0.5 * rate,
                             "rate_before_peak_se": 0.05 * rate, "yield_per_year": rate * per_year,
                             "yield_before_peak_per_year": 0.5 * rate * per_year,
                             "dt_q16": 1.0 if scale else np.nan, "dt_q50": 3.0 if scale else np.nan,
                             "dt_q84": 6.0 if scale else np.nan})
    return pd.DataFrame(rows)


@pytest.mark.parametrize("scale", [1.0, 0.0])
def test_each_figure_is_written(tmp_path, scale):
    table = _table(scale)
    for plot, name in ((plot_common_cadence, "a.pdf"), (plot_filter_importance, "b.pdf"), (plot_area_depth, "c.pdf")):
        plot(table, tmp_path / name)
        assert (tmp_path / name).stat().st_size > 1000


def test_the_command_writes_all_three(tmp_path):
    _table(1.0).to_parquet(tmp_path / "strategy_table.parquet")
    main(["--table", str(tmp_path / "strategy_table.parquet"), "--out", str(tmp_path / "figs")])
    assert sorted(p.name for p in (tmp_path / "figs").iterdir()) == [
        "area_depth.pdf", "common_cadence.pdf", "filter_importance.pdf"]
```

- [ ] **Step 2: Run them to see them fail**

Run: `$PY -m pytest tests/test_figures.py -q`
Expected: FAIL with `ImportError` on `figures`

- [ ] **Step 3: Implement `figures.py`** to the interfaces above. Label every axis with its quantity and unit, and give every figure a legend.

- [ ] **Step 4: Run the tests**

Run: `$PY -m pytest tests/test_figures.py -q`
Expected: 3 passed

- [ ] **Step 5: Commit**

```bash
git add src/ztf_iv_forecasts/figures.py tests/test_figures.py
git commit -m "Add the strategy figures"
```

---

### Task 7: Run the post-processing on the pilot

**Files:**
- Create: `scripts/run_report.sh`
- Create: `docs/pilot/pilot-results.md`, `docs/pilot/figures/` (written by the script, then committed)

**Interfaces:**
- Consumes: `runs/pilot/*_reduced.parquet` from the simulation plan's pilot; the commands from Tasks 5 and 6.

`scripts/run_report.sh` takes the reduced directory, the output directory and the number of jobs (default 16). It sets `PYTHONPATH=src`, runs the report on the four named slices with seed 1, and runs the figures into `<output>/figures`. The same script, pointed at the production output, gives the final results.

- [ ] **Step 1: Write `scripts/run_report.sh`** and check it parses.

Run: `bash -n scripts/run_report.sh`
Expected: no output, exit status 0.

- [ ] **Step 2: Run the whole test suite**

Run: `$PY -m pytest -q`
Expected: all pass.

- [ ] **Step 3: Run the report on the pilot**

Run: `bash scripts/run_report.sh runs/pilot runs/pilot_report 16`
Expected: `runs/pilot_report/strategy_table.parquet`, `strategy_table.csv`, `report_meta.json`, and three PDFs in `runs/pilot_report/figures`.

- [ ] **Step 4: Write `docs/pilot/pilot-results.md`**

Copy the three figures to `docs/pilot/figures/`. The note contains:
- the `cadence_only` slice as a table for classes `Ia` and `all`: label and rate per 1000 deg² ± error, all identified and before peak. This is the effect of cadence alone;
- the `common` slice as a table for classes `Ia` and `all`: label, exposure factor, area, budget used, rate ± error, yield per year, yield before peak, and the three Δt_disc quantiles;
- for each class, the effective sample size reached under `g1x/3 r1x/3 i1x/3 shared`, with a plain statement of which classes the pilot is too small to say anything about;
- the sanity check from the design: the yield of `g1x/3 r1x/3 i1x/3 shared` next to the ZTF yields quoted in the abstracts of Goldstein et al. 2019 (arXiv:1809.10147) and Sagues Carracedo et al. 2024 (arXiv:2406.00052). Read both abstracts for the numbers, state each paper's selection next to it, and say whether ours agrees in order of magnitude. If it does not, say so plainly and do not adjust anything.

- [ ] **Step 5: Commit**

```bash
git add scripts/run_report.sh docs/pilot/pilot-results.md docs/pilot/figures
git commit -m "Add the report script and the pilot results"
```
