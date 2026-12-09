# Lensed-SN Simulation Pipeline Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Simulate unresolved strongly lensed SNe Ia and core-collapse SNe with lightcurvelynx at nightly g, r, i cadence, and reduce the output to per-system records with rate weights and noise-free light curves.

**Architecture:** One lightcurvelynx graph per SN class draws a source redshift, a lens (SIE plus shear, solved by `CausticsStrongLensSystem`), an SN, dust and a sky position. A small unresolved model sums the lensed images, and `simulate_lightcurves` evaluates it on a nightly observation table with no noise. A reduction step turns the simulation's parquet parts into one compact table per run. Noise, strategies and identification are a separate plan (`2026-12-09-postprocessing.md`).

**Tech Stack:** Python 3.12, lightcurvelynx (editable checkout), caustics (`feat/adaptive_refactor`), sncosmo, astropy, dustmaps, extinction, numpy, pandas, nested-pandas, pyarrow, pytest.

**Spec:** `docs/superpowers/specs/2026-12-09-lensed-sn-forecast-design.md` (sections 3, 5, 7, 8).

## Global Constraints

- **Interpreter.** `PY=/home/jacob/PhD/Projects/JOLTEON/.mamba/envs/JOLTEON/bin/python`. Never install, upgrade or remove packages. Run everything from the repository root (`/home/jacob/PhD/Projects/JOLTEON/ztf_iv_forecasts`); `pyproject.toml` puts `src` on the path for pytest, and scripts set `PYTHONPATH=src`.
- **Branch.** Work on `feat/simulation-pipeline`, never on `main`. One commit per task.
- **No library changes.** Do not edit lightcurvelynx or caustics. `LIGHTCURVELYNX_GUIDE.md` in `/home/jacob/PhD/Projects/JOLTEON/lightcurvelynx` describes its conventions.
- **Units.** Flux in nJy, time in days (MJD), wavelength in Å, sky angles in degrees, lens-plane angles in arcsec. AB magnitude of a flux F in nJy is `31.4 − 2.5 log10(F)`.
- **Cosmology.** astropy's default flat ΛCDM. Literature densities and rates quoted for H0 = 70 are multiplied by `(h/0.7)³`. Absolute magnitudes are used as quoted.
- **Picklable graph.** Every callable given to a lightcurvelynx node is a module-level function. No lambdas or closures in a graph: the model is pickled to worker processes.
- **Workers.** Single-threaded, not forked. `CASKADE_BACKEND=torch`.
- **Reproducibility.** Every random draw goes through a lightcurvelynx node or the `rng` passed to `simulate_lightcurves`. A run is fixed by its seed and settings.
- **SN classes.** Exactly `Ia`, `II`, `IIb`, `IIn`, `Ib`, `Ic`, `Ic-BL`.
- **Slow tests.** A test that calls the caustics solver or `simulate_lightcurves` is marked `@pytest.mark.slow`. `$PY -m pytest -m "not slow" -q` must finish in under a minute.
- **Node labels are an interface.** The reduction reads parameters by `"<node_label>.<output>"`. Use the labels and output names given in each task exactly.

## Review Focus

Failure modes the spec implies that are most likely to bite, each pinned by a test in the task that owns the code:

1. **One lens the solver cannot solve inside a batch.** The batch completes, the system is flagged, and the other systems' draws are unchanged. (Task 3)
2. **A source so distant that ZTF bands fall below the model's wavelength range** (g band at z = 2 is rest-frame 1225 Å). Flux is finite and non-negative, with no exception. (Tasks 5, 6)
3. **A failed or zero-image system reaching the unresolved model and the weights.** Its flux is zero and its weight is zero, with no NaN downstream. (Tasks 4, 9, 12)
4. **An image arriving so late that its light curve runs off the simulated window.** The system is marked `window_truncated`, not treated as complete. (Task 12)
5. **Rerunning a job into a directory that already holds its output.** The run refuses unless told to overwrite, and two seeds give different samples. (Task 11)

---

### Task 1: Scaffold, cosmology and fixed conditions

**Files:**
- Create: `pyproject.toml`, `.gitignore`, `src/ztf_iv_forecasts/__init__.py`
- Create: `src/ztf_iv_forecasts/cosmology.py`, `src/ztf_iv_forecasts/conditions.py`
- Test: `tests/test_cosmology.py`

**Interfaces:**
- Produces, in `cosmology.py`:
  - `COSMO: astropy.cosmology.FlatLambdaCDM` built from `default_cosmology.get()`'s `H0` and `Om0`
  - `H70_SCALE: float` = `(COSMO.h / 0.7) ** 3`
  - `dvc_dz_per_sr(z) -> np.ndarray` in Mpc³ sr⁻¹
  - `vc_per_sr(z) -> np.ndarray`, comoving volume out to z divided by 4π, in Mpc³ sr⁻¹
  - `distmod(z) -> np.ndarray` in mag
  - `caustics_cosmology(name: str = "cosmo") -> caustics.FlatLambdaCDM`, built as `resolved_example.py` lines 157–162 do
- Produces, in `conditions.py`:
  - `FILTERS = ("g", "r", "i")`
  - `DEPTH_5SIGMA = {"g": 20.88, "r": 20.65, "i": 20.52}`
  - `ZERO_POINT = {"g": 26.20, "r": 26.17, "i": 25.70}`
  - `GAIN = 6.2`, `MAX_EXPOSURES = 4`, `AB_ZP_NJY = 31.4`

- [ ] **Step 1: Create the branch and the scaffold**

```bash
git switch -c feat/simulation-pipeline
```

`pyproject.toml`:

```toml
[project]
name = "ztf_iv_forecasts"
version = "0.1.0"
requires-python = ">=3.11"

[tool.pytest.ini_options]
pythonpath = ["src"]
testpaths = ["tests"]
markers = ["slow: calls the caustics lens solver or runs a simulation"]
```

`.gitignore`: `__pycache__/`, `.pytest_cache/`, `runs/`, `.claude/worktrees/`.

- [ ] **Step 2: Write the failing test**

```python
import numpy as np
import pytest
from astropy.cosmology import default_cosmology

from ztf_iv_forecasts import conditions
from ztf_iv_forecasts.cosmology import COSMO, H70_SCALE, caustics_cosmology, distmod, dvc_dz_per_sr, vc_per_sr


def test_cosmology_is_the_astropy_default_made_flat():
    ref = default_cosmology.get()
    assert COSMO.H0 == ref.H0 and COSMO.Om0 == ref.Om0 and COSMO.Ok0 == 0.0


def test_h70_scale():
    assert H70_SCALE == pytest.approx((COSMO.h / 0.7) ** 3)
    assert 0.89 < H70_SCALE < 0.92


def test_volume_helpers_match_astropy():
    z = np.array([0.5, 1.0, 2.0])
    assert vc_per_sr(z) * 4 * np.pi == pytest.approx(COSMO.comoving_volume(z).value)
    assert dvc_dz_per_sr(z) == pytest.approx(COSMO.differential_comoving_volume(z).value)
    assert distmod(z) == pytest.approx(COSMO.distmod(z).value)


def test_caustics_cosmology_uses_the_same_parameters():
    cosmo = caustics_cosmology()
    assert float(cosmo.h0.value) == pytest.approx(COSMO.h)
    assert float(cosmo.Om0.value) == pytest.approx(COSMO.Om0)


def test_fixed_conditions():
    assert conditions.DEPTH_5SIGMA == {"g": 20.88, "r": 20.65, "i": 20.52}
    assert conditions.ZERO_POINT == {"g": 26.20, "r": 26.17, "i": 25.70}
    assert conditions.GAIN == 6.2 and conditions.MAX_EXPOSURES == 4
```

- [ ] **Step 3: Run it to see it fail**

Run: `$PY -m pytest tests/test_cosmology.py -q`
Expected: FAIL with `ModuleNotFoundError: No module named 'ztf_iv_forecasts'`

- [ ] **Step 4: Implement `cosmology.py` and `conditions.py`** to the interfaces above.

- [ ] **Step 5: Run the tests**

Run: `$PY -m pytest tests/test_cosmology.py -q`
Expected: 5 passed

- [ ] **Step 6: Commit**

```bash
git add pyproject.toml .gitignore src tests
git commit -m "Add project scaffold, cosmology and fixed conditions"
```

---

### Task 2: Lens population functions

**Files:**
- Create: `src/ztf_iv_forecasts/lens_population.py`
- Test: `tests/test_lens_population.py`

**Interfaces:**
- Consumes: `COSMO` from Task 1.
- Produces (all module-level, array in and array out):
  - Constants `SIGMA_MIN = 50.0`, `SIGMA_MAX = 400.0`, `PHI_STAR = 2.099e-2`, `SIGMA_STAR = 113.78`, `VDF_ALPHA = 0.94`, `VDF_BETA = 1.85`, `SHEAR_SCALE = 0.05`, `MAX_ELLIPTICITY = 0.8`, `FOV_FACTOR = 5.0`, `MIN_IMG_SEP_FRACTION = 0.01`, `MIN_IMG_SEP_MAX = 1e-2`
  - `vdf(sigma_vd)`: dn/dσ in Mpc⁻³ (km/s)⁻¹ for H0 = 70, with the `1/σ`:
    `PHI_STAR * (σ/σ*)**α * exp(-(σ/σ*)**β) * β / Γ(α/β) / σ`
  - `vdf_tilted(sigma_vd)` = `vdf(σ) * σ**4`
  - `n_lens() -> float`: integral of `vdf` over `[SIGMA_MIN, SIGMA_MAX]`
  - `mean_sigma4() -> float`: mean of σ⁴ under `vdf` normalised on that range
  - `lens_redshift_from_volume_quantile(source_redshift, volume_quantile)`: as `resolved_example.py` lines 81–109, with the redshift grid held at module level (0 to 3, 150,001 points)
  - `ellipticity_scale(sigma_vd)` = `0.378 - 5.72e-4 * σ`
  - `axis_ratio_from_quantile(ellipticity_quantile, sigma_vd)`: `q = 1 − e`, e from the Rayleigh of that scale truncated at `MAX_ELLIPTICITY`
  - `einstein_radius_arcsec(lens_redshift, source_redshift, sigma_vd)`
  - `shear_from_quantiles(shear_quantile, shear_angle) -> [gamma, gamma_1, gamma_2]`: `γ = SHEAR_SCALE * sqrt(-2 ln(1 − u))`, `γ1 = γ cos 2θ`, `γ2 = γ sin 2θ`
  - `mesh_settings(rein) -> [fov, min_img_sep]`: `fov = FOV_FACTOR * rein`, `min_img_sep = minimum(MIN_IMG_SEP_MAX, MIN_IMG_SEP_FRACTION * rein)`

- [ ] **Step 1: Write the failing test**

```python
import numpy as np
import pytest
from astropy import units as u
from astropy.constants import c
from scipy.integrate import quad

from ztf_iv_forecasts import lens_population as lp
from ztf_iv_forecasts.cosmology import COSMO


def test_vdf_has_the_one_over_sigma_form():
    norm = quad(lp.vdf, 0, np.inf)[0]
    mean = quad(lambda s: s * lp.vdf(s), 0, np.inf)[0] / norm
    assert norm == pytest.approx(2.099e-2, rel=1e-3)      # integrates to phi_*
    assert mean == pytest.approx(63.53, abs=0.05)         # Bernardi tabulates 63.70


def test_lens_density_and_moments():
    assert lp.n_lens() == pytest.approx(0.01081, rel=2e-3)
    assert lp.mean_sigma4() ** 0.25 == pytest.approx(129.3, abs=0.3)
    grid = np.linspace(50, 400, 20001)
    assert lp.vdf_tilted(grid) == pytest.approx(lp.vdf(grid) * grid**4)


def test_lens_redshift_is_uniform_in_volume_below_the_source():
    zs = np.full(5, 1.5)
    q = np.array([0.0, 0.125, 0.5, 0.9, 0.999999])
    zl = lp.lens_redshift_from_volume_quantile(zs, q)
    assert zl[0] == 0.0 and np.all(np.diff(zl) > 0) and np.all(zl < 1.5)
    dc = COSMO.comoving_distance(zl).value / COSMO.comoving_distance(1.5).value
    assert dc == pytest.approx(np.cbrt(q), abs=1e-4)


def test_massive_lenses_are_rounder():
    assert lp.ellipticity_scale(250.0) == pytest.approx(0.235)
    u_grid = (np.arange(20000) + 0.5) / 20000
    mean_q = {s: lp.axis_ratio_from_quantile(u_grid, np.full(20000, s)).mean() for s in (100.0, 250.0, 350.0)}
    assert mean_q[250.0] == pytest.approx(0.706, abs=0.01)
    assert mean_q[100.0] < mean_q[250.0] < mean_q[350.0]
    assert lp.axis_ratio_from_quantile(np.array([0.0, 0.999999]), np.array([100.0, 100.0])) == pytest.approx([1.0, 0.2], abs=1e-3)


def test_einstein_radius():
    zl, zs, sig = np.array([0.5]), np.array([2.0]), np.array([220.0])
    ratio = COSMO.angular_diameter_distance_z1z2(zl, zs) / COSMO.angular_diameter_distance(zs)
    want = (4 * np.pi * (sig / c.to_value(u.km / u.s)) ** 2 * ratio.value) * u.rad.to(u.arcsec)
    assert lp.einstein_radius_arcsec(zl, zs, sig) == pytest.approx(want)


def test_shear_draws():
    gamma, g1, g2 = lp.shear_from_quantiles(np.array([0.0, 1 - np.exp(-0.5)]), np.array([0.3, 0.3]))
    assert gamma == pytest.approx([0.0, 0.05])
    assert np.hypot(g1, g2) == pytest.approx(gamma)
    assert g1[1] == pytest.approx(0.05 * np.cos(0.6)) and g2[1] == pytest.approx(0.05 * np.sin(0.6))


def test_mesh_follows_the_einstein_radius():
    fov, sep = lp.mesh_settings(np.array([0.1, 1.0, 2.0]))
    assert fov == pytest.approx([0.5, 5.0, 10.0])
    assert sep == pytest.approx([1e-3, 1e-2, 1e-2])
```

- [ ] **Step 2: Run it to see it fail**

Run: `$PY -m pytest tests/test_lens_population.py -q`
Expected: FAIL with `ImportError` on `lens_population`

- [ ] **Step 3: Implement `lens_population.py`** to the interfaces above. `n_lens` and `mean_sigma4` use `scipy.integrate.quad` and cache their result.

- [ ] **Step 4: Run the tests**

Run: `$PY -m pytest tests/test_lens_population.py -q`
Expected: 7 passed

- [ ] **Step 5: Commit**

```bash
git add src/ztf_iv_forecasts/lens_population.py tests/test_lens_population.py
git commit -m "Add the lens population functions"
```

---

### Task 3: Lens nodes and a lens system that flags failures

**Files:**
- Create: `src/ztf_iv_forecasts/lens_system.py`
- Test: `tests/test_lens_system.py`

**Interfaces:**
- Consumes: Task 2's functions; `caustics_cosmology` from Task 1; `lightcurvelynx.models.caustics_lens_system.CausticsStrongLensSystem`.
- Produces:
  - `class FlaggedCausticsStrongLensSystem(CausticsStrongLensSystem)` with `OUTPUTS = CausticsStrongLensSystem.OUTPUTS + ("failed",)`
  - `@dataclass LensNodes` with fields `lens_redshift, sigma, axis_ratio, position_angle, shear, einstein_radius, mesh, system` (each a node)
  - `build_lens_nodes(source_redshift, *, tilt_sigma: bool = True) -> LensNodes`

Nodes built by `build_lens_nodes`, with these exact labels and outputs:

| `node_label` | Node | Outputs | Inputs |
|---|---|---|---|
| `lens_quantile` | `NumpyRandomFunc("uniform", low=0.0, high=1.0)` | `volume_quantile` | – |
| `lens_z` | `FunctionNode(lens_redshift_from_volume_quantile)` | `lens_redshift` | `source_redshift`, `volume_quantile` |
| `sigma` | `SamplePDF(vdf_tilted if tilt_sigma else vdf, domain=(SIGMA_MIN, SIGMA_MAX))` | `sigma_vd` | – |
| `ellipticity_quantile` | uniform 0–1 | `ellipticity_quantile` | – |
| `axis_ratio` | `FunctionNode(axis_ratio_from_quantile)` | `q` | `ellipticity_quantile`, `sigma_vd` |
| `position_angle` | uniform 0–2π | `phi` | – |
| `shear_quantile` | uniform 0–1 | `shear_quantile` | – |
| `shear_angle` | uniform 0–π | `shear_angle` | – |
| `shear` | `FunctionNode(shear_from_quantiles)` | `gamma`, `gamma_1`, `gamma_2` | `shear_quantile`, `shear_angle` |
| `einstein_radius` | `FunctionNode(einstein_radius_arcsec)` | `Rein` | `lens_redshift`, `source_redshift`, `sigma_vd` |
| `mesh` | `FunctionNode(mesh_settings)` | `fov`, `min_img_sep` | `rein` |
| `system` | `FlaggedCausticsStrongLensSystem` | its `OUTPUTS` | see below |

The `system` node wraps `caustics.SinglePlane(lenses=[caustics.SIE(name="sie", x0=0.0, y0=0.0, s=0.0), caustics.ExternalShear(name="shear", x0=0.0, y0=0.0)], name="lens")` on `caustics_cosmology()`, with `lens_parameters = {"lens.z_l": lens_z.lens_redshift, "sie.q": axis_ratio.q, "sie.phi": position_angle.phi, "sie.Rein": einstein_radius.Rein, "shear.gamma_1": shear.gamma_1, "shear.gamma_2": shear.gamma_2}`, `z_s=source_redshift`, `fov=mesh.fov`, `min_img_sep=mesh.min_img_sep`, `init_res=32`, `max_images=5`.

`FlaggedCausticsStrongLensSystem` overrides `_solve_system(self, lens, values, rng, device, system_index)`: it calls the parent and adds `row["failed"] = False`; on `RuntimeError` it returns a row with `failed = True`, `num_images = 0`, `n_draws = 0`, `macro_magnifications` all zero, every other per-image output a length-`max_images` array of NaN, and every other scalar NaN. `ValueError` still propagates (it marks a bad input, not a solver failure).

- [ ] **Step 1: Write the failing tests**

```python
import numpy as np
import pytest

from lightcurvelynx.math_nodes.np_random import NumpyRandomFunc
from lightcurvelynx.models.caustics_lens_system import CausticsStrongLensSystem
from ztf_iv_forecasts.lens_system import FlaggedCausticsStrongLensSystem, build_lens_nodes


def _nodes(**kwargs):
    zs = NumpyRandomFunc("uniform", low=0.3, high=1.5, outputs=["redshift"], node_label="source_z")
    return build_lens_nodes(zs.redshift, **kwargs)


def test_sigma_draws_respect_the_tilt():
    rng = np.random.default_rng(0)
    tilted = _nodes(tilt_sigma=True).sigma.sample_parameters(num_samples=20000, rng_info=rng)["sigma"]["sigma_vd"]
    plain = _nodes(tilt_sigma=False).sigma.sample_parameters(num_samples=20000, rng_info=rng)["sigma"]["sigma_vd"]
    assert tilted.min() >= 50.0 and tilted.max() <= 400.0
    assert tilted.mean() == pytest.approx(185.0, abs=3.0)
    assert plain.mean() == pytest.approx(101.4, abs=2.0)


@pytest.mark.slow
def test_population_draws_are_valid_lens_systems():
    state = _nodes().system.sample_parameters(num_samples=5, rng_info=np.random.default_rng(1))
    s = state["system"]
    assert not s["failed"].any() and np.all(s["area"] > 0)
    assert np.all((s["num_images"] >= 2) & (s["num_images"] <= 5))
    assert s["macro_magnifications"].shape == (5, 5)
    assert np.all(state["lens_z"]["lens_redshift"] < state["source_z"]["redshift"])
    assert np.all(state["mesh"]["min_img_sep"] <= 1e-2)


@pytest.mark.slow
def test_round_lens_cross_section_is_the_einstein_disc():
    import caustics
    from ztf_iv_forecasts.cosmology import caustics_cosmology
    cosmo = caustics_cosmology()
    lens = caustics.SinglePlane(cosmology=cosmo, name="lens", lenses=[
        caustics.SIE(cosmology=cosmo, name="sie", x0=0.0, y0=0.0, s=0.0),
        caustics.ExternalShear(cosmology=cosmo, name="shear", x0=0.0, y0=0.0)])
    system = FlaggedCausticsStrongLensSystem(
        lens, z_s=1.0, fov=5.0, init_res=32, min_img_sep=1e-2, max_images=5, node_label="system",
        lens_parameters={"lens.z_l": 0.3, "sie.q": 0.999, "sie.phi": 0.0, "sie.Rein": 1.0,
                         "shear.gamma_1": 0.0, "shear.gamma_2": 0.0})
    area = system.sample_parameters(num_samples=1, rng_info=np.random.default_rng(2))["system"]["area"]
    assert area == pytest.approx(np.pi, rel=0.03)


@pytest.mark.slow
def test_a_solver_failure_is_flagged_and_leaves_other_systems_unchanged(monkeypatch):
    clean = _nodes().system.sample_parameters(num_samples=3, rng_info=np.random.default_rng(3))["system"]
    original, calls = CausticsStrongLensSystem._solve_system, {"n": 0}

    def flaky(self, lens, values, rng, device, system_index):
        calls["n"] += 1
        if calls["n"] == 2:
            raise RuntimeError("system 1: the mesh did not close")
        return original(self, lens, values, rng, device, system_index)

    monkeypatch.setattr(CausticsStrongLensSystem, "_solve_system", flaky)
    got = _nodes().system.sample_parameters(num_samples=3, rng_info=np.random.default_rng(3))["system"]
    assert got["failed"].tolist() == [False, True, False]
    assert got["num_images"][1] == 0 and np.all(got["macro_magnifications"][1] == 0.0)
    assert np.isnan(got["area"][1]) and np.all(np.isnan(got["time_delays"][1]))
    for i in (0, 2):
        assert got["area"][i] == clean["area"][i]
        np.testing.assert_array_equal(got["macro_magnifications"][i], clean["macro_magnifications"][i])
```

- [ ] **Step 2: Run them to see them fail**

Run: `$PY -m pytest tests/test_lens_system.py -q`
Expected: FAIL with `ImportError` on `lens_system`

- [ ] **Step 3: Implement `lens_system.py`** to the interfaces and the node table above.

- [ ] **Step 4: Run the tests**

Run: `$PY -m pytest tests/test_lens_system.py -q`
Expected: 4 passed (about a minute; three are slow)

- [ ] **Step 5: Commit**

```bash
git add src/ztf_iv_forecasts/lens_system.py tests/test_lens_system.py
git commit -m "Add the lens nodes and a lens system that flags solver failures"
```

---

### Task 4: The unresolved lens model

**Files:**
- Create: `src/ztf_iv_forecasts/unresolved.py`
- Test: `tests/test_unresolved.py`

**Interfaces:**
- Consumes: `lightcurvelynx.models.multi_object_model.MultiObjectModel`, `lightcurvelynx.models.physical_model.SEDModel`.
- Produces: `class UnresolvedStrongLensModel(MultiObjectModel)` with
  `__init__(self, source_model, *, macro_magnifications, time_delays, num_images, node_label=None)`.

Behaviour, following `ResolvedStrongLensModel` in `lightcurvelynx/models/strong_lens_model.py` where it applies:
- It is a `MultiObjectModel` over `[source_model]`. Its `ra`, `dec`, `redshift`, `t0` and `distance` are linked to the source's, so `simulate_lightcurves` yields one row per system.
- `macro_magnifications`, `time_delays` and `num_images` are registered with `add_parameter(..., allow_gradient=False)`. The first two are fixed-width arrays; only the leading `num_images` entries are used, and padding (NaN or 0) is ignored.
- `apply_redshift` is `False`: the source applies its own redshift.
- `_evaluate_single(times, wavelengths, state, **kwargs)` returns `Σ_i μ_i · source_model.evaluate_sed(times − Δt_i, wavelengths, state, **kwargs)` over `i < num_images`, then applies this model's observer-frame effects. With `num_images == 0` it returns zeros.
- `_evaluate_bandfluxes_single` delegates to `SEDModel._evaluate_bandfluxes_single(self, ...)`. `minwave` and `maxwave` delegate to the source.
- A `BandfluxModel` source raises `TypeError` at construction.

- [ ] **Step 1: Write the failing tests**

```python
import numpy as np
import pandas as pd
import pytest

from lightcurvelynx.astro_utils.passbands import PassbandGroup
from lightcurvelynx.models.basic_models import LinearTimeModel
from lightcurvelynx.noise_models.base_noise_models import ConstantFluxNoiseModel
from lightcurvelynx.obstable.location_free_obstable import LocationFreeObsTable
from lightcurvelynx.simulate import simulate_lightcurves
from lightcurvelynx.survey_info import SurveyInfo
from ztf_iv_forecasts.unresolved import UnresolvedStrongLensModel

T0 = 100.0
TIMES = np.array([95.0, 100.0, 104.0, 112.5, 120.0, 140.0])
WAVES = np.array([4000.0, 6000.0, 8000.0])


def _source():
    # flux = 10 + 2 * max(0, t - t0), flat in wavelength
    return LinearTimeModel(linear_base=10.0, linear_scale=2.0, t0=T0, ra=10.0, dec=-30.0, redshift=0.0,
                           node_label="source")


def _lensed(mu, dt, n):
    return UnresolvedStrongLensModel(_source(), macro_magnifications=mu, time_delays=dt, num_images=n,
                                     node_label="lensed")


def _source_flux(t):
    return 10.0 + 2.0 * np.maximum(0.0, t - T0)


def _sed(model):
    state = model.sample_parameters(num_samples=1)
    return model.evaluate_sed(TIMES, WAVES, state)


def test_one_unit_image_is_the_source():
    sed = _sed(_lensed([1.0, np.nan], [0.0, np.nan], 1))
    assert sed.shape == (len(TIMES), len(WAVES))
    assert sed[:, 0] == pytest.approx(_source_flux(TIMES))


def test_images_are_scaled_shifted_and_summed():
    sed = _sed(_lensed([2.0, 0.5, 0.0], [0.0, 12.5, np.nan], 2))
    want = 2.0 * _source_flux(TIMES) + 0.5 * _source_flux(TIMES - 12.5)
    assert sed[:, 1] == pytest.approx(want)


def test_padding_beyond_num_images_is_ignored():
    sed = _sed(_lensed([2.0, 99.0, 99.0], [0.0, 3.0, 7.0], 1))
    assert sed[:, 0] == pytest.approx(2.0 * _source_flux(TIMES))


def test_a_system_without_images_has_no_flux():
    sed = _sed(_lensed([0.0, 0.0], [np.nan, np.nan], 0))
    assert np.all(sed == 0.0)


@pytest.mark.slow
def test_simulation_gives_one_row_per_system():
    nights = np.arange(90.0, 150.0)
    table = pd.DataFrame({"time": np.concatenate([nights, nights + 0.02]),
                          "filter": np.repeat(["g", "r"], len(nights))})
    survey = SurveyInfo(LocationFreeObsTable(table), passbands=PassbandGroup.from_preset("ZTF"),
                        noise_model=ConstantFluxNoiseModel(0.0))
    res = simulate_lightcurves(_lensed([2.0, 0.5], [0.0, 12.5], 2), 3, survey,
                               rng=np.random.default_rng(0), progress_bar=False)
    assert len(res) == 3
    lc = res.iloc[0]["lightcurve"]
    t = np.asarray(lc["mjd"], dtype=float)
    want = 2.0 * _source_flux(t) + 0.5 * _source_flux(t - 12.5)
    assert np.asarray(lc["flux_perfect"], dtype=float) == pytest.approx(want, rel=1e-6)
```

- [ ] **Step 2: Run them to see them fail**

Run: `$PY -m pytest tests/test_unresolved.py -q`
Expected: FAIL with `ImportError` on `unresolved`

- [ ] **Step 3: Implement `UnresolvedStrongLensModel`** as described.

- [ ] **Step 4: Run the tests**

Run: `$PY -m pytest tests/test_unresolved.py -q`
Expected: 5 passed

- [ ] **Step 5: Commit**

```bash
git add src/ztf_iv_forecasts/unresolved.py tests/test_unresolved.py
git commit -m "Add the unresolved strong-lens model"
```

---

### Task 5: SN Ia source

**Files:**
- Create: `src/ztf_iv_forecasts/sources_ia.py`
- Test: `tests/test_sources_ia.py`

**Interfaces:**
- Consumes: `COSMO`; lightcurvelynx's `SncosmoWrapperModel`, `X0FromDistMod`, `DistModFromRedshift`, `NumpyRandomFunc`, `FunctionNode`, `BasicMathNode`, `LinearDecay`, `ZeroPadding`.
- Produces:
  - `snia_rate(z) -> np.ndarray`, per Gpc³ per year for H0 = 70: `2.35e4 (1+z)**1.5` below z = 1, `2.35e4 * 2**1.5 * ((1+z)/2)**-0.5` from z = 1
  - `young_fraction(z)` = `1 / ((1+z)**-2.8 / 0.87 + 1)`
  - `stretch_from_draws(redshift, u_population, u_mode, gauss)`: the Nicolas et al. 2021 mixture. If `u_population < young_fraction(z)` the draw is from the high mode N(0.37, 0.61). Otherwise it is from the high mode when `u_mode < 0.51` and from the low mode N(−1.22, 0.56) when not. The value is `mean + sd * gauss`.
  - `build_snia_source(*, redshift, t0, ra, dec) -> SncosmoWrapperModel`

Nodes built by `build_snia_source` (labels and outputs exact):

| `node_label` | Node | Output |
|---|---|---|
| `stretch` | `FunctionNode(stretch_from_draws)` fed by three `NumpyRandomFunc` nodes (two uniform 0–1, one standard normal) | `x1` |
| `colour_intrinsic` | `NumpyRandomFunc("normal", loc=-0.085, scale=0.030)` | `c_int` |
| `colour_dust` | `NumpyRandomFunc("exponential", scale=0.155)` | `c_dust` |
| `colour` | `BasicMathNode("c_int + c_dust")` | `c` |
| `m_abs` | `NumpyRandomFunc("normal", loc=-19.3, scale=0.10)` | `m_abs` |
| `distmod` | `DistModFromRedshift(redshift, cosmology=COSMO)` | (default) |
| `x0` | `X0FromDistMod(distmod, x1, c, alpha=0.161, beta=3.05, m_abs)` | (default) |
| `source` | `SncosmoWrapperModel("salt3", t0, x0, x1, c, redshift, ra, dec, wave_extrapolation=(LinearDecay(500.0), None), time_extrapolation=(ZeroPadding(), LinearDecay(50.0)))` | – |

`snia_rate` and `young_fraction` accept scalars as well as arrays. No host-dust effect is added: the exponential colour tail is the host dust.

- [ ] **Step 1: Write the failing tests**

```python
import numpy as np
import pytest
import sncosmo

from lightcurvelynx.astro_utils.passbands import PassbandGroup
from ztf_iv_forecasts.sources_ia import build_snia_source, snia_rate, stretch_from_draws, young_fraction


def test_rate():
    assert snia_rate(np.array([0.0, 1.0, 2.0])) == pytest.approx([2.35e4, 6.647e4, 5.427e4], rel=1e-3)
    assert snia_rate(np.array([1.0 - 1e-9]))[0] == pytest.approx(snia_rate(np.array([1.0]))[0], rel=1e-6)


def test_young_fraction_and_stretch_population():
    assert young_fraction(np.array([0.0, 1.0])) == pytest.approx([0.465, 0.858], abs=2e-3)
    rng = np.random.default_rng(0)
    n = 400_000
    for z, mean in ((0.0, -0.05), (1.0, 0.26)):
        x1 = stretch_from_draws(np.full(n, z), rng.uniform(size=n), rng.uniform(size=n), rng.normal(size=n))
        assert x1.mean() == pytest.approx(mean, abs=0.01)


def test_colour_population_and_no_separate_host_dust():
    src = build_snia_source(redshift=0.3, t0=60100.0, ra=150.0, dec=20.0)
    c = src.sample_parameters(num_samples=200_000, rng_info=np.random.default_rng(1))["colour"]["c"]
    assert c.mean() == pytest.approx(0.070, abs=0.002)
    assert c.std() == pytest.approx(0.158, abs=0.003)
    assert src.rest_frame_effects == []


def _bandflux(src, times, band, state):
    return np.ravel(src.evaluate_bandfluxes(PassbandGroup.from_preset("ZTF"), times, np.full(len(times), band), state))


def test_light_curve_matches_sncosmo_for_the_sampled_parameters():
    src = build_snia_source(redshift=0.3, t0=60100.0, ra=150.0, dec=20.0)
    state = src.sample_parameters(num_samples=1, rng_info=np.random.default_rng(2))
    p = state["source"]
    model = sncosmo.Model("salt3")
    model.set(z=0.3, t0=60100.0, x0=p["x0"], x1=p["x1"], c=p["c"])
    times = 60100.0 + np.array([-10.0, 0.0, 10.0, 25.0])
    for band in "gri":
        want = model.bandflux("ztf" + band, times, zp=31.4, zpsys="ab")
        assert _bandflux(src, times, band, state) == pytest.approx(want, rel=0.01)
    peak_r = 31.4 - 2.5 * np.log10(_bandflux(src, np.array([60100.0]), "r", state)[0])
    assert 19.0 < peak_r < 25.5      # an SN Ia at z = 0.3, for any stretch and colour drawn


def test_a_source_beyond_the_model_wavelength_range_stays_finite():
    src = build_snia_source(redshift=2.0, t0=60100.0, ra=150.0, dec=20.0)
    state = src.sample_parameters(num_samples=1, rng_info=np.random.default_rng(3))
    times = 60100.0 + np.linspace(-80.0, 400.0, 25)
    for band in "gri":
        flux = _bandflux(src, times, band, state)
        assert np.all(np.isfinite(flux)) and np.all(flux >= 0.0)
```

- [ ] **Step 2: Run them to see them fail**

Run: `$PY -m pytest tests/test_sources_ia.py -q`
Expected: FAIL with `ImportError` on `sources_ia`

- [ ] **Step 3: Implement `sources_ia.py`** to the interfaces and the node table.

- [ ] **Step 4: Run the tests**

Run: `$PY -m pytest tests/test_sources_ia.py -q`
Expected: 5 passed

- [ ] **Step 5: Commit**

```bash
git add src/ztf_iv_forecasts/sources_ia.py tests/test_sources_ia.py
git commit -m "Add the SN Ia source population"
```

---

### Task 6: Core-collapse sources

**Files:**
- Create: `src/ztf_iv_forecasts/sources_cc.py`
- Test: `tests/test_sources_cc.py`

**Interfaces:**
- Consumes: `COSMO`, `distmod`; lightcurvelynx's `SEDModel`, `ExtinctionEffect`, `flam_to_fnu` (`lightcurvelynx.astro_utils.unit_utils`); sncosmo; the `extinction` package.
- Produces:
  - `CC_CLASSES = ("II", "IIb", "IIn", "Ib", "Ic", "Ic-BL")`
  - `CC_FRACTIONS`: Shivvers et al. 2017 as tabulated by Vincenzi et al. 2019, `{"II": 64.9, "IIb": 10.9, "IIn": 4.7, "Ib": 10.8, "Ic": 7.5, "Ic-BL": 1.1}` divided by their sum
  - `LF_TARGETS = {"II": (-15.97, 1.31), "IIn": (-17.90, 0.95), "IIb": (-16.69, 1.38), "Ib": (-16.07, 1.34), "Ic": (-16.75, 0.97), "Ic-BL": (-16.79, 0.95)}`: mean and r.m.s. of the peak absolute magnitude after host dust, Bessell R, **Vega**
  - `TEMPLATE_MAG_CORRECTION = {"v19-1993j-corr": -2.23, "v19-2011bm-corr": -3.30}` (see note)
  - `cc_rate(z, sn_class) -> np.ndarray`, per Gpc³ per year for H0 = 70: `1.01e5 * ψ(z)/ψ(0) * CC_FRACTIONS[sn_class]`, `ψ(z) = 0.015 (1+z)**2.7 / (1 + ((1+z)/2.9)**5.6)`
  - `templates_for_class(sn_class) -> list[str]`, sorted: sncosmo sources named `v19-*-corr` whose sncosmo type is `"SN " + sn_class`, with `v19-1999dn-corr` moved from IIb to Ib and `v19-1987a-corr` left out
  - `host_av_pdf(av)` = `exp(-av/1.7) + 4 exp(-av**2 / (2 * 0.6**2))` on `0 ≤ av ≤ 3`, zero outside
  - `host_av_from_quantile(u)`: inverse CDF of `host_av_pdf` (tabulated on a grid of at least 3001 points)
  - `R_EXTINCTION_COEFF: float`: `extinction.ccm89` at the effective wavelength of sncosmo's `bessellr`, for `A_V = 1`, `R_V = 3.1`
  - `native_peak_mag(template) -> float`: `sncosmo.get_source(template).peakmag("bessellr", "vega")` plus `TEMPLATE_MAG_CORRECTION.get(template, 0.0)`; cached
  - `@dataclass ClassCalibration(offset: float, smear: float, matched: bool)`
  - `calibrate_class(sn_class) -> ClassCalibration`
  - `mag_shift_for_template(template_index, smear_draw, *, shifts)`: `shifts[template_index] + smear_draw`
  - `class TemplateSetModel(SEDModel)` with `__init__(self, template_names, *, template_index, mag_shift, distmod, **kwargs)`
  - `build_cc_source(sn_class, *, redshift, t0, ra, dec) -> TemplateSetModel`

**Note on `TEMPLATE_MAG_CORRECTION`.** In sncosmo's files SN 1993J and SN 2011bm peak at M_R = −13.1 and −13.9, about 4 mag fainter than the rest of their classes. The DES simulation inputs that Vincenzi et al. 2021 used give these two templates their own offsets (−2.53 and −2.97 against class offsets of −0.30 and +0.33). The corrections here are those differences.

**Calibration.** With `M_j = native_peak_mag(j)` over a class's templates, and the mean and variance of `host_av_pdf` computed by quadrature:

```
offset = target_mean − mean_j(M_j) − R_EXTINCTION_COEFF · E[A_V]
smear² = target_rms² − var_j(M_j) − R_EXTINCTION_COEFF² · Var[A_V]
```

If `smear²` is negative, `smear = 0.0` and `matched = False`.

**`TemplateSetModel`.** `compute_sed(times, wavelengths, graph_state, **kwargs)` picks the sncosmo source at `int(template_index)`, evaluates `source.flux(times − t0, wavelengths)` at the source's default amplitude, multiplies by `10 ** (-0.4 * (distmod + mag_shift))` and converts with `flam_to_fnu` exactly as `SncosmoWrapperModel.compute_sed` does. `minwave`, `maxwave`, `minphase` and `maxphase` take `graph_state=None` and return the selected template's bound, or the most restrictive bound over all templates when no state is given. Any native correction for a template is part of its entry in `shifts`, not applied here.

Nodes built by `build_cc_source`:

| `node_label` | Node | Output |
|---|---|---|
| `template` | `NumpyRandomFunc("integers", low=0, high=len(templates))` | `template_index` |
| `host_av_quantile` | uniform 0–1 | `u` |
| `host_av` | `FunctionNode(host_av_from_quantile)` | `av` |
| `host_ebv` | `BasicMathNode("av / 3.1")` | `ebv` |
| `smear` | `NumpyRandomFunc("normal", loc=0.0, scale=calibration.smear)` | `smear_draw` |
| `mag_shift` | `FunctionNode(mag_shift_for_template, fixed_params={"shifts": ...})` | `mag_shift` |
| `distmod` | `DistModFromRedshift(redshift, cosmology=COSMO)` | (default) |
| `source` | `TemplateSetModel(templates, ..., wave_extrapolation=(LinearDecay(500.0), None), time_extrapolation=(ZeroPadding(), ZeroPadding()))` | – |

`shifts[j]` is `calibration.offset + TEMPLATE_MAG_CORRECTION.get(templates[j], 0.0)`. The source gets `ExtinctionEffect("ccm89", ebv=host_ebv.ebv, frame="rest", r_v=3.1, backend="extinction")`.

- [ ] **Step 1: Write the failing tests**

```python
import numpy as np
import pytest
import sncosmo

from lightcurvelynx.astro_utils.passbands import PassbandGroup
from ztf_iv_forecasts import sources_cc as cc
from ztf_iv_forecasts.cosmology import COSMO


def _bandflux(src, times, band, state):
    return np.ravel(src.evaluate_bandfluxes(PassbandGroup.from_preset("ZTF"), times, np.full(len(times), band), state))


def test_fractions_and_rate():
    assert sum(cc.CC_FRACTIONS.values()) == pytest.approx(1.0)
    assert cc.CC_FRACTIONS["II"] == pytest.approx(0.6496, abs=1e-4)
    total = sum(cc.cc_rate(np.array([0.0, 1.0]), k) for k in cc.CC_CLASSES)
    assert total == pytest.approx([1.01e5, 1.01e5 * 5.792], rel=1e-3)


def test_template_sets():
    counts = {k: len(cc.templates_for_class(k)) for k in cc.CC_CLASSES}
    assert counts == {"II": 22, "IIb": 11, "IIn": 6, "Ib": 13, "Ic": 7, "Ic-BL": 6}
    assert "v19-1999dn-corr" in cc.templates_for_class("Ib")
    assert all("1987a" not in name for k in cc.CC_CLASSES for name in cc.templates_for_class(k))


def test_host_dust_distribution():
    u = (np.arange(200_000) + 0.5) / 200_000
    av = cc.host_av_from_quantile(u)
    assert av.min() >= 0.0 and av.max() <= 3.0
    assert np.median(av) == pytest.approx(0.496, abs=0.005)
    assert av.mean() == pytest.approx(0.671, abs=0.005)
    assert cc.R_EXTINCTION_COEFF == pytest.approx(0.822, abs=0.003)


def test_outlier_templates_are_corrected():
    assert cc.native_peak_mag("v19-1993j-corr") == pytest.approx(-13.14 - 2.23, abs=0.02)
    assert cc.native_peak_mag("v19-2011bm-corr") == pytest.approx(-13.92 - 3.30, abs=0.02)


@pytest.mark.parametrize("sn_class", cc.CC_CLASSES)
def test_calibration_reproduces_the_luminosity_function(sn_class):
    cal = cc.calibrate_class(sn_class)
    assert cal.matched
    rng = np.random.default_rng(0)
    n = 400_000
    names = cc.templates_for_class(sn_class)
    native = np.array([cc.native_peak_mag(t) for t in names])[rng.integers(0, len(names), n)]
    peak = native + cal.offset + rng.normal(0.0, cal.smear, n) \
        + cc.R_EXTINCTION_COEFF * cc.host_av_from_quantile(rng.uniform(size=n))
    mean, rms = cc.LF_TARGETS[sn_class]
    assert peak.mean() == pytest.approx(mean, abs=0.02)
    assert peak.std() == pytest.approx(rms, abs=0.03)


def test_light_curve_matches_sncosmo_before_host_dust():
    src = cc.build_cc_source("IIn", redshift=0.2, t0=60100.0, ra=150.0, dec=20.0)
    state = src.sample_parameters(num_samples=1, rng_info=np.random.default_rng(1))
    p = state["source"]
    name = cc.templates_for_class("IIn")[int(p["template_index"])]
    model = sncosmo.Model(name)
    model.set(z=0.2, t0=60100.0)
    model.set_source_peakabsmag(sncosmo.get_source(name).peakmag("bessellr", "vega") + p["mag_shift"],
                                "bessellr", "vega", cosmo=COSMO)
    times = 60100.0 + np.array([0.0, 15.0, 40.0])
    src.rest_frame_effects.clear()        # compare the bare template; dust is tested separately
    for band in "gri":
        want = model.bandflux("ztf" + band, times, zp=31.4, zpsys="ab")
        assert _bandflux(src, times, band, state) == pytest.approx(want, rel=0.01)


def test_host_dust_dims_the_source():
    src = cc.build_cc_source("II", redshift=0.1, t0=60100.0, ra=150.0, dec=20.0)
    state = src.sample_parameters(num_samples=1, rng_info=np.random.default_rng(2))
    assert len(src.rest_frame_effects) == 1 and state["host_ebv"]["ebv"] == pytest.approx(state["host_av"]["av"] / 3.1)
    dusty = _bandflux(src, np.array([60110.0]), "g", state)[0]
    src.rest_frame_effects.clear()
    assert 0.0 < dusty <= _bandflux(src, np.array([60110.0]), "g", state)[0]


@pytest.mark.parametrize("sn_class", cc.CC_CLASSES)
def test_a_source_beyond_the_template_wavelength_range_stays_finite(sn_class):
    src = cc.build_cc_source(sn_class, redshift=2.0, t0=60100.0, ra=150.0, dec=20.0)
    state = src.sample_parameters(num_samples=1, rng_info=np.random.default_rng(3))
    times = 60100.0 + np.linspace(-200.0, 900.0, 25)
    for band in "gri":
        flux = _bandflux(src, times, band, state)
        assert np.all(np.isfinite(flux)) and np.all(flux >= 0.0)
```

- [ ] **Step 2: Run them to see them fail**

Run: `$PY -m pytest tests/test_sources_cc.py -q`
Expected: FAIL with `ImportError` on `sources_cc`

- [ ] **Step 3: Implement `sources_cc.py`** to the interfaces above.

- [ ] **Step 4: Run the tests**

Run: `$PY -m pytest tests/test_sources_cc.py -q`
Expected: 18 passed

- [ ] **Step 5: Commit**

```bash
git add src/ztf_iv_forecasts/sources_cc.py tests/test_sources_cc.py
git commit -m "Add the core-collapse source populations"
```

---

### Task 7: Sky positions and Milky Way dust

**Files:**
- Create: `src/ztf_iv_forecasts/sky.py`
- Test: `tests/test_sky.py`

**Interfaces:**
- Consumes: lightcurvelynx's `NumpyRandomFunc`, `DustmapWrapper`, `ExtinctionEffect`; `dustmaps.sfd`.
- Produces:
  - `B_MIN_DEG = 7.0`, `DEC_MIN_DEG = -31.0`
  - `class SkyPositionSampler(NumpyRandomFunc)` with `__init__(self, *, b_min_deg=B_MIN_DEG, dec_min_deg=DEC_MIN_DEG, **kwargs)` and outputs `ra`, `dec` in degrees: uniform over the sphere where `dec ≥ dec_min_deg` and `|b| ≥ b_min_deg`. Follow `ObsTableUniformRADECSampler.compute` in `lightcurvelynx/math_nodes/ra_dec_sampler.py` for the shape of `compute` (draw, reject, redraw the rejected; scalars when `num_samples == 1`).
  - `dustmaps_dir() -> pathlib.Path`: the environment variable `ZTF_IV_DUSTMAPS_DIR` if set, else `/home/jacob/PhD/Projects/JOLTEON/lightcurvelynx/data/dustmaps`
  - `class LazySFDQuery` with `__init__(self, data_dir=None)` and `query(self, coords)`: sets `dustmaps.config.config["data_dir"]` and builds `dustmaps.sfd.SFDQuery()` on first use in each process. It pickles as its `data_dir` only, so the maps are not shipped to workers.
  - `milky_way_dust(ra, dec) -> tuple[DustmapWrapper, ExtinctionEffect]`: `DustmapWrapper(LazySFDQuery(), ra=ra, dec=dec, node_label="mw_ebv")` and `ExtinctionEffect("fitzpatrick99", ebv=<that node>, frame="observer", r_v=3.1, backend="extinction")`

- [ ] **Step 1: Write the failing tests**

```python
import pickle

import numpy as np
import pytest
from astropy import units as u
from astropy.coordinates import SkyCoord

from ztf_iv_forecasts.sky import LazySFDQuery, SkyPositionSampler, milky_way_dust


def _draw(n, seed=0):
    state = SkyPositionSampler(node_label="sky").sample_parameters(num_samples=n, rng_info=np.random.default_rng(seed))
    return state["sky"]["ra"], state["sky"]["dec"]


def test_positions_avoid_the_plane_and_the_far_south():
    ra, dec = _draw(50_000)
    b = SkyCoord(ra * u.deg, dec * u.deg).galactic.b.deg
    assert dec.min() >= -31.0 and np.abs(b).min() >= 7.0
    assert ra.min() >= 0.0 and ra.max() < 360.0


def test_positions_are_uniform_over_the_allowed_sky():
    ra, dec = _draw(200_000)
    rng = np.random.default_rng(1)
    ref_ra = rng.uniform(0, 360, 2_000_000)
    ref_dec = np.degrees(np.arcsin(rng.uniform(-1, 1, 2_000_000)))
    ok = (ref_dec >= -31.0) & (np.abs(SkyCoord(ref_ra * u.deg, ref_dec * u.deg).galactic.b.deg) >= 7.0)
    for lo in (-31.0, 0.0, 30.0, 60.0):
        assert np.mean(dec > lo) == pytest.approx(np.mean(ref_dec[ok] > lo), abs=0.005)
    assert np.mean(ra < 180.0) == pytest.approx(np.mean(ref_ra[ok] < 180.0), abs=0.005)


def test_a_single_draw_is_scalar():
    ra, dec = _draw(1)
    assert np.ndim(ra) == 0 and np.ndim(dec) == 0


def test_dust_is_sfd_applied_in_the_observer_frame():
    from dustmaps.sfd import SFDQuery
    node, effect = milky_way_dust(ra=150.0, dec=20.0)
    assert effect.rest_frame is False
    ebv = node.sample_parameters(num_samples=1)["mw_ebv"]["ebv"]
    assert ebv == pytest.approx(float(LazySFDQuery().query(SkyCoord(150.0 * u.deg, 20.0 * u.deg))))
    assert ebv == pytest.approx(float(SFDQuery().query(SkyCoord(150.0 * u.deg, 20.0 * u.deg))))


def test_the_lazy_query_pickles_small():
    query = LazySFDQuery()
    query.query(SkyCoord(150.0 * u.deg, 20.0 * u.deg))
    assert len(pickle.dumps(query)) < 10_000
```

- [ ] **Step 2: Run them to see them fail**

Run: `$PY -m pytest tests/test_sky.py -q`
Expected: FAIL with `ImportError` on `sky`

- [ ] **Step 3: Implement `sky.py`** to the interfaces above.

- [ ] **Step 4: Run the tests**

Run: `$PY -m pytest tests/test_sky.py -q`
Expected: 5 passed

- [ ] **Step 5: Commit**

```bash
git add src/ztf_iv_forecasts/sky.py tests/test_sky.py
git commit -m "Add the sky sampler and Milky Way dust"
```

---

### Task 8: The nightly observation table

**Files:**
- Create: `src/ztf_iv_forecasts/survey.py`
- Test: `tests/test_survey.py`

**Interfaces:**
- Consumes: `FILTERS`; lightcurvelynx's `LocationFreeObsTable`, `SurveyInfo`, `PassbandGroup`, `ConstantFluxNoiseModel`.
- Produces:
  - `MJD_START = 60000.0`, `N_NIGHTS = 1300`
  - `NIGHT_FRACTION = {"g": 0.30, "r": 0.32, "i": 0.34}`: the time of each filter's epoch within a night
  - `T0_MIN = 60200.0`, `T0_MAX = 60565.0`: the range of SN reference times, one year
  - `REST_WINDOW = {"Ia": (-25.0, 110.0)}` and `(-55.0, 220.0)` for every core-collapse class: rest-frame days around `t0` that are simulated
  - `nightly_survey(n_nights: int = N_NIGHTS) -> SurveyInfo`: a `LocationFreeObsTable` with one row per night and filter at `MJD_START + night + NIGHT_FRACTION[f]`, ZTF passbands, and `ConstantFluxNoiseModel(0.0)`

With sources out to z = 2 the widest window is 165 days before and 660 days after `t0`, which fits between `MJD_START` and the last night.

- [ ] **Step 1: Write the failing test**

```python
import numpy as np

from ztf_iv_forecasts import survey


def test_the_table_has_one_epoch_per_night_and_filter():
    info = survey.nightly_survey(10)
    table = info.obstable
    assert len(table) == 30
    for f in "gri":
        times = np.sort(table["time"][table["filter"] == f].to_numpy())
        assert np.allclose(times, 60000.0 + np.arange(10) + survey.NIGHT_FRACTION[f])
    assert sorted(info.passbands.filters) == ["g", "i", "r"]


def test_every_light_curve_fits_inside_the_table():
    last = survey.MJD_START + survey.N_NIGHTS - 1
    for before, after in survey.REST_WINDOW.values():
        assert survey.T0_MIN + 3.0 * before >= survey.MJD_START
        assert survey.T0_MAX + 3.0 * after <= last
    assert survey.T0_MAX - survey.T0_MIN == 365.0
    assert set(survey.REST_WINDOW) == {"Ia", "II", "IIb", "IIn", "Ib", "Ic", "Ic-BL"}
```

- [ ] **Step 2: Run it to see it fail**

Run: `$PY -m pytest tests/test_survey.py -q`
Expected: FAIL with `ImportError` on `survey`

- [ ] **Step 3: Implement `survey.py`** to the interfaces above.

- [ ] **Step 4: Run the tests**

Run: `$PY -m pytest tests/test_survey.py -q`
Expected: 2 passed

- [ ] **Step 5: Commit**

```bash
git add src/ztf_iv_forecasts/survey.py tests/test_survey.py
git commit -m "Add the nightly observation table"
```

---

### Task 9: Rate weights

**Files:**
- Create: `src/ztf_iv_forecasts/weights.py`
- Test: `tests/test_weights.py`

**Interfaces:**
- Consumes: `dvc_dz_per_sr`, `vc_per_sr`, `H70_SCALE`; `n_lens`, `mean_sigma4`; `snia_rate`; `cc_rate`.
- Produces:
  - `SR_PER_1000_DEG2 = 1000 * (np.pi / 180) ** 2` (0.30462)
  - `ARCSEC2_TO_SR = (np.pi / 180 / 3600) ** 2`
  - `sn_rate(sn_class, z) -> np.ndarray`: per Gpc³ per year for H0 = 70; `snia_rate` for `"Ia"`, `cc_rate` otherwise; `ValueError` for an unknown class
  - `rate_weight(sn_class, z_source, sigma_vd, area_arcsec2, *, z_min, z_max, tilted) -> np.ndarray` in yr⁻¹ sr⁻¹ per sample:

    ```
    w = (z_max − z_min) · [sn_rate · 1e-9 · H70_SCALE / (1 + z_s)] · dvc_dz_per_sr(z_s)
        · vc_per_sr(z_s) · [n_lens() · H70_SCALE] · ratio · area_arcsec2 · ARCSEC2_TO_SR
    ```

    with `ratio = mean_sigma4() / sigma_vd**4` when `tilted`, else 1. A NaN area (a failed system) gives a weight of 0.

The rate per 1000 deg² under a strategy is `SR_PER_1000_DEG2 * mean(w * I)` over **all** samples.

- [ ] **Step 1: Write the failing tests**

```python
import numpy as np
import pytest
from astropy import units as u
from astropy.constants import c
from scipy.integrate import quad

from ztf_iv_forecasts import lens_population as lp
from ztf_iv_forecasts import weights as w
from ztf_iv_forecasts.cosmology import COSMO, H70_SCALE, dvc_dz_per_sr


def _sis_optical_depth(z):
    # 16 pi^3 n <sigma^4> / c^4 * D_c^3 / 30, flat universe, constant comoving density
    dc = COSMO.comoving_distance(z).value
    return 16 * np.pi**3 * lp.n_lens() * H70_SCALE * lp.mean_sigma4() / c.to_value(u.km / u.s) ** 4 * dc**3 / 30


def _draw(n, tilted, rng):
    grid = np.linspace(lp.SIGMA_MIN, lp.SIGMA_MAX, 20001)
    pdf = lp.vdf_tilted(grid) if tilted else lp.vdf(grid)
    cdf = np.cumsum(pdf) / pdf.sum()
    return np.interp(rng.uniform(size=n), cdf, grid)


@pytest.mark.parametrize("tilted", [False, True])
def test_weights_reproduce_the_sis_optical_depth(tilted):
    rng = np.random.default_rng(0)
    n, zs = 400_000, 1.0
    sigma = _draw(n, tilted, rng)
    zl = lp.lens_redshift_from_volume_quantile(np.full(n, zs), rng.uniform(size=n))
    area = np.pi * lp.einstein_radius_arcsec(zl, np.full(n, zs), sigma) ** 2
    wt = w.rate_weight("Ia", np.full(n, zs), sigma, area, z_min=0.0, z_max=1.0, tilted=tilted)
    source_factor = w.sn_rate("Ia", zs) * 1e-9 * H70_SCALE / (1 + zs) * dvc_dz_per_sr(zs)
    assert wt.mean() / source_factor == pytest.approx(_sis_optical_depth(zs), rel=0.03 if not tilted else 0.01)
    assert _sis_optical_depth(1.0) == pytest.approx(2.2e-4, rel=0.1)


def test_weights_integrate_to_the_all_sky_lensed_rate():
    rng = np.random.default_rng(1)
    n = 400_000
    zs = rng.uniform(0.01, 2.0, n)
    sigma = _draw(n, True, rng)
    zl = lp.lens_redshift_from_volume_quantile(zs, rng.uniform(size=n))
    area = np.pi * lp.einstein_radius_arcsec(zl, zs, sigma) ** 2
    wt = w.rate_weight("Ia", zs, sigma, area, z_min=0.01, z_max=2.0, tilted=True)
    want = quad(lambda z: float(w.sn_rate("Ia", z)) * 1e-9 * H70_SCALE / (1 + z)
                * float(dvc_dz_per_sr(z)) * _sis_optical_depth(z), 0.01, 2.0)[0]
    assert wt.mean() == pytest.approx(want, rel=0.02)


def test_failed_systems_and_unknown_classes():
    wt = w.rate_weight("II", np.array([0.5, 0.5]), np.array([200.0, 200.0]), np.array([np.nan, 1.0]),
                       z_min=0.01, z_max=2.0, tilted=True)
    assert wt[0] == 0.0 and wt[1] > 0.0
    with pytest.raises(ValueError):
        w.sn_rate("Ibn", 0.5)
    assert w.SR_PER_1000_DEG2 == pytest.approx(0.30462, rel=1e-4)
```

- [ ] **Step 2: Run them to see them fail**

Run: `$PY -m pytest tests/test_weights.py -q`
Expected: FAIL with `ImportError` on `weights`

- [ ] **Step 3: Implement `weights.py`** to the interfaces above.

- [ ] **Step 4: Run the tests**

Run: `$PY -m pytest tests/test_weights.py -q`
Expected: 4 passed

- [ ] **Step 5: Commit**

```bash
git add src/ztf_iv_forecasts/weights.py tests/test_weights.py
git commit -m "Add the rate weights"
```

---

### Task 10: Assembling the model for a class

**Files:**
- Create: `src/ztf_iv_forecasts/model.py`
- Test: `tests/test_model.py`

**Interfaces:**
- Consumes: `build_lens_nodes` (Task 3), `UnresolvedStrongLensModel` (Task 4), `build_snia_source` (Task 5), `build_cc_source`, `CC_CLASSES` (Task 6), `SkyPositionSampler`, `milky_way_dust` (Task 7), `nightly_survey`, `REST_WINDOW`, `T0_MIN`, `T0_MAX`, `N_NIGHTS` (Task 8).
- Produces:
  - `SN_CLASSES = ("Ia",) + CC_CLASSES`
  - `Z_MIN = 0.01`, `Z_MAX_DEFAULT = 2.0`
  - `@dataclass SimulationSetup(model, survey, rest_window: tuple[float, float], settings: dict)`
  - `build_setup(sn_class, *, z_max=Z_MAX_DEFAULT, tilt_sigma=True, n_nights=N_NIGHTS) -> SimulationSetup`

`settings` holds `sn_class`, `z_min`, `z_max`, `tilt_sigma`, `n_nights`, `rest_window`. An unknown class raises `ValueError`.

The graph, with exact labels and outputs:

| `node_label` | Node | Output |
|---|---|---|
| `source_z` | `NumpyRandomFunc("uniform", low=Z_MIN, high=z_max)` | `redshift` |
| `explosion` | `NumpyRandomFunc("uniform", low=T0_MIN, high=T0_MAX)` | `t0` |
| `sky` | `SkyPositionSampler()` | `ra`, `dec` |
| `source` | the class's source, built from `source_z.redshift`, `explosion.t0`, `sky.ra`, `sky.dec` | – |
| `mw_ebv` | from `milky_way_dust(sky.ra, sky.dec)`; its effect is added to the source after any host dust | `ebv` |
| lens nodes | `build_lens_nodes(source_z.redshift, tilt_sigma=tilt_sigma)` | as Task 3 |
| `lensed` | `UnresolvedStrongLensModel(source, macro_magnifications=system.macro_magnifications, time_delays=system.time_delays, num_images=system.num_images)` | – |

- [ ] **Step 1: Write the failing tests**

```python
import cloudpickle
import numpy as np
import pytest

from lightcurvelynx.simulate import simulate_lightcurves
from ztf_iv_forecasts.model import SN_CLASSES, build_setup

KEYS = ["source_z.redshift", "explosion.t0", "sky.ra", "sky.dec", "mw_ebv.ebv", "lens_z.lens_redshift",
        "sigma.sigma_vd", "axis_ratio.q", "shear.gamma", "einstein_radius.Rein", "system.area",
        "system.failed", "system.num_images", "system.macro_magnifications", "system.time_delays"]


def test_classes_and_settings():
    assert SN_CLASSES == ("Ia", "II", "IIb", "IIn", "Ib", "Ic", "Ic-BL")
    setup = build_setup("Ia", z_max=1.2, tilt_sigma=False, n_nights=900)
    assert setup.settings == {"sn_class": "Ia", "z_min": 0.01, "z_max": 1.2, "tilt_sigma": False,
                              "n_nights": 900, "rest_window": (-25.0, 110.0)}
    with pytest.raises(ValueError):
        build_setup("Ibn")


@pytest.mark.slow
@pytest.mark.parametrize("sn_class,extra", [("Ia", ["stretch.x1", "colour.c"]),
                                           ("IIn", ["template.template_index", "host_av.av", "mag_shift.mag_shift"])])
def test_a_class_simulates_end_to_end(sn_class, extra):
    setup = build_setup(sn_class, z_max=0.8)
    res = simulate_lightcurves(setup.model, 3, setup.survey, rest_time_window_offset=setup.rest_window,
                               rng=np.random.default_rng(0), progress_bar=False)
    assert len(res) == 3
    for _, row in res.iterrows():
        params = row["params"]
        assert all(key in params for key in KEYS + extra)
        flux = np.asarray(row["lightcurve"]["flux_perfect"], dtype=float)
        assert len(flux) > 100 and np.all(np.isfinite(flux)) and np.all(flux >= 0.0) and flux.max() > 0.0
        assert set(np.asarray(row["lightcurve"]["filter"], dtype=str)) == {"g", "r", "i"}
        assert params["lens_z.lens_redshift"] < params["source_z.redshift"]


@pytest.mark.slow
def test_the_model_survives_pickling_to_a_worker():
    setup = build_setup("Ia")
    clone = cloudpickle.loads(cloudpickle.dumps(setup.model))
    state = clone.sample_parameters(num_samples=2, rng_info=np.random.default_rng(1))
    assert state["system"]["area"].shape == (2,)
```

- [ ] **Step 2: Run them to see them fail**

Run: `$PY -m pytest tests/test_model.py -q`
Expected: FAIL with `ImportError` on `model`

- [ ] **Step 3: Implement `model.py`** to the interfaces and the graph table.

- [ ] **Step 4: Run the tests**

Run: `$PY -m pytest tests/test_model.py -q`
Expected: 4 passed

- [ ] **Step 5: Commit**

```bash
git add src/ztf_iv_forecasts/model.py tests/test_model.py
git commit -m "Assemble the simulation model for each SN class"
```

---

### Task 11: The simulation command

**Files:**
- Create: `src/ztf_iv_forecasts/simulate.py`
- Test: `tests/test_simulate.py`

**Interfaces:**
- Consumes: `build_setup`, `SN_CLASSES` (Task 10); `lightcurvelynx.simulate.simulate_lightcurves`.
- Produces:
  - `run(sn_class, num_samples, seed, out_dir, *, num_jobs=1, batch_size=1000, z_max=Z_MAX_DEFAULT, tilt_sigma=True, overwrite=False) -> list[pathlib.Path]`
  - `main(argv=None)` with flags `--sn-class`, `--num-samples`, `--seed`, `--out`, `--num-jobs`, `--batch-size`, `--z-max`, `--no-tilt`, `--overwrite`; run as `python -m ztf_iv_forecasts.simulate`

`run` calls `simulate_lightcurves(setup.model, num_samples, setup.survey, rest_time_window_offset=setup.rest_window, rng=np.random.default_rng(seed), output_file_path=out_dir / f"{sn_class}_seed{seed}.parquet", num_jobs=num_jobs, batch_size=batch_size)`. lightcurvelynx names the files `..._part<N>.parquet` when it splits the run and `{sn_class}_seed{seed}.parquet` when it does not; `run` returns whatever was written.

It also writes `{sn_class}_seed{seed}_meta.json` with the setup's `settings` plus `num_samples`, `seed`, `batch_size`, the lightcurvelynx and caustics versions, and this repository's commit (`None` if it cannot be read). If any file matching `{sn_class}_seed{seed}*` already exists in `out_dir`, `run` raises `FileExistsError` unless `overwrite` is true, in which case it deletes them first.

- [ ] **Step 1: Write the failing tests**

```python
import json

import nested_pandas as npd
import numpy as np
import pytest

from ztf_iv_forecasts.simulate import main, run


def _params(paths, key):
    return np.concatenate([[row["params"][key] for _, row in npd.read_parquet(p).iterrows()] for p in sorted(paths)])


@pytest.mark.slow
def test_a_parallel_run_writes_parts_and_metadata(tmp_path):
    paths = run("Ia", 4, 7, tmp_path, num_jobs=2, batch_size=2, z_max=0.8)
    assert len(paths) == 2 and all(p.exists() for p in paths)
    assert sum(len(npd.read_parquet(p)) for p in paths) == 4
    meta = json.loads((tmp_path / "Ia_seed7_meta.json").read_text())
    assert meta["sn_class"] == "Ia" and meta["num_samples"] == 4 and meta["seed"] == 7
    assert meta["z_max"] == 0.8 and meta["tilt_sigma"] is True and "lightcurvelynx_version" in meta


@pytest.mark.slow
def test_runs_are_reproducible_and_seeds_differ(tmp_path):
    a = _params(run("Ia", 2, 11, tmp_path / "a", z_max=0.8), "system.area")
    b = _params(run("Ia", 2, 11, tmp_path / "b", z_max=0.8), "system.area")
    c = _params(run("Ia", 2, 12, tmp_path / "c", z_max=0.8), "system.area")
    assert np.array_equal(a, b) and not np.array_equal(a, c)


@pytest.mark.slow
def test_existing_output_is_not_overwritten_silently(tmp_path):
    run("Ia", 1, 3, tmp_path, z_max=0.8)
    with pytest.raises(FileExistsError):
        run("Ia", 1, 3, tmp_path, z_max=0.8)
    assert len(run("Ia", 1, 3, tmp_path, z_max=0.8, overwrite=True)) == 1


def test_the_command_line_rejects_an_unknown_class(tmp_path):
    with pytest.raises(SystemExit):
        main(["--sn-class", "Ibn", "--num-samples", "1", "--seed", "1", "--out", str(tmp_path)])
```

- [ ] **Step 2: Run them to see them fail**

Run: `$PY -m pytest tests/test_simulate.py -q`
Expected: FAIL with `ImportError` on `simulate`

- [ ] **Step 3: Implement `simulate.py`** to the interfaces above. `run` creates `out_dir` if needed.

- [ ] **Step 4: Run the tests**

Run: `$PY -m pytest tests/test_simulate.py -q`
Expected: 4 passed

- [ ] **Step 5: Commit**

```bash
git add src/ztf_iv_forecasts/simulate.py tests/test_simulate.py
git commit -m "Add the simulation command"
```

---

### Task 12: Reducing the simulation output

**Files:**
- Create: `src/ztf_iv_forecasts/reduce.py`
- Test: `tests/test_reduce.py`

**Interfaces:**
- Consumes: `rate_weight` (Task 9); `einstein_radius` values from the parameters; `DEPTH_5SIGMA`, `MAX_EXPOSURES`, `FILTERS`, `AB_ZP_NJY` (Task 1); `NIGHT_FRACTION` (Task 8); the files written by Task 11.
- Produces:
  - `FAINT_MARGIN_MAG = 1.5`, `TRUNCATION_MARGIN_DAYS = 10.0`
  - `dense_light_curve(mjd, filters, flux) -> tuple[int, np.ndarray]`: `night0` (the integer MJD of the first night) and a `float32` array of shape `(n_nights, 3)` in `FILTERS` order, NaN where a night has no epoch in that filter
  - `peak_time(night0, flux) -> float`: the time of the brightest finite point over all filters, refined with a parabola through it and its two neighbours in the same filter when both are finite; NaN if nothing is positive
  - `peak_mags(flux) -> np.ndarray`: the noise-free peak AB magnitude per filter, `inf` where there is no positive flux
  - `is_kept(peak_mags, margin=FAINT_MARGIN_MAG) -> bool`: true if in any filter `peak_mag < DEPTH_5SIGMA[f] + 1.25 log10(MAX_EXPOSURES) + margin`
  - `reduce_row(params, mjd, filters, flux, settings, *, faint_margin_mag=FAINT_MARGIN_MAG) -> dict`: one system's output row (every column below except `seed` and `sample_id`). `params` is the system's `"<node_label>.<output>"` dictionary, `mjd`, `filters` and `flux` are its light-curve columns (`flux` is `flux_perfect`), and `settings` is the run's metadata dictionary
  - `reduce_run(run_dir, sn_class, seed, *, faint_margin_mag=FAINT_MARGIN_MAG) -> pathlib.Path`: applies `reduce_row` to every system and writes `{sn_class}_seed{seed}_reduced.parquet`
  - `load_reduced(paths) -> pandas.DataFrame`: the concatenation of reduced files
  - `main(argv=None)` with `--run-dir`, `--sn-class`, `--seed`, `--delete-parts`; run as `python -m ztf_iv_forecasts.reduce`

One row per simulated system, kept or not, in simulation order:

| Column | Type | Meaning |
|---|---|---|
| `sn_class`, `seed`, `sample_id` | str, int, int | `sample_id` counts from 0 within the run |
| `z_source`, `z_lens`, `sigma_vd`, `einstein_radius`, `axis_ratio`, `shear` | float | from `source_z.redshift`, `lens_z.lens_redshift`, `sigma.sigma_vd`, `einstein_radius.Rein`, `axis_ratio.q`, `shear.gamma` |
| `num_images`, `mu_total`, `max_delay` | int, float, float | sum of the active magnifications; largest active delay in days (0 with no images) |
| `area_arcsec2`, `failed` | float, bool | `system.area`, `system.failed` |
| `ra`, `dec`, `ebv_mw`, `t0` | float | `sky.ra`, `sky.dec`, `mw_ebv.ebv`, `explosion.t0` |
| `x1`, `c` | float | SN Ia only, else NaN |
| `template_index`, `host_av`, `mag_shift` | int, float, float | core-collapse only, else −1, NaN, NaN |
| `weight` | float | `rate_weight(...)` with the run's `z_min`, `z_max` and `tilt_sigma` from the metadata; 0 for a failed system |
| `weight_sis` | float | the same with `area = π · einstein_radius²`; finite for failed systems too |
| `t_peak` | float | `peak_time`, MJD |
| `peak_mag_g`, `peak_mag_r`, `peak_mag_i` | float | `peak_mags` |
| `kept` | bool | `is_kept` and not `failed` |
| `window_truncated` | bool | `t0 + max_delay > last simulated epoch − TRUNCATION_MARGIN_DAYS` |
| `night0` | int | −1 when not kept |
| `flux_g`, `flux_r`, `flux_i` | list of float32 | nightly noise-free flux from `night0`; empty when not kept |

- [ ] **Step 1: Write the failing tests**

```python
import numpy as np
import pandas as pd
import pytest

from ztf_iv_forecasts import reduce as rd
from ztf_iv_forecasts.simulate import run


def test_dense_light_curve_aligns_filters_on_nights():
    mjd = np.array([60010.30, 60010.32, 60011.30, 60011.34, 60012.32])
    night0, flux = rd.dense_light_curve(mjd, np.array(["g", "r", "g", "i", "r"]), np.array([1.0, 2.0, 3.0, 4.0, 5.0]))
    assert night0 == 60010 and flux.shape == (3, 3) and flux.dtype == np.float32
    want = np.array([[1.0, 2.0, np.nan], [3.0, np.nan, 4.0], [np.nan, 5.0, np.nan]])
    np.testing.assert_array_equal(flux, want.astype(np.float32))


def test_peak_time_is_refined_between_nights():
    nights = np.arange(40.0)
    flux = np.full((40, 3), np.nan, dtype=np.float32)
    flux[:, 1] = 1000.0 - 2.0 * (nights + 0.32 - 20.75) ** 2      # r peaks at night 20.75 after night0
    flux[:, 0] = 100.0
    assert rd.peak_time(60000, flux) == pytest.approx(60020.75, abs=0.01)
    assert np.isnan(rd.peak_time(60000, np.zeros((5, 3), dtype=np.float32)))


def test_peak_mags_and_the_faint_cut():
    flux = np.zeros((4, 3), dtype=np.float32)
    flux[2, 0] = 10 ** (-0.4 * (21.0 - 31.4))
    mags = rd.peak_mags(flux)
    assert mags[0] == pytest.approx(21.0, abs=1e-3) and np.isinf(mags[1]) and np.isinf(mags[2])
    deepest_g = 20.88 + 1.25 * np.log10(4)
    assert rd.is_kept(np.array([deepest_g + 1.49, np.inf, np.inf]))
    assert not rd.is_kept(np.array([deepest_g + 1.51, np.inf, np.inf]))
    assert not rd.is_kept(np.array([np.inf, np.inf, np.inf]))


@pytest.mark.slow
def test_a_run_reduces_to_one_row_per_system(tmp_path):
    run("Ia", 6, 5, tmp_path, num_jobs=2, batch_size=3, z_max=0.6)
    df = rd.load_reduced([rd.reduce_run(tmp_path, "Ia", 5)])
    assert len(df) == 6 and df["sample_id"].tolist() == list(range(6))
    assert (df["sn_class"] == "Ia").all() and (df["seed"] == 5).all()
    assert np.all(df["weight"] >= 0) and np.all(np.isfinite(df["weight_sis"])) and (df["template_index"] == -1).all()
    for _, row in df.iterrows():
        if row["kept"]:
            n = len(row["flux_g"])
            assert n == len(row["flux_r"]) == len(row["flux_i"]) > 50 and row["night0"] > 60000
            assert row["night0"] <= row["t_peak"] <= row["night0"] + n
        else:
            assert len(row["flux_g"]) == 0 and row["night0"] == -1
        assert isinstance(row["window_truncated"], (bool, np.bool_))


SETTINGS = {"sn_class": "Ia", "z_min": 0.01, "z_max": 2.0, "tilt_sigma": True}


def _system(*, failed, area, num_images, delays, peak_flux):
    """Parameters and a nightly g, r, i light curve (MJD 60250-60450) peaking at t0 = 60300."""
    params = {"source_z.redshift": 0.5, "lens_z.lens_redshift": 0.2, "sigma.sigma_vd": 250.0,
              "einstein_radius.Rein": 1.0, "axis_ratio.q": 0.7, "shear.gamma": 0.03,
              "system.num_images": num_images, "system.macro_magnifications": np.array([2.0, 0.5, 0.0, 0.0, 0.0]) * (num_images > 0),
              "system.time_delays": np.array(delays), "system.area": area, "system.failed": failed,
              "sky.ra": 150.0, "sky.dec": 20.0, "mw_ebv.ebv": 0.02, "explosion.t0": 60300.0,
              "stretch.x1": 0.1, "colour.c": 0.0}
    nights = np.arange(60250.0, 60450.0)
    shape = np.clip(1.0 - np.abs(nights - 60300.0) / 30.0, 0.0, None) * peak_flux
    mjd = np.concatenate([nights + 0.30, nights + 0.32, nights + 0.34])
    return params, mjd, np.repeat(["g", "r", "i"], len(nights)), np.tile(shape, 3)


def test_a_failed_system_keeps_a_row_but_no_weight_or_flux():
    row = rd.reduce_row(*_system(failed=True, area=np.nan, num_images=0, delays=[np.nan] * 5, peak_flux=0.0), SETTINGS)
    assert row["failed"] and not row["kept"] and row["weight"] == 0.0 and np.isfinite(row["weight_sis"])
    assert row["mu_total"] == 0.0 and row["max_delay"] == 0.0 and len(row["flux_g"]) == 0
    assert np.isnan(row["t_peak"]) and not row["window_truncated"]


def test_a_late_image_marks_the_window_as_truncated():
    late = rd.reduce_row(*_system(failed=False, area=1.0, num_images=2, delays=[0.0, 400.0, np.nan, np.nan, np.nan],
                                  peak_flux=1e6), SETTINGS)
    near = rd.reduce_row(*_system(failed=False, area=1.0, num_images=2, delays=[0.0, 20.0, np.nan, np.nan, np.nan],
                                  peak_flux=1e6), SETTINGS)
    assert late["window_truncated"] and not near["window_truncated"]
    assert late["kept"] and late["weight"] > 0.0 and late["mu_total"] == 2.5 and late["max_delay"] == 400.0
    assert late["night0"] == 60250 and len(late["flux_r"]) == 200
    assert late["t_peak"] == pytest.approx(60300.3, abs=0.05)
    assert late["template_index"] == -1 and late["x1"] == 0.1 and np.isnan(late["host_av"])
```

- [ ] **Step 2: Run them to see them fail**

Run: `$PY -m pytest tests/test_reduce.py -q`
Expected: FAIL with `ImportError` on `reduce`

- [ ] **Step 3: Implement `reduce.py`.** `reduce_run` reads every `{sn_class}_seed{seed}*.parquet` in `run_dir` that is not the reduced file, in part order, with `nested_pandas.read_parquet`, and reads the settings from the metadata file. Write the output with pyarrow.

- [ ] **Step 4: Run the tests**

Run: `$PY -m pytest tests/test_reduce.py -q`
Expected: 6 passed

- [ ] **Step 5: Commit**

```bash
git add src/ztf_iv_forecasts/reduce.py tests/test_reduce.py
git commit -m "Add the reduction of simulation output"
```

---

### Task 13: The pilot run and its report

**Files:**
- Create: `src/ztf_iv_forecasts/pilot_report.py`, `scripts/run_pilot.sh`
- Create: `docs/pilot/pilot-summary.md` (written by the script, then committed)
- Test: `tests/test_pilot_report.py`

**Interfaces:**
- Consumes: `load_reduced` (Task 12), `SR_PER_1000_DEG2` (Task 9).
- Produces:
  - `effective_sample_size(x) -> float`: `x.sum()**2 / (x**2).sum()`, 0 for all zeros
  - `summarise(df) -> dict` for one class's reduced rows, with keys `n`, `n_failed`, `failed_share` (`weight_sis` of failed rows over the total `weight_sis`), `kept_fraction`, `ess_all` (of `weight`), `ess_kept` (of `weight` where kept), `lensed_rate_per_1000deg2` (`SR_PER_1000_DEG2 * weight.mean()`) and its standard error `lensed_rate_se`, `kept_rate_per_1000deg2`, `z_source_q95_kept` (the weighted 95th percentile of `z_source` over kept rows, NaN if none), `n_truncated`
  - `write_summary(reduced_paths, out_path, *, plain_paths=None) -> None`: a Markdown table with one row per class, then the tilted-versus-plain comparison when `plain_paths` is given, then a line `Failure gate: PASS` if every class has `failed_share < 0.01`, else `Failure gate: FAIL`
  - `main(argv=None)` with `--run-dir`, `--out`

`scripts/run_pilot.sh` takes the number of systems per class (default 2000) and the number of jobs (default 16). It sets `PYTHONPATH=src`, `CASKADE_BACKEND=torch` and `OMP_NUM_THREADS=MKL_NUM_THREADS=OPENBLAS_NUM_THREADS=1`. For each of the seven classes it runs the simulation with seed 1 into `runs/pilot`, timing it, and reduces it. It then runs `Ia` once more with `--no-tilt` and seed 2 into `runs/pilot_plain`, and writes `docs/pilot/pilot-summary.md` with the timings appended.

- [ ] **Step 1: Write the failing test**

```python
import numpy as np
import pandas as pd
import pytest

from ztf_iv_forecasts.pilot_report import effective_sample_size, summarise, write_summary


def _frame():
    return pd.DataFrame({
        "sn_class": "Ia", "weight": [4.0, 0.0, 2.0, 2.0], "weight_sis": [3.0, 1.0, 2.0, 2.0],
        "failed": [False, True, False, False], "kept": [True, False, True, False],
        "z_source": [0.3, 0.9, 0.5, 1.5], "window_truncated": [False, False, True, False]})


def test_effective_sample_size():
    assert effective_sample_size(np.array([1.0, 1.0, 1.0, 1.0])) == pytest.approx(4.0)
    assert effective_sample_size(np.array([4.0, 0.0, 2.0, 2.0])) == pytest.approx(64.0 / 24.0)
    assert effective_sample_size(np.zeros(3)) == 0.0


def test_summary_of_one_class():
    s = summarise(_frame())
    assert (s["n"], s["n_failed"], s["n_truncated"]) == (4, 1, 1)
    assert s["failed_share"] == pytest.approx(1.0 / 8.0) and s["kept_fraction"] == pytest.approx(0.5)
    assert s["ess_all"] == pytest.approx(64.0 / 24.0) and s["ess_kept"] == pytest.approx(36.0 / 20.0)
    assert s["lensed_rate_per_1000deg2"] == pytest.approx(0.30462 * 2.0, rel=1e-4)
    assert s["kept_rate_per_1000deg2"] == pytest.approx(0.30462 * 1.5, rel=1e-4)
    assert 0.3 <= s["z_source_q95_kept"] <= 0.5


def test_the_written_summary_reports_the_failure_gate(tmp_path):
    path = tmp_path / "Ia_seed1_reduced.parquet"
    _frame().to_parquet(path)
    out = tmp_path / "summary.md"
    write_summary([path], out)
    text = out.read_text()
    assert "| Ia |" in text and "Failure gate: FAIL" in text      # 12.5% of the proxy rate failed
```

- [ ] **Step 2: Run it to see it fail**

Run: `$PY -m pytest tests/test_pilot_report.py -q`
Expected: FAIL with `ImportError` on `pilot_report`

- [ ] **Step 3: Implement `pilot_report.py` and `scripts/run_pilot.sh`.**

- [ ] **Step 4: Run the tests**

Run: `$PY -m pytest tests/test_pilot_report.py -q`
Expected: 3 passed

- [ ] **Step 5: Run the whole test suite**

Run: `$PY -m pytest -q`
Expected: all pass. Then `$PY -m pytest -m "not slow" -q` finishes in under a minute.

- [ ] **Step 6: Run the pilot**

Run: `bash scripts/run_pilot.sh 2000 16` (about 30 minutes)
Expected: `runs/pilot/<class>_seed1_reduced.parquet` for all seven classes, and `docs/pilot/pilot-summary.md`.

- [ ] **Step 7: Check the pilot against the spec's gates**

Read `docs/pilot/pilot-summary.md` and confirm:
- `Failure gate: PASS`. If it fails, do not adjust anything silently: report the failing class, its failure count and the solver's messages.
- The tilted and plain SN Ia `lensed_rate_per_1000deg2` agree within three combined standard errors.
- `n_truncated` is a small fraction of `n` in every class.

Add a short "Reading" section to the summary stating these three outcomes, the per-system time and disk size, and for each class the `ess_kept` reached, so the production sample size can be chosen.

- [ ] **Step 8: Commit**

```bash
git add src/ztf_iv_forecasts/pilot_report.py scripts/run_pilot.sh tests/test_pilot_report.py docs/pilot/pilot-summary.md
git commit -m "Add the pilot run and its summary"
```

---

### Task 14: Job scripts and runbook for Sunrise

**Files:**
- Create: `scripts/sunrise_simulate.sbatch`, `scripts/sunrise_reduce.sbatch`, `docs/runbook.md`

**Interfaces:**
- Consumes: the commands from Tasks 11 and 12.

`scripts/sunrise_simulate.sbatch` is a SLURM job array for the `cops` partition: one node per task, `--ntasks=1`, `--cpus-per-task=64`, `--exclusive`, a 48-hour limit. The seed is `$SLURM_ARRAY_TASK_ID`. It takes `SN_CLASS`, `NUM_SAMPLES`, `OUT_DIR`, `REPO_DIR` and `ENV_NAME` from the environment (via `sbatch --export`), and fails at the start with a clear message if any is unset. It sets:

```bash
export PYTHONPATH="$REPO_DIR/src"
export CASKADE_BACKEND=torch
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1
```

and runs `python -u -m ztf_iv_forecasts.simulate --sn-class "$SN_CLASS" --num-samples "$NUM_SAMPLES" --seed "$SLURM_ARRAY_TASK_ID" --out "$OUT_DIR" --num-jobs "$SLURM_CPUS_PER_TASK"`, then the reduction for the same class and seed with `--delete-parts`. Threads are pinned to 1 because the workers must be single-threaded; this differs from the earlier project's script, which gave every library all the cores.

`scripts/sunrise_reduce.sbatch` reruns only the reduction for a class and a range of seeds, for a job that died after simulating.

`docs/runbook.md` covers, in order:
1. Setting up the environment on Sunrise: lightcurvelynx at the commit the pilot used, caustics at `feat/adaptive_refactor`, and the packages this repository imports. It names the two commits, read from the pilot's metadata file.
2. Data to stage before submitting, because compute nodes may have no network: the sncosmo sources (`salt3` and every `v19-*-corr` template), the ZTF passbands, and the SFD maps, with `ZTF_IV_DUSTMAPS_DIR` pointing at them.
3. A two-system test on a login or interactive node.
4. Choosing `NUM_SAMPLES` and the array size from the pilot summary's time per system and `ess_kept`.
5. Submitting one array per class, checking progress, and resubmitting failed tasks (a rerun needs `--overwrite`).
6. Where the reduced files land and how to bring them back for post-processing.

- [ ] **Step 1: Write the two job scripts and the runbook.**

- [ ] **Step 2: Check the scripts parse and guard their inputs**

Run: `bash -n scripts/sunrise_simulate.sbatch && bash -n scripts/sunrise_reduce.sbatch && bash -n scripts/run_pilot.sh`
Expected: no output, exit status 0.

Run: `env -u SN_CLASS bash scripts/sunrise_simulate.sbatch; echo "exit=$?"`
Expected: a message naming `SN_CLASS` as unset, and a non-zero exit status.

- [ ] **Step 3: Commit**

```bash
git add scripts/sunrise_simulate.sbatch scripts/sunrise_reduce.sbatch docs/runbook.md
git commit -m "Add the Sunrise job scripts and runbook"
```
