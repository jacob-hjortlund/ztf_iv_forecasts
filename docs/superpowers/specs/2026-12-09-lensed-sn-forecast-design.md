# ZTF IV forecasts: strongly lensed supernovae under different survey strategies

Design, 2026-12-09. Status: awaiting approval. Reviewed by a Claude reviewer and
gemini-4-neon (dual review); their questions are resolved below.

Each decision below is marked **(decided)** when it was made in the design conversation,
and **(proposed)** when it is a call made while writing this up that has not been confirmed.

## 1. Intent

Forecast how well different ZTF survey strategies find strongly lensed supernovae, and how
early they find them. The survey gets 60% of the telescope time. The questions are:

- How does cadence (the time before the survey returns to the same field in the same
  filter) change the number of lensed SNe found and how long before peak they are found?
- How much does each filter (g, r, i) matter?
- Given a fixed time budget, which mix of cadence, sky area and depth finds the most lensed
  SNe, and the most before peak?

The result is a forward simulation of lensed SNe Ia and core-collapse SNe, and an analysis
of its output per strategy.

## 2. Goals, non-goals, anti-goals

**Goals**

- Simulate unresolved, strongly lensed SNe Ia and core-collapse SNe with lightcurvelynx's
  `simulate_lightcurves`, once, at nightly cadence in g, r and i.
- Define every strategy in post-processing, from that one simulation.
- For each strategy report, per SN class and summed:
  - the rate of identified lensed SNe per year per 1000 deg², with and without the
    spectroscopic selection;
  - the sky area the strategy can afford and the resulting yield per year;
  - the distribution of Δt_disc, and the yield of lensed SNe identified before peak.

**Where the build ends (decided)**

- A tested pipeline: simulation, reduction, post-processing.
- A pilot run on the local machine.
- The post-processing and figure scripts, written and run on the pilot output.
- Job scripts and a short runbook for the production run.

The production run itself is done by the author on the Sunrise HPC and is not part of the
build. The final numbers come from rerunning the same post-processing and figure scripts
on the production output.

**Non-goals**

- Resolved images. Every system is treated as one unresolved source.
- Microlensing, lens-galaxy light, lens-galaxy dust.
- Weather, seasonal gaps, moonlight. Conditions are fixed at typical values.
- Contaminants and purity (unlensed transients that pass the magnitude cut).
- Lens-redshift errors, K-corrections in the magnitude cut.
- Superluminous SNe and SNe Ibn (no templates in the chosen set).
- Changing lightcurvelynx or caustics **(proposed)**.

**Anti-goals** (these would make it a failure even if it runs)

- Comparing strategies at unequal cost. Every reported strategy uses the time budget.
- Rates that depend on silently dropped systems. A lens system the solver cannot handle is
  counted and reported.
- Reproducing the structure of the earlier pipeline in
  `glslsn_rates/Code/paper_code`. It is inspiration only.
- Results that cannot be regenerated from recorded seeds and settings.

## 3. Constraints

- **Location.** All code lives in `/home/jacob/PhD/Projects/JOLTEON/ztf_iv_forecasts`.
- **Libraries.** lightcurvelynx (`main`, installed editable from
  `JOLTEON/lightcurvelynx`) and caustics (`feat/adaptive_refactor`, installed from
  `JOLTEON/caustics`), in the micromamba environment `JOLTEON/.mamba/envs/JOLTEON`.
  `LIGHTCURVELYNX_GUIDE.md` in the lightcurvelynx checkout describes its conventions.
- **Current lensing API.** On `main`, lightcurvelynx has `CausticsStrongLensSystem`
  (`models/caustics_lens_system.py`) and `ResolvedStrongLensModel`
  (`models/strong_lens_model.py`). There is no unresolved model.
  `lightcurvelynx/resolved_example.py` and `unresolved_example.py` use an older API
  (`caustics_models`, `CausticsLensSpec`) that no longer exists; they define the
  population to follow, not the calls to make.
- **Where it runs.** The production simulation runs on the Sunrise HPC, on the `cops`
  partition with 64-core nodes, with `simulate_lightcurves` parallelised through an
  executor **(decided)**. The local machine (16 cores, no GPU) is for tests and the
  pilot.
- **Executor rules.** `CausticsStrongLensSystem` needs single-threaded worker processes
  that are not forked (a spawn context), and `cloudpickle` on every worker. It is not
  thread-safe.
- **Cost.** One lens system takes about 1.2 s on one core (measured on the example's
  population, singular isothermal ellipsoid without shear, `init_res=32`,
  `fov = 5 × Rein`, `min_img_sep = 0.01 × Rein`; 20 of 20 systems solved).

## 4. Approaches considered

**How systems are drawn**

- *A. Single pass, as in the example* **(chosen)**. One lightcurvelynx graph goes from
  source redshift to lens to `CausticsStrongLensSystem` to SN to light curve. Every sample
  is a fresh lens and one SN, and weights carry the physics. It is the simplest and the
  closest to the example. Every SN pays the lens solve and each SN class needs its own
  run, which is acceptable because the run is on an HPC.
- *B. Lens catalogue first, then supernovae.* Draw lenses once, save them, and attach many
  SNe per lens through a weighted table sampler. Cheaper, and every class would see the
  same lenses, but it needs two stages and SNe sharing a lens are correlated. Not chosen.
- *Dropped:* evaluating light curves in a custom loop instead of `simulate_lightcurves`.
  Faster, but the analysis is meant to work from `simulate_lightcurves` output.

**How the unresolved light curve is made**

- *i. A small unresolved model in this project* **(chosen)**. It wraps the SN model and
  returns the sum over images, so `simulate_lightcurves` gives one row per system.
- *ii. `ResolvedStrongLensModel` as it is,* summing its per-image rows afterwards. No new
  model code, but 2 to 4 times the rows and a regrouping step. Not chosen.
- *Dropped:* adding the unresolved model to lightcurvelynx now, which would tie the
  forecast to a library review cycle. The model should be written so it can be offered
  upstream later.

## 5. The simulation

### 5.1 Overview

For each SN class, one lightcurvelynx graph samples a source redshift, a lens, a source
position inside the lens's multiply-imaged region, an SN, its dust and its sky position.
The unresolved model turns these into one light curve, evaluated by `simulate_lightcurves`
on a nightly g, r, i observation table. The simulation stores the **noise-free** fluxes.
Noise, strategies, cuts, weights and the time budget are applied afterwards (section 6).

### 5.2 Cosmology

Flat ΛCDM from astropy's default cosmology, the same parameters for the population and
for caustics, as in the example **(decided: follow the example)**.

Lens number density and SN volumetric rates are quoted in the literature for H0 = 70 and
are scaled by (h/0.7)³ to this cosmology, as the example's `sigma_pdf` does. Absolute
magnitudes are used as quoted, without rescaling **(proposed)**; the effect is below
0.1 mag.

### 5.3 Lens population

Follows `resolved_example.py` **(decided)**, with three changes agreed in the conversation:
the velocity-dispersion function, the ellipticity sign and the external shear.

- **Lens redshift:** uniform in comoving volume between 0 and the source redshift
  (constant comoving density).
- **Velocity dispersion:** Bernardi et al. 2010, "all galaxies" fit, on 50 to 400 km/s
  **(decided)**:

  ```
  dn/dσ = φ* (σ/σ*)^α exp[−(σ/σ*)^β] · β / Γ(α/β) · (1/σ)
  φ* = 2.099e-2 Mpc⁻³ (h = 0.7),  σ* = 113.78 km/s,  α = 0.94,  β = 1.85
  ```

  The `1/σ` matters. The example multiplies by σ and the earlier pipeline has no σ factor;
  both are wrong for a density per unit σ. Check: this form gives a mean σ of 63.5 km/s
  over all σ (Bernardi tabulates 63.70), a density of 0.0108 Mpc⁻³ between 50 and
  400 km/s, and a singular-isothermal-sphere optical depth of 2.2e-4 at z = 1.
- **Ellipticity:** Rayleigh with scale `0.378 − 5.72e-4 σ` (σ in km/s), truncated at 0.8;
  axis ratio `q = 1 − e`, so q is at least 0.2. Position angle uniform. The minus sign
  and the constants are LensPop's, the code behind Collett 2015 **(decided)**. The example
  and the earlier pipeline have a plus sign, which makes massive lenses flatter instead of
  rounder.
- **Einstein radius:** `4π (σ/c)² D_ls / D_s`.
- **Mass model:** singular isothermal ellipsoid plus external shear **(decided)**.
- **Shear:** strength from a Rayleigh distribution with scale 0.05, angle uniform
  **(decided)**.
- **Source position:** uniform inside the caustics and pseudo-caustics, which is
  `CausticsStrongLensSystem`'s default mode. Its `area` output (arcsec²) is the
  cross-section used in the weights.
- **Images:** up to 5; per-image magnifications and time delays from the node.

### 5.4 Sources: SNe Ia

- **Model:** SALT3 through `SncosmoWrapperModel` **(decided: SALT3)**.
- **Rate (decided: the LENSIT form):** per Gpc³ per year at H0 = 70,

  ```
  R(z) = 2.35e4 (1+z)^1.5                       for z < 1
  R(z) = 2.35e4 · 2^1.5 · ((1+z)/2)^(−0.5)      for z ≥ 1
  ```

- **Stretch (proposed):** Nicolas et al. 2021, fiducial fit. With
  `δ(z) = [(1+z)^(−2.8) / 0.87 + 1]^(−1)`:

  ```
  p(x1 | z) = δ N(0.37, 0.61²) + (1 − δ) [0.51 N(0.37, 0.61²) + 0.49 N(−1.22, 0.56²)]
  ```

- **Colour (proposed):** Ginolin et al. 2025 (ZTF DR2 colour paper, accepted version):
  a Gaussian N(−0.085, 0.030²) convolved with an exponential of scale 0.155 on c > 0.
- **Standardisation (proposed):** `M_B = −19.3 − α x1 + β c` with α = 0.161, β = 3.05,
  plus 0.10 mag Gaussian scatter. M_B and the scatter are the example's values.
- **Host dust (proposed):** none added. The exponential tail of the colour distribution is
  the host dust. Adding a dust effect on top would count it twice.
- **Caveat:** both population fits used SALT2 at low redshift (colour z < 0.06, stretch
  mostly z < 0.6). Using them with SALT3 out to z ≈ 1 and beyond is an extrapolation.

### 5.5 Sources: core-collapse SNe

Full mix of subtypes **(decided)**, each simulated as its own class.

- **Templates (proposed):** the host-dust-corrected Vincenzi et al. 2019 set in sncosmo
  (`v19-<name>-corr`), grouped as II, IIb, IIn, Ib, Ic, Ic-BL. Within a class every
  template is equally likely. Two sncosmo labels are corrected against the paper's
  Table 2: SN1999dn is a Ib (sncosmo says IIb) and SN1987A is left out.
- **Subtype fractions (decided: Shivvers et al. 2017, volumetric).** As tabulated in
  Vincenzi et al. 2019, Table 1, in per cent, renormalised to sum to one:

  | II | IIb | IIn | Ib | Ic | Ic-BL |
  |---|---|---|---|---|---|
  | 64.9 | 10.9 | 4.7 | 10.8 | 7.5 | 1.1 |

  Perley et al. 2020 gives only magnitude-limited counts by subtype, which is why its
  fractions are not used.
- **Total rate (decided: Perley et al. 2020):** 1.01e5 per Gpc³ per year at z = 0 and
  H0 = 70.
- **Redshift evolution (proposed):** the Madau & Dickinson 2014 star-formation history,
  `ψ(z) = 0.015 (1+z)^2.7 / {1 + [(1+z)/2.9]^5.6}`, so `R(z) = 1.01e5 · ψ(z)/ψ(0)`. The
  subtype fractions do not evolve.
- **Host dust (proposed).** Core-collapse SNe get their own dust distribution, different
  from SNe Ia **(decided: the two differ)**. A_V follows the Rodney et al. 2014 baseline
  as used by Vincenzi et al. 2021:

  ```
  p(A_V) ∝ exp(−A_V / 1.7) + 4 exp(−A_V² / (2 · 0.6²)),   0 ≤ A_V ≤ 3
  ```

  applied in the rest frame with a Cardelli et al. 1989 law and R_V = 3.1.
- **Brightness (proposed):** the Vincenzi et al. 2021 recipe. Each class gets one
  magnitude offset and one Gaussian scatter, applied to all its templates, chosen so that
  the class's peak R-band absolute magnitudes **after host dust** have the mean and r.m.s.
  below (revised Li et al. 2011, Bessell R, not host-corrected). Templates keep their
  relative brightness within a class.

  | Class | Mean | r.m.s. |
  |---|---|---|
  | II | −15.97 | 1.31 |
  | IIn | −17.90 | 0.95 |
  | IIb | −16.69 | 1.38 |
  | Ib | −16.07 | 1.34 |
  | Ic | −16.75 | 0.97 |
  | Ic-BL | −16.79 | 0.95 |

  The Ic-BL row is the paper's combined "Ic / Ic-pec / Ic-BL" function.

  These are **Vega** magnitudes. Vincenzi et al. 2019 describe the Li et al. 2011
  functions as calibrated to the Landolt system, which is Vega-based. Bessell R is
  0.193 mag fainter in AB than in Vega, so the system matters.

  Each class offset is a single flux scale. It must stay adjustable after the run, so a
  recalibration does not need new simulations.

### 5.6 Milky Way dust and sky position

- **Dust:** SFD map through `DustmapWrapper`, applied with `ExtinctionEffect` in the
  **observer** frame (the example's `frame="rest"` is wrong for Milky Way dust), R_V = 3.1
  **(decided)**.
- **Position:** uniform over the sky outside the Galactic plane, |b| > 7°, with the limit
  a parameter **(decided)**. Declination above −31°, the southern limit of the fields in
  the ZTF log **(proposed)**.
- Position and E(B−V) are kept in the output so the footprint can be tightened later.

### 5.7 The unresolved model

A model class in this project that wraps one source model and takes the fixed-width
per-image arrays that `CausticsStrongLensSystem` produces (`macro_magnifications`,
`time_delays`, `num_images`). Its flux is

```
F(t, λ) = Σ_i μ_i · F_source(t − Δt_i, λ)      over the active images
```

with delays measured from the first image, so the source's `t0` is the arrival of the
first image. The source applies its own redshift and effects once per image evaluation.
The result is one row per system in `simulate_lightcurves`. It should follow the
conventions of `ResolvedStrongLensModel` where they apply, so it can be offered to
lightcurvelynx later.

### 5.8 The observation table

- One epoch per night in each of g, r and i, with ZTF passbands
  (`PassbandGroup.from_preset("ZTF")`), over a span long enough that every light curve is
  covered from before first light of the first image to the fading of the last.
- No positions: the same nightly sequence applies everywhere (lightcurvelynx's
  `LocationFreeObsTable` does this).
- Explosion times are uniform in time, so the phase of the nightly grid is random.
- The simulation is run without a noise model, or its noisy columns are ignored. The
  noise-free flux (`flux_perfect`) is what is kept.

### 5.9 Weights

The rate of lensed SNe of class k per unit solid angle and observer-frame time is

```
dN/(dΩ dt) = ∫ dz_s  R_k(z_s)/(1+z_s) · dV_c/(dz_s dΩ)
             ∫ dz_l  dV_c/(dz_l dΩ)
             ∫ dθ    n(θ) · A(z_l, z_s, θ) · P(counted | everything)
```

where θ are the lens parameters, `n(θ) = dn/dσ · p(e|σ) · p(γ) · p(angles)` is the comoving
lens density per unit parameter, and A is the multiply-imaged source-plane area in
steradians (the node's `area`). Each sample carries the weight

```
w = [R_k(z_s)/(1+z_s) · dV_c/(dz_s dΩ)] · [dV_c/(dz_l dΩ) · n(θ)] · A / q(z_s, z_l, θ)
```

with q the density the sample was actually drawn from. Variables drawn from their physical
distribution cancel. With the example's draws (z_s uniform on [z_min, z_max], z_l uniform
in volume below z_s, σ from the normalised dn/dσ) this reduces to

```
w = (z_max − z_min) · R_k(z_s)/(1+z_s) · dV_c/(dz_s dΩ) · V_c(z_s)/(4π) · n_lens · A
```

with `n_lens = ∫ dn/dσ dσ` over 50 to 400 km/s. The rate under a strategy is the mean over
**all** N samples of `w · I`, where I is 1 for a system the strategy identifies and 0
otherwise (times ε_spec for the spectroscopic version). It is reported per 1000 deg².

- **Source redshift range:** up to z = 2 for SNe Ia, as in the example. A class may use a
  lower maximum when the pilot shows that nothing beyond it is ever detected.
- **Tilted draws (proposed).** Cross-sections span four orders of magnitude and most
  systems are far too faint for ZTF, so plain draws waste most samples. Any variable may
  be drawn from a tilted density as long as q in the weight is exact. The recommended
  first tilt is σ drawn from `dn/dσ · σ⁴`. Whether more is needed (source redshift, SN
  brightness) is decided from a pilot run that measures the effective sample size of
  identified systems per class.
- **Statistical error:** every reported rate comes with its Monte Carlo standard error and
  effective sample size.
- **Avoiding solver failures (decided).** The mesh follows the lens. `min_img_sep` scales
  with the Einstein radius and is at most 1e-2 arcsec, and `fov` scales with the Einstein
  radius. Both are set through `FunctionNode`s linked to the Einstein radius. This is
  expected to prevent failures.
- **If a system still fails (proposed).** `CausticsStrongLensSystem` raises for a system
  it cannot solve, and nothing in `compute` or `simulate_lightcurves` catches it, so one
  failure aborts its whole batch. As a safety net, the run must not die on one system:
  - **Where it is caught:** in this project, around the node's per-system solve, without
    changing lightcurvelynx. The node draws every system's seed before its loop, so
    catching one failure leaves the other systems' draws unchanged.
  - **How it is recorded:** the system stays in the output, flagged as failed, with no
    images and no flux. It is never redrawn.
  - **How it counts:** it is one of the N samples with I = 0, so reported rates are lower
    bounds by the failed share.
  - **How it is reported:** the number of failures, and their share of the total lensing
    rate estimated with the analytic singular-isothermal cross-section `π θ_E²` in place
    of the unknown `area`.
  - **Gate:** the pilot reports the failure count, and that share must be below 1%
    before the production run.

### 5.10 Running it

- A command-line entry point takes the SN class, the number of samples, a seed and an
  output location, and runs `simulate_lightcurves` with an executor.
- On Sunrise, independent jobs with different seeds run side by side and their outputs
  are combined afterwards **(proposed)**: a SLURM job array on the `cops` partition with
  one 64-core node per task, as the earlier project used there.
- A reduction step turns the simulation output into compact per-system records: the
  parameters, the weight, and the nightly noise-free fluxes. Systems whose noise-free peak
  is more than a set margin fainter than the deepest epoch any strategy uses keep only
  their parameters and weight, since no strategy can detect them **(proposed)**. The
  margin must be wide enough to also cover a later rescaling of a class's brightness.

## 6. Post-processing

### 6.1 Fixed conditions and noise

Conditions are constant at typical ZTF values **(decided)**. The values come from the ZTF
observing log on disk,
`glslsn_rates/Data/ztfsniadr2_lite/tables/observing_logs.parquet` (June 2018 to February
2021, 526,574 exposures) **(proposed)**:

| Filter | Median 5σ depth, one exposure | Median zero point |
|---|---|---|
| g | 20.88 | 26.20 |
| r | 20.65 | 26.17 |
| i | 20.52 | 25.70 |

The logged depth equals `zp − 2.5 log10(5 × skynoise)`. The gain is 6.2 e⁻/ADU.

- **Noise per epoch:** sky noise from the depth, plus source shot noise from the zero
  point and gain. With n exposures per visit the noise falls by √n, so the depth gains
  `1.25 log10(n)` mag.
- **Noise is drawn in post-processing,** from the noise-free fluxes, at each strategy's
  depth **(decided)**.
- **Open point:** the i-band depth is about 0.6 mag deeper than the commonly quoted 30 s
  value, and the log has no exposure-time column to explain it. Depths are parameters;
  these are the defaults.

### 6.2 Strategies

A strategy is **(decided)**:

- for each of g, r and i, a cadence `c_f` in nights and a whole number of exposures per
  visit `n_f`;
- whether the filters share nights or are staggered. Staggered means g, r and i start on
  consecutive nights.

All three filters are always present; no strategy drops a filter **(decided)**.

**Grid (decided):** cadences of 1, 2, 3, 4, 5 or 7 nights and 1 to 4 exposures per
filter, in both variants. That is about 14,000 combinations per variant before the budget
filter. Results show chosen slices of it (section 6.5).

**Exposure factor (decided).** Outside the grid, the common-cadence slice uses an exposure
factor that need not be a whole number. It stands for a longer exposure instead of a
repeated one: the noise falls by the square root of the factor, and the cost of a visit
rises in proportion to it, exactly as for whole exposures.

A strategy is applied as a mask on the nightly simulation plus a noise level per filter.
The mask's starting night relative to each SN is random.

### 6.3 The time budget

The survey has 60% of the telescope time **(decided)**. From the same log **(proposed
numbers, approved as the basis of the strategy space)**:

- 534 exposures per calendar night, averaged over 986 nights including nights lost;
- 46.9 deg² per field (the whole sky divided by the 879 primary-grid fields);
- so 60% is about 320 exposures, or 15,000 deg² in one filter, per night.

```
monitored area = 15,000 deg² / Σ_f (n_f / c_f)
```

- **Area** means the sky monitored at the strategy's cadence at any one time. It is not
  the sky imaged on one night, and not the sky touched over a year.
- **Cap:** 17,400 deg², the median extragalactic sky (|b| > 7°, primary-grid fields) that
  ZTF covered within a 7-night window in the log. It ranges from about 15,700 deg² in
  summer to 21,000 deg² in winter.
- **Only strategies that use the budget are kept (decided).** A strategy whose area would
  exceed the cap leaves telescope time unused. It is kept if it still uses at least 95%
  of the budget at the cap, and dropped otherwise.
- **Yield per year** = rate per 1000 deg² × monitored area / 1000.
- **Simplifications:** cost is proportional to the number of exposures (readout overhead
  ignored), and SNe near the start or end of a field's season are counted as fully
  observed, which makes yields slightly optimistic.

### 6.4 Detection and identification

All of this was decided in the conversation.

- **Detection:** an epoch with SNR > 5, from the noisy flux and its error.
- **Light-curve cuts,** on the detections so far:
  - at least 5 detections;
  - in at least 2 filters;
  - spanning at least 5 days in the observer frame.
- **Magnitude cut:** at least one detection so far with
  `m − μ(z_lens) < M_cut`, M_cut = −20.5. Any filter, the same cut in all three, no
  K-correction, lens redshift known exactly. μ is the distance modulus. m is the observed
  magnitude. It includes Milky Way extinction, because the simulation applies it, and the
  cut does not correct for it.
- **t_identify:** the time of the epoch at which all of the above first hold.
- **t_peak:** the time at which the noise-free summed light curve is brightest in any of
  g, r, i. It does not depend on the strategy.
- **Δt_disc = t_peak − t_identify,** positive when identified before peak. A system that
  is never identified lowers the rate and is absent from the Δt_disc distribution.
- **Spectroscopic selection:**
  `ε_spec = 1 / (1 + exp(s (m_peak,obs − m_0)))` with s = 4.5 and m_0 = 19.5, where
  m_peak,obs is the brightest detection in any filter under that strategy. It multiplies
  the system's weight. Rates are reported with and without it.

M_cut, s, m_0 and the cut thresholds are parameters.

### 6.5 What is reported

**The table (proposed).** One row per reported strategy and SN class, and one for the
classes summed: rate per 1000 deg² per year (with and without ε_spec), monitored area,
fraction of the budget used, yield per year, yield identified before peak, and quantiles
of Δt_disc, each with its statistical error.

**The slices.** The grid is too large to plot, so the default report evaluates the four
families below. The full grid can be evaluated on request.

**1. Cadence alone (decided).** All three filters at one cadence, with one exposure, for
every cadence in the grid and both variants. Only the cadence differs between these, so
the rate per 1000 deg² shows the pure effect of cadence. At 4, 5 and 7 nights a single
exposure does not use the budget. Those points are a per-area diagnostic only: they are
reported without a yield and are not strategies in the sense of section 6.3.

**2. Common cadence at fixed budget (decided).** All three filters at one cadence c and
one exposure factor n, the same in all filters, in both variants. n is the smallest
factor of at least 1 that uses the whole budget:

```
n = max(1, c · 15,000 / (3 · 17,400))
```

| Cadence, all filters | Exposure factor | Depth gain | Area |
|---|---|---|---|
| every night | 1 | none | 5,000 deg² |
| every 2 nights | 1 | none | 10,000 deg² |
| every 3 nights | 1 | none | 15,000 deg² |
| every 4 nights | 1.15 | 0.08 mag | 17,400 deg² |
| every 5 nights | 1.44 | 0.20 mag | 17,400 deg² |
| every 7 nights | 2.01 | 0.38 mag | 17,400 deg² |

At a fixed budget the cadence cannot change alone: slowing it frees imaging time, which
goes into area up to the cap and into depth beyond it. This slice shows what the survey
gets when the freed time is spent that way. It is read next to slice 1, which shows the
cadence effect without the budget.

**3. One filter varied (proposed).** From a baseline of one exposure in each filter every
3 nights (15,000 deg²), one filter at a time takes every cadence and every whole number
of exposures in the grid that still uses the budget, with the other two filters unchanged.
Shared nights only.

**4. Area against depth (proposed).** All filters at a cadence of 2 nights, and of 3
nights, with 1 to 4 exposures per visit in all filters. Shared nights only.

**The figures (proposed).**

- Common cadence: the rate per 1000 deg² from slice 1, and the yield per year and Δt_disc
  from slice 2, against cadence.
- Filter importance: slice 3, one panel per filter.
- Area against depth: slice 4.

The table and figure scripts are written and run on the pilot output. Rerun on the
production output, they give the final results.

## 7. Checks the build must pass

**(proposed)**

- **Unresolved model:** for known magnifications and delays, its flux equals the sum of
  the shifted, scaled source fluxes; with one image of magnification 1 it equals the
  source.
- **Lens population:** the sampled σ distribution has the tabulated mean; the axis ratio
  at fixed σ has the mean the ellipticity relation implies, rounder at higher σ; and the
  summed weights reproduce the analytic singular-isothermal-sphere optical depth when
  shear and ellipticity are switched off.
- **Sources:** the unlensed populations reproduce the input rates, the SN Ia colour and
  stretch distributions, and the core-collapse luminosity functions after dust.
- **Weights:** a run with tilted draws agrees with a plain run within errors.
- **Post-processing:** cuts, t_identify, masks and the budget arithmetic on hand-built
  light curves with known answers, including the worked examples in this document
  (g, r, i once every 3 nights gives 15,000 deg²; once every 4 nights uses 87% and is
  dropped).
- **Sanity against the literature:** the yield for a ZTF-like strategy is compared with
  Goldstein et al. 2019 and Sagues Carracedo et al. 2024, expecting agreement in order of
  magnitude given the different assumptions.

## 8. Left to the builder

- Package layout, file formats, and how the reduction step stores light curves.
- The sky-position sampler for the |b| and declination limits.
- The factors that tie `fov` and `min_img_sep` to the Einstein radius, and `init_res`,
  checked on the pilot with shear included.
- The numerical calibration of the core-collapse offsets and scatters. If a class's
  template spread plus dust already exceeds the target r.m.s., use no added scatter and
  report the mismatch.
- The form of any tilt beyond σ, and the number of samples per class, both set from the
  pilot.
- How many noise and phase realisations to draw per system in post-processing.
- The time window per SN class and the resolution used to locate t_peak.
- Executor wiring, and the SLURM job scripts and runbook for the `cops` partition.
- Figure styling.

## 9. Sources

Read in full for this design unless noted.

- Bernardi et al. 2010 (arXiv:0910.1093): velocity-dispersion function. The fit table was
  read through a summary; the functional form was confirmed by reproducing its tabulated
  mean dispersions.
- Perley et al. 2020 (arXiv:2009.01242): SN Ia and core-collapse volumetric rates.
- Vincenzi et al. 2019 (arXiv:1908.05228) and 2021 (arXiv:2012.07180): templates,
  luminosity functions, brightness recipe, subtype fractions.
- Shivvers et al. 2017: subtype fractions, as relayed by Vincenzi et al. 2019. Not read
  directly.
- Rodney et al. 2014 (arXiv:1401.7978): core-collapse host dust.
- Madau & Dickinson 2014: star-formation history, as quoted by Wojtak et al. 2019.
- Nicolas et al. 2021 (arXiv:2005.09441): SN Ia stretch.
- Ginolin et al. 2025 (arXiv:2406.02072): SN Ia colour.
- Goldstein et al. 2019 (arXiv:1809.10147), Wojtak et al. 2019 (arXiv:1903.07687),
  Sagues Carracedo et al. 2024 (arXiv:2406.00052): earlier forecasts, for comparison.
- Local code: `lightcurvelynx/resolved_example.py` (population),
  `glslsn_rates/Code/code/LENSIT` (SN Ia rate form),
  `glslsn_rates/Code/paper_code` (inspiration).
