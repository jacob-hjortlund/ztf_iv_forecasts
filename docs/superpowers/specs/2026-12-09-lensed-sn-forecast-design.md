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

## Amendments of 2026-12-10

Five changes, A to E, asked for by the author on 10 December 2026, after the overnight pilot; D and E
were asked for the same day, after the review of A to C. They are additions: the sections above are
left as they were, and where an amendment supersedes one of them it says so. Each decision is marked
**(author)** when the author made it and **(implementation)** when it was made in building the change
(by the controller who wrote the brief, or by the builder). With the `vincenzi21` luminosity functions,
the caustic sampling and every other option at its default, the simulation draws exactly what it drew
before (the same node labels and order of random draws), apart from the recalibrated reddening of A; a
test pins this against draws recorded at commit 5359725 (exactly, except the floating-point outputs of
the lens solve, which it compares to a relative 1e-6 since they can differ in their last bits between
machines).

### A. The Milky Way reddening, recalibrated

Schlafly & Finkbeiner (2011) found that the SFD map overestimates reddening by 14%: with the
Fitzpatrick (1999) law at R_V = 3.1, which section 5.6 already applies, E(B-V) = 0.86 x E(B-V)_SFD.

- The Milky Way E(B-V) node returns the map value times `SFD_RECALIBRATION = 0.86` (`sky.py`).
  This supersedes the raw map value of section 5.6. It is always on, not an option **(author)**.
- The run metadata and the reduced table's schema metadata record `sfd_recalibration`, and the
  reduced column `ebv_mw` holds the recalibrated value **(implementation)**. A table without the key
  counts as 1.0, the raw map value, and the report and the pilot summary refuse a class whose tables
  mix the two, so runs from before and after the change cannot be pooled **(implementation, added in
  review)**.

### B. The Goldstein et al. 2019 luminosity functions, as an option

A second luminosity-function model for the core-collapse classes, chosen by name: `lf_model =
"vincenzi21"`, the recipe of section 5.5, unchanged **(author)**, or `"goldstein19"`. `vincenzi21` was
the default when the option was added; `goldstein19` is the default since part E.
The values are those of Goldstein, Nugent & Goobar 2019 (arXiv:1809.10147), Table 1: Gaussian in
the peak absolute magnitude, rest-frame Bessell B, Vega system.

| their class | mean | sigma |
|---|---|---|
| IIP | -16.9 | 1.12 |
| IIL | -17.46 | 0.38 |
| IIn | -19.05 | 0.5 |
| Ib/c | -17.51 | 0.74 |

- **Mapping onto our classes (author).** IIn uses IIn; IIb, Ib, Ic and Ic-BL use Ib/c. II is a
  mixture: each type II draw uses the IIL function with probability 9.7 / (69.9 + 9.7), about 0.122,
  and the IIP function otherwise; the two numbers are the volume-limited percentages of II-P and II-L
  among SNe II in Li et al. 2011 (MNRAS 412, 1441), Table 7. Any type II template can receive either
  function; the templates are not split into IIP and IIL sets.
- **Normalisation (implementation).** Every template is scaled so that its own peak absolute
  magnitude in Bessell B, Vega (`peakmag("bessellb", "vega")` of the sncosmo template at its default
  amplitude, sncosmo's own definition of the peak) equals the drawn magnitude. The templates of a
  class therefore do not keep their relative brightness, the native corrections of section 5.5 play
  no part, and the class's peak M_B before host dust is exactly the Gaussian, or the mixture. This is
  what Goldstein et al. do with their single template per class, and the only way to reproduce the
  narrow functions: the templates' own spread in B exceeds 0.5 mag for IIn.
- **Host dust on top (author).** The values set the brightness before host dust, and the host dust
  of section 5.5 is applied unchanged, as Goldstein et al. apply their own dust after normalising.
- **Everything else unchanged (implementation).** The templates and their equal weights within a
  class, the class fractions and rates, and SN Ia. Choosing `goldstein19` for SN Ia changes nothing
  but is recorded.
- **The draw (implementation).** Every class draws a uniform number that picks the component of its
  mixture (drawn, and unused, for a class with one function) and a standard-normal number; the
  magnitude shift stored as `mag_shift` keeps its meaning, the shift applied to the template at
  its default amplitude.
- **Guard against mixing (implementation).** The run metadata and the reduced table's schema metadata
  record `lf_model`. The report records the models of each class's files and refuses a class that
  mixes two; the pilot summary states the model of each class and refuses a mix the same way. A table
  without the key counts as `vincenzi21`, the only model when it was written.

Sncosmo's peak (sampled every day, with a parabola through the brightest point) differs from the
finely sampled peak of the emitted light by at most 0.009 mag for every template; the tests pin the
emitted B-band peak to the drawn magnitude to 0.01 mag for every template.

### C. Magnification-bounded sampling of the source position, as an option

**Why.** The pilot showed that the systems a survey can identify are rare, highly magnified ones: in
the default mode (source position uniform inside the caustics) only 4.7% of the draws have a total
magnification above 10 and 0.6% above 30, so a few drawn systems carry most of each rate.
lightcurvelynx's `CausticsStrongLensSystem` can instead draw the source uniformly where the total
magnification is at least a minimum `mu_min`, set per system. A trial on 30 of this project's lens
systems (controller's scratch work, outside the repository) measured how good those regions are: up
to a minimum of 10 the traced contour's area agrees with independent Monte Carlo estimates to about
1%; at 30 single systems are off by up to 20% while the node's Monte Carlo area stays unbiased (2.4%
noise per system); at 100 and above the regions degrade. Hence the cap of 30 and the Monte Carlo area
for the weight **(author)**.

**What it does.** An option (`mu_bounded` in `build_setup`, `--mu-bounded` and `--no-mu-bounded`,
`MU_BOUNDED` in the job script), off by default when it was added and on by default since part E.
Each system goes through these steps, all inside the graph, so that
the lens node's `mu_min` is known before it draws the source position:

1. **Unlensed peak magnitudes** (`unlensed_peak.py`). The supernova's unlensed, observer-frame peak
   AB magnitudes in g, r and i, from the parameters already drawn for it. They are found by evaluating
   the source model itself through lightcurvelynx every 0.05 rest-frame days over the class's
   simulated window, without lensing and without the Milky Way dust, which only dims and so makes the
   bound more cautious **(implementation)**. Against the peak of the source's own band fluxes on a
   0.05-day observer grid they agree to within 0.005 mag for every class (the requirement was 0.1 mag,
   and never fainter by more than 0.1 mag); a half-day grid missed the sharp peaks of some
   core-collapse templates by up to 0.13 mag.
2. **Needed magnification.** `mu_need`, the smallest total magnification at which the system could be
   bright enough for the deepest strategy and the absolute-magnitude cut: the minimum over the
   filters of `10 ** (0.4 * (m_unl_f - lim_f))` with `lim_f = min(deepest stacked depth in f, M_CUT +
   distmod(z_lens))`. It is the quantity the pilot summary already computed from simulated peaks;
   there is one definition, in `magnification_bound.py`, which imports without the simulation stack,
   and the deepest depths and `M_CUT` are defined once, in `conditions.py`, for the reduction, the
   summary, the identification's default cut and the bound **(implementation)**.
3. **The minimum.** `mu_min = min(MU_CAP, mu_need / 10 ** (0.4 * MU_MARGIN_MAG))` with `MU_CAP = 30`
   **(author)** and `MU_MARGIN_MAG = 1.5`, the margin the reduction keeps below the deepest depth, so
   that noise and the approximations of step 1 cannot push an identifiable system under the bound
   **(implementation)**; the default is 0.5 mag since part E. Where `mu_min` is below `MU_FLOOR = 3` or
   not finite, the system is drawn in the default caustic mode: below about 2 the region would not be
   bounded, and at 3 the trial's regions were exact **(implementation)**.
4. **The lens node** gets that `mu_min`, and `estimate_mc_area` true for the systems drawn in a
   magnification region **(implementation)**. These steps draw no random numbers, so the source and
   lens of every system are those of the unbounded run with the same seed; only the source position
   of a system drawn in a magnification region differs.
5. **The weight** of a system drawn in a magnification region uses the node's Monte Carlo area
   (`mc_area`) in place of the caustic area of section 5.9; a system drawn in caustic mode uses the
   caustic area as before **(author)**. The weighted rows of the systems drawn in a magnification
   region estimate the rate of source positions whose total magnification is at least `mu_min`, of
   which only the multiply imaged ones are counted; since `mu_min` lies below the needed magnification
   `mu_need` by the margin, those positions include every one at which the deepest strategy could
   identify the system. A solved system of a magnification region without a finite, positive
   `mc_area` stops the reduction with an error rather than get a weight of 0 **(implementation, added
   in review)**. The reduced table's `area_arcsec2` is the area the weight used,
   and the new columns `mu_min` (NaN in caustic mode), `area_contour_arcsec2` (the node's `area`) and
   `n_draws` record the rest.
6. **What is counted (implementation).** Multiply imaged systems only, as before. In a magnification
   region the node can also draw a singly imaged position; such a row stays in the table with its
   weight and `num_images = 1`, but it is never kept, so it enters no rate. A system for which the
   node finds no source, or whose region cannot be built, is a failed row as before and counts against
   the failure gate.

**A bounded sample is only valid for what it was bounded for (implementation).** The run metadata and
the reduced table's schema metadata record `sampling` (`"caustic"` or `"mu_bounded"`) and, for a
bounded run, `mu_cap`, `mu_margin_mag`, `mu_floor`, `m_cut` and the deepest depths the bound used.
The report refuses a class whose files mix sampling modes (a table without the key counts as
`"caustic"`); for a bounded class it refuses cuts with a fainter absolute-magnitude threshold than the
bound used, and treats a brightening `--class-mag-shift` as it treats the reduction's faint margin:
the margin that remains, `mu_margin_mag` plus the shift, is logged, and below 0.5 mag it is an error.
It also refuses a bounded class when the current deepest depth (`conditions.DEEPEST_DEPTH`) is deeper,
in some filter, than the depth its tables record, and a bounded table that lacks the record of its
bound; the cuts it checks are the cuts it applies **(implementation, added in review)**. It records all
of this in `report_meta.json`. The pilot summary refuses a directory that mixes
sampling modes within a class; for a bounded class it writes the rates of all lensed and of all kept
systems, their effective sample sizes, the kept systems' redshift quantile, the tilted-versus-plain
comparison and the magnification-marginalised cross-check as not available (the sample holds no
low-magnification positions, and its pooled magnifications are truncated), and keeps the bright rate,
its effective sample size, the largest share and the convergence tables.

**The margin as a run option (implementation).** The margin of step 3 is a run option:
`mu_min = min(MU_CAP, mu_need / 10 ** (0.4 * m))` with the margin m from `--mu-margin-mag`
(`MU_MARGIN_MAG=<mag>` in the job script, both only with the bounded sampling), 0.5 mag by default
since part E (1.5 mag when the option was added). It
must be finite and at least 0.5 mag (`conditions.MIN_MARGIN_MAG`, which is also the smallest margin the
report accepts after a brightening shift, so a run at the minimum passes the report without one); any
other value is refused before anything is deleted or simulated. The run metadata and the reduced
table's schema record the margin a run used (`mu_margin_mag`), and the report checks a brightening
`--class-mag-shift` against the smallest margin a class's files record: a margin m allows shifts down
to -(m - 0.5) mag. Files of one class with different margins may be pooled, since each is an unbiased
sample of the identifiable systems. In the pilot the noise at the detection and magnitude limits
needed about 0.2 mag of the margin (no identified SN Ia had a total magnification below 0.83 of its
needed one); the rest buys room for brightening shifts at a cost in sample size. Estimated from the
pilot, for bright systems, with the `vincenzi21` functions and the pooled magnification distribution
of all classes (floor 3, cap 30; `docs/pilot/analysis/mu_bounded_margin_gain.py`), the gain in
effective sample of bright systems per simulated system, against the unbounded sampling, is:

| class | 1.5 mag | 1.0 | 0.75 | 0.5 |
|---|---|---|---|---|
| Ia | 3.6 | 8.3 | 13.5 | 21.2 |
| II | 16.2 | 35.1 | 48.7 | 65.8 |
| IIb | 1.8 | 2.1 | 2.3 | 2.3 |
| IIn | 7.4 | 23.1 | 35.2 | 51.0 |
| Ib | 10.6 | 18.3 | 20.7 | 22.5 |
| Ic | 16.9 | 54.8 | 73.2 | 93.3 |
| Ic-BL | 4.4 | 10.7 | 15.6 | 25.1 |

The choice of the margin is the author's. With a margin of 1.5 mag a bounded run draws what it drew
before the option existed (a test pins the bound's draws recorded at commit 7bc4716).

**The validation run.** With the code of commit 76fb6c6, 16 workers and 125 systems per batch: SN Ia,
magnification-bounded, 2,000 systems, seed 101 (`runs/mu_bounded_check/`, not in the repository),
compared with the unbounded overnight pilot (16,000 SN Ia systems, seeds 1 to 8, code that differs only
by these amendments, so also by the reddening of A). Nothing was tuned.

| quantity | bounded, 2,000 systems | pilot, 16,000 systems | difference |
|---|---|---|---|
| identified rate, `g1x/3 r1x/3 i1x/3 shared` | 0.201 ± 0.056 (ess 13.0) | 0.108 ± 0.022 (ess 23.1) | 1.55 combined s.e. |
| identified before peak, same strategy | 0.170 ± 0.049 (ess 12.0) | 0.094 ± 0.022 (ess 18.3) | 1.42 combined s.e. |
| bright rate of the pilot summary, direct | 0.435 ± 0.087 (ess 24.9) | 0.353 ± 0.050 (ess 49.5) | 0.82 combined s.e. |
| bright rate, the pilot's marginalised cross-check | | 0.444 ± 0.009 | 0.10 combined s.e. |

Rates are per 1000 deg² per year. The effective sample per simulated system is 4.5 times the pilot's
for the identified rate (0.0065 against 0.0014), 5.2 times for the rate before peak and 4.0 times for
the bright rate (0.0124 against 0.0031). Every one of the 89 strategies of the four slices has a higher
SN Ia rate in the bounded run, by 0.65 to 1.69 combined standard errors (median 1.39; the strategies
share their systems, so these are not independent). Split by how the bounded run drew the systems,
the identified rate of the reference strategy is 0.076 ± 0.041 from the systems drawn in a
magnification region (10 identified systems; the pilot, from its systems that the bound would have put
in a region, 0.021 ± 0.011 from 14) and 0.125 ± 0.038 from those drawn in caustic mode, which are drawn
exactly as in the pilot (pilot 0.087 ± 0.020). None of the pilot's 974 bright and 790 identified SN Ia
systems lies below the `mu_min` the bound would have set (the smallest ratio of `mu_total` to `mu_min`
is 3.3), while the bound would have left out 62% of its draws, carrying 95% of its lensed rate. The
bounded direct bright rate agrees with the pilot's marginalised cross-check, which the pilot summary
read as a sign that the pilot had not yet drawn all the rare events that carry the rate.

Of the 2,000 bounded systems, 1,215 (60.75%) were drawn in a magnification region and 785 in caustic
mode; no system failed; 10 were singly imaged, none kept. `mu_min`: from 3.0 to 30, median 17.6
(quartiles 7.2 and 30), 469 systems at the cap of 30. `mc_area / area_contour`: median 0.984, range
0.725 to 1.078. `n_draws`: median 2 (4 in a region, 1 in caustic mode), maximum 677. The smallest
ratio of the summed image magnification to `mu_min` is 0.996. The simulation took 405.6 seconds,
3.24 core-seconds per system (the pilot's SN Ia runs: a median of 3.02). A core-collapse smoke run
(IIn, bounded, `goldstein19`, 500 systems, seed 102) simulated, reduced, summarised and reported
without error: 379 systems in a region, none failed.

**The paired validation.** The controller then ran the bounded SN Ia sampling on the pilot's own seeds
(1 to 8, 2,000 systems each, 16,000 in all, 12 workers and 125 systems per batch, so with the pilot's
batches) into `runs/mu_bounded_paired/` (not in the repository), simulated and reduced at 5e5dfee: its
tables' schema does not record `sfd_recalibration`, which came later (their run metadata does, 0.86).
`docs/pilot/analysis/mu_bounded_paired.py` compares it with the pilot system by system,
`docs/pilot/analysis/mu_bounded_own_bound.py` tests the region weights and
`docs/pilot/analysis/mu_bounded_high_mu_rate.py` compares the rate above high magnifications; the
numbers below are their output on the complete run. Sources and lenses are identical in all 16,000
rows; 9,734 systems (60.8%) were drawn in a magnification region, and every one of the 6,266 drawn in
caustic mode repeats the pilot's draw (the same total magnification and number of images; its peak is
brighter by a median 0.019 mag in r through the recalibrated reddening).

| quantity (per 1000 deg² per year) | bounded | pilot | paired difference |
|---|---|---|---|
| identified, `g1x/3 r1x/3 i1x/3 shared` | 0.1286 ± 0.0216 (ess 35.3) | 0.1082 ± 0.0225 (ess 23.1) | +0.0204 ± 0.0136 (1.50 s.e.) |
| identified before peak | 0.1058 ± 0.0194 | 0.0940 ± 0.0220 | |
| spectroscopic | 0.0438 ± 0.0074 | 0.0326 ± 0.0075 | |
| bright rate, direct | 0.4302 ± 0.0351 (ess 148.5) | 0.3529 ± 0.0501 (ess 49.5) | +0.0773 ± 0.0469 (1.65 s.e.) |

The bounded direct bright rate is 0.968 ± 0.081 of the pilot's magnification-marginalised estimate,
0.4444 ± 0.0088 (−0.39 combined s.e.). Split by how the bounded run drew the systems, the identified
rate is 0.0380 ± 0.0094 (ess 16.1) from the systems drawn in a region against the pilot's 0.0188 ±
0.0110 (ess 2.9) from the same systems, and 0.0906 ± 0.0195 against 0.0894 ± 0.0196 from those drawn
in caustic mode (paired difference +0.0012 ± 0.0015, from the recalibrated reddening and from
independent realisations of phase and noise: the report's random stream follows the kept systems in
order, and these differ between the two runs, so almost no caustic-mode system gets the same phase and
noise draws in both). The most direct test
of the region weights: for each of the 9,734 region systems, the rate of multiply imaged positions at or
above its own `mu_min`, which the bounded run samples exactly and the pilot estimates from the rows of
the same systems with `mu_total >= mu_min` (672 of them), is 1.034 ± 0.072 times the pilot's (paired
error); by range of `mu_min` the ratio is 1.106 ± 0.075 for [3, 5), 0.939 ± 0.121 for [5, 10),
1.567 ± 0.306 for [10, 20), 0.746 ± 0.446 for [20, 30) and 0.786 ± 0.309 at the cap of 30 (421, 183, 35,
10 and 23 pilot rows). The rate of multiply imaged systems above a total magnification, which the
bounded run samples completely from 30 on, is bounded over pilot 0.867 ± 0.194 above 30 (−0.60 s.e.;
effective sample 722 against 21), 0.750 ± 0.259 above 50 (−0.73 s.e.) and 0.873 ± 0.657 above 100
(−0.17 s.e.); the script's line above 300 is left out, since the pilot has a single system there and
its standard error means nothing. No system failed; 119
were singly imaged, none kept. The Monte Carlo area is a median 0.983 of the contour area (mean 0.968,
range 0.578 to 1.258); `n_draws` in the regions has a median of 4, a 99% quantile of 218 and a maximum
of 1,682; the smallest ratio of the summed image magnification to `mu_min` is 0.984. The effective
sample grew 3.0 times for the bright rate (148.5 against 49.5, next to the estimate of 3.6 in the table
above) and 1.5 times for the identified rate (35.3 against 23.1). Most of the variance of the bounded
SN Ia identified rate sits in systems drawn in caustic mode (81% of the sum of squared contributions)
and in systems that need a total magnification between 6 and 12 (77%), just under the 11.9 at which
the bound with a margin of 1.5 mag starts to draw in a region.

### D. Several detections brighter than the cut **(author)**

The author asked on 10 December 2026 for a setting `min_brighter_than_cut` of the identification cuts
(`identify.Cuts`), 3 by default: a system is identified at the first detection at which the detections
so far number at least `min_detections`, cover at least `min_filters` filters, span at least
`min_span_days` days and include at least `min_brighter_than_cut` detections brighter than `m_cut` at
the lens distance modulus (in any filter). This supersedes the rule of section 6.4, one detection
brighter than the cut, which is the value 1; 0 switches the magnitude requirement off. The report's
option `--min-brighter-than-cut N` (`MIN_BRIGHTER_THAN_CUT=N` with `scripts/run_report.sh`) changes it,
and a magnification-bounded class is refused with a value below 1, since its bound was drawn for
systems that pass the cut **(implementation)**. Every identified rate quoted in the documents of
2026-12-09 and 2026-12-10, both validation paragraphs above included, used 1. Reports written from now
on record the value under `cuts` in `report_meta.json`; a report without the key used 1. Nothing was
rerun for this change (the author's instruction).

### E. New defaults: Goldstein et al. functions, bounded sampling, a 0.5 mag margin **(author)**

The author asked on 10 December 2026 for three new defaults. The luminosity-function model of the
core-collapse classes is `goldstein19` by default (`conditions.DEFAULT_LF_MODEL`; `--lf-model`, and
`LF_MODEL` in the job script, still choose `vincenzi21`). The margin of the magnification bound is
0.5 mag by default (`magnification_bound.MU_MARGIN_MAG`, set to the smallest margin allowed,
`conditions.MIN_MARGIN_MAG`; `--mu-margin-mag`, and `MU_MARGIN_MAG` in the job script, still choose a
larger one). A margin of m allows brightening shifts down to -(m - 0.5) mag, so with the default margin
the report accepts no brightening `--class-mag-shift` on a bounded sample. Source positions are drawn
with the magnification-bounded sampling of part C by default (`build_setup` and `simulate.run` with
`mu_bounded=True`); `--no-mu-bounded`, and `MU_BOUNDED=0` in the job script, choose the caustic
sampling, which gives the rate of all lensed systems and the other quantities that a bounded sample
cannot estimate. These changes were made without a test run and without a review, on the author's
instruction.

### Addition of 2026-12-11 **(author)**

The author asked on 11 December 2026 for a second set of figures in which every rate includes the
efficiency of spectroscopic follow-up (`identify.eps_spec`, 1 / (1 + exp(4.5 (m − 19.5))) at the
observed peak magnitude m) and the lead time is that of the same sample, and for the two panels of the
area-against-depth figure to share their y axis. The author chose new columns in the report table, and
reruns the report.

- **The spectroscopic before-peak rate.** `rate_spec_before_peak` is the rate of the systems identified
  before peak, each identified system and realisation weighted by its spectroscopic efficiency, with its
  Monte Carlo error, its effective sample size `ess_spec_before_peak` and its yield
  `yield_spec_before_peak_per_year`, computed and summed over the classes as the other rates are.
- **The lead time of the spectroscopic sample.** `dt_spec_q16`, `dt_spec_q50` and `dt_spec_q84` are the
  quantiles of Δt_disc with each entry weighted by its weight times its spectroscopic efficiency, with
  errors from a bootstrap over systems, pooled over the classes as the other quantiles are.
- **The ratios.** `rate_spec_rel` and `rate_spec_before_peak_rel` give the spectroscopic and the
  spectroscopic before-peak rates relative to the reference strategy, with paired errors, as
  `rate_rel` and `rate_before_peak_rel` do.
- **The columns before them are unchanged (implementation).** The new columns follow all the others,
  which keep their names, places and, for the same samples, seed, realisations and chunk size, their
  values bit for bit: the new bootstraps draw from each generator after the existing ones. A test
  reproduces a table recorded at commit 6d29f97.
- **The second set of figures.** The figures command also writes `common_cadence_spec.pdf`,
  `filter_importance_spec.pdf` and `area_depth_spec.pdf` (with `_<class>` before `.pdf` for a class other
  than `all`): the three figures with the spectroscopic rates, yields, before-peak ratio and lead times
  in place of the current ones. Their titles, axis labels and legends say so, and the note under each
  gives the efficiency, with the defaults of `identify.Cuts` **(implementation)**, and the reference
  strategy's effective sample sizes of the two spectroscopic rates. A table from before the new columns
  gives the current figures only, with a printed line saying so.
- **The shared y axis.** The two panels of the area-against-depth figure share one y axis, up to the
  larger of their two upper limits, and both keep their tick labels, in both sets of figures.
