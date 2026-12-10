# Pilot summary: the overnight pilot of 9 to 10 December 2026

## How this pilot was run

The pilot simulated strongly lensed supernovae of the seven classes of this project (SN Ia and
the core-collapse classes II, IIb, IIn, Ib, Ic and Ic-BL) on the workstation, to test the
simulation and reduction chain on real output and to measure what a production run will need.

- It ran in rounds of independent seeds. Each round simulated and reduced 2,000 lensed systems
  for each of the seven classes, with the round number as the seed. Every class and seed has its
  own random stream (`numpy.random.default_rng([seed, class index])`), so the rounds are
  independent samples of the same population.
- The velocity dispersion of each lens galaxy was drawn from a tilted distribution: the velocity
  dispersion function multiplied by the fourth power of the velocity dispersion, which favours
  the massive lenses that carry most of the lensing rate. Each system's rate weight corrects for
  the tilt. The source redshift was drawn uniformly between 0.01 and 2.
- Each run used 16 worker processes and 125 systems per batch, from a frozen checkout of commit
  79896d6, whose `src/` directory is identical to the simulation code of the branch this summary
  is committed on. Every run's metadata file records that commit, no modified tracked files, 2,000
  systems, 16 workers and 125 systems per batch.
- Rounds 1 and 2 also simulated a plain-draw SN Ia run (the velocity dispersion drawn from the
  untilted function), with seeds 1001 and 1002, into `runs/pilot_plain`. It is used only for the
  comparison of the tilted and the plain draw below.
- The loop that ran the rounds is `runs/pilot-rounds.sh` (not part of the repository). Its log is
  `runs/pilot_rounds.log`, and `runs/pilot_timings.tsv` holds one line per run with the seconds
  spent simulating and reducing. The loop started at 22:50:55 on 9 December 2026 and finished at
  05:15:42 on 10 December 2026, a wall-clock span of 6 hours 25 minutes. It starts a new round only
  before a deadline set when it is launched; it completed 8 rounds, and round 8 was the last to
  start. All 58 runs (56 tilted, 2 plain) ended with exit status 0 for both the simulation and the
  reduction, and the reduction found no failed system in any of them.
- This summary uses every reduced table in `runs/pilot`: 8 rounds per class (seeds 1 to 8), so
  16,000 systems per class and 112,000 in all, and the two plain-draw tables (4,000 SN Ia systems).

Everything from the first table to the end of the section "How to read this" is the unchanged
output of

```bash
PYTHONPATH=src python -m ztf_iv_forecasts.pilot_report --run-dir runs/pilot --plain-dir runs/pilot_plain \
    --out <file>
```

run at commit afafc4f, pasted between the hand-written sections. The sections "Time and size" and
"Reading" after it were written by hand from the numbers in this document and in
`runs/pilot_timings.tsv`.

### The columns of the generated tables

All rates are numbers of supernovae per 1000 deg² of sky per year, and every `_se` column is the
Monte Carlo standard error of the rate before it. A system's rate weight is its contribution to
the rate of lensed supernovae, in events per year per steradian.

- `n`: the number of simulated systems. `n_failed`: the systems for which the lens solver failed.
  `failed_share`: the share of the summed `weight_sis` (the rate weight computed with the area of
  the Einstein disc of a singular isothermal sphere, which a failed system keeps) carried by the
  failed systems.
- `kept_fraction`: the share of systems the reduction kept, those brighter in some filter than the
  deepest stacked depth plus a margin of 1.5 mag; only kept systems carry light curves.
- `ess_all`, `ess_kept`, `ess_bright`: the effective sample size, (Σw)² / Σw² over the rate weights
  w, of all systems, of the kept ones and of the bright ones. It is the number of equally weighted
  systems that would give the same statistical precision.
- `n_bright`: the number of bright systems, the kept systems that, in at least one filter, peak
  brighter than the deepest stacked 5σ depth (four exposures) and at a peak magnitude minus the
  lens's distance modulus below -20.5. This is an upper bound on what the deepest strategy could
  identify, since it ignores the requirements on detections, filters and span.
- `top_share_bright`: the largest share of the bright rate that a single system carries.
- `bright_rate_per_1000deg2`: the direct rate of bright systems. `bright_rate_marg`: the
  marginalised rate of bright systems, in which each system's own magnification is replaced by
  the magnification distribution of all simulated lens systems; `ess_bright_marg` is its
  effective sample size, and `marg_tail_share` the share of it that needs a magnification above
  the 99.5% quantile of that distribution, where a μ⁻² law (μ the total magnification) replaces
  the drawn values. The section "How to read this" explains both rates.
- `lensed_rate_per_1000deg2`: the rate of all multiply imaged supernovae, whatever their
  brightness; `kept_rate_per_1000deg2`: the same for the kept systems.
- `z_source_q95_kept`: the 95% quantile of the source redshift of the kept systems, weighted by
  rate.
- `n_truncated`: the systems with a truncated light curve, those with an image whose reference
  time lies within 10 days of the end of the simulated window, or after it.
- "Failure gate" passes when the failed systems carry at most 1% of the summed `weight_sis` in
  every class.
- In the convergence tables, `seeds` is the number of rounds included, from seed 1 upwards.

## Generated summary

| class | n | n_failed | failed_share | kept_fraction | ess_all | ess_kept | n_bright | ess_bright | top_share_bright | bright_rate_per_1000deg2 | bright_rate_se | bright_rate_marg | bright_rate_marg_se | ess_bright_marg | marg_tail_share | lensed_rate_per_1000deg2 | lensed_rate_se | kept_rate_per_1000deg2 | z_source_q95_kept | n_truncated |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Ia | 16000 | 0 | 0 | 0.4117 | 3097 | 515.1 | 974 | 49.54 | 0.08695 | 0.3529 | 0.05006 | 0.4444 | 0.008787 | 2206 | 0.1326 | 127.6 | 2.06 | 8.117 | 1.431 | 256 |
| II | 16000 | 0 | 0 | 0.1081 | 2670 | 13.13 | 20 | 5.505 | 0.2994 | 0.008975 | 0.003825 | 0.0718 | 0.008132 | 77.58 | 0.7474 | 1136 | 20.07 | 2.521 | 1.66 | 29 |
| IIb | 16000 | 0 | 0 | 0.142 | 2621 | 21.67 | 80 | 4.087 | 0.3764 | 0.07839 | 0.03877 | 0.07357 | 0.02681 | 7.524 | 0.1542 | 190.6 | 3.404 | 0.8087 | 1.999 | 34 |
| IIn | 16000 | 0 | 0 | 0.252 | 2674 | 138.9 | 227 | 5.004 | 0.3385 | 0.07347 | 0.03284 | 0.0756 | 0.002788 | 703.2 | 0.4122 | 81.96 | 1.447 | 1.338 | 1.822 | 32 |
| Ib | 16000 | 0 | 0 | 0.1103 | 2640 | 25.43 | 31 | 2.714 | 0.5046 | 0.008458 | 0.005134 | 0.005673 | 0.0007987 | 50.3 | 0.4465 | 189.5 | 3.37 | 0.1596 | 1.127 | 32 |
| Ic | 16000 | 0 | 0 | 0.1384 | 2672 | 20.63 | 23 | 2.925 | 0.5391 | 0.001169 | 0.0006833 | 0.002767 | 0.0002037 | 182.4 | 0.6704 | 127.9 | 2.257 | 0.07688 | 0.7681 | 29 |
| Ic-BL | 16000 | 0 | 0 | 0.1566 | 2631 | 37.63 | 61 | 4.605 | 0.3424 | 0.009645 | 0.004494 | 0.008484 | 0.0007777 | 118.1 | 0.244 | 18.44 | 0.3286 | 0.1587 | 1.75 | 38 |

n_bright and ess_bright count the kept systems that, in at least one filter, peak brighter than the deepest stacked depth and at peak_mag - distmod(z_lens) < -20.5: an upper bound on what the deepest strategy could identify, since it ignores the requirements on detections, filters and span. Choose the production size from ess_bright.

Tilted versus plain draw, Ia lensed rate per 1000 deg2:

| draw | lensed_rate_per_1000deg2 | lensed_rate_se | ess_all |
| --- | --- | --- | --- |
| tilted | 127.6 | 2.06 | 3097 |
| plain | 123.7 | 10.91 | 124.6 |

Difference: 3.902 (0.35 combined standard errors)

Failure gate: PASS

## Convergence of the identifiable rate

Each table gives the rates of the class's first 1, 2, 4, ... seeds, in increasing order of seed, and of all of them.

### Ia

| seeds | n | n_bright | ess_bright | bright_rate_per_1000deg2 | bright_rate_se | top_share_bright | bright_rate_marg | bright_rate_marg_se | marg_tail_share |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 1 | 2000 | 106 | 7.7 | 0.273 | 0.09822 | 0.2342 | 0.4429 | 0.02484 | 0.1241 |
| 2 | 4000 | 228 | 9.854 | 0.4758 | 0.1514 | 0.258 | 0.4327 | 0.01728 | 0.1288 |
| 4 | 8000 | 477 | 21.66 | 0.4008 | 0.08601 | 0.1531 | 0.4419 | 0.01239 | 0.1261 |
| 8 | 16000 | 974 | 49.54 | 0.3529 | 0.05006 | 0.08695 | 0.4444 | 0.008787 | 0.1326 |

### II

| seeds | n | n_bright | ess_bright | bright_rate_per_1000deg2 | bright_rate_se | top_share_bright | bright_rate_marg | bright_rate_marg_se | marg_tail_share |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 1 | 2000 | 3 | 1 | 0.01374 | 0.01374 | 1 | 0.06349 | 0.01066 | 0.8827 |
| 2 | 4000 | 4 | 1 | 0.006868 | 0.006868 | 1 | 0.07066 | 0.009552 | 0.8015 |
| 4 | 8000 | 6 | 1.429 | 0.004208 | 0.00352 | 0.816 | 0.07799 | 0.01517 | 0.6798 |
| 8 | 16000 | 20 | 5.505 | 0.008975 | 0.003825 | 0.2994 | 0.0718 | 0.008132 | 0.7474 |

### IIb

| seeds | n | n_bright | ess_bright | bright_rate_per_1000deg2 | bright_rate_se | top_share_bright | bright_rate_marg | bright_rate_marg_se | marg_tail_share |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 1 | 2000 | 8 | 3.017 | 6.871e-05 | 3.954e-05 | 0.438 | 0.03758 | 0.008847 | 0.3217 |
| 2 | 4000 | 16 | 1.625 | 0.002491 | 0.001954 | 0.7682 | 0.03852 | 0.007804 | 0.2893 |
| 4 | 8000 | 33 | 3.092 | 0.05172 | 0.02941 | 0.4764 | 0.05036 | 0.008114 | 0.2293 |
| 8 | 16000 | 80 | 4.087 | 0.07839 | 0.03877 | 0.3764 | 0.07357 | 0.02681 | 0.1542 |

### IIn

| seeds | n | n_bright | ess_bright | bright_rate_per_1000deg2 | bright_rate_se | top_share_bright | bright_rate_marg | bright_rate_marg_se | marg_tail_share |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 1 | 2000 | 23 | 8.432 | 0.01875 | 0.006446 | 0.2011 | 0.08665 | 0.01338 | 0.4003 |
| 2 | 4000 | 58 | 2.283 | 0.1277 | 0.08452 | 0.6245 | 0.08793 | 0.007864 | 0.4026 |
| 4 | 8000 | 114 | 3.803 | 0.1277 | 0.06549 | 0.3894 | 0.082 | 0.004643 | 0.4104 |
| 8 | 16000 | 227 | 5.004 | 0.07347 | 0.03284 | 0.3385 | 0.0756 | 0.002788 | 0.4122 |

### Ib

| seeds | n | n_bright | ess_bright | bright_rate_per_1000deg2 | bright_rate_se | top_share_bright | bright_rate_marg | bright_rate_marg_se | marg_tail_share |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 1 | 2000 | 3 | 1.963 | 0.0001445 | 0.0001031 | 0.5689 | 0.003227 | 0.0005146 | 0.6198 |
| 2 | 4000 | 10 | 1.977 | 0.0003776 | 0.0002685 | 0.6876 | 0.003816 | 0.0004322 | 0.6368 |
| 4 | 8000 | 15 | 2.136 | 0.0001963 | 0.0001343 | 0.6611 | 0.00518 | 0.0006404 | 0.5345 |
| 8 | 16000 | 31 | 2.714 | 0.008458 | 0.005134 | 0.5046 | 0.005673 | 0.0007987 | 0.4465 |

### Ic

| seeds | n | n_bright | ess_bright | bright_rate_per_1000deg2 | bright_rate_se | top_share_bright | bright_rate_marg | bright_rate_marg_se | marg_tail_share |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 1 | 2000 | 3 | 1.24 | 0.005639 | 0.005065 | 0.8938 | 0.002875 | 0.0003869 | 0.7063 |
| 2 | 4000 | 4 | 1.243 | 0.002823 | 0.002532 | 0.8926 | 0.002764 | 0.0002596 | 0.7193 |
| 4 | 8000 | 12 | 2.119 | 0.001936 | 0.00133 | 0.6509 | 0.002677 | 0.0001771 | 0.7054 |
| 8 | 16000 | 23 | 2.925 | 0.001169 | 0.0006833 | 0.5391 | 0.002767 | 0.0002037 | 0.6704 |

### Ic-BL

| seeds | n | n_bright | ess_bright | bright_rate_per_1000deg2 | bright_rate_se | top_share_bright | bright_rate_marg | bright_rate_marg_se | marg_tail_share |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 1 | 2000 | 9 | 1.914 | 0.008945 | 0.006464 | 0.6723 | 0.009674 | 0.002574 | 0.221 |
| 2 | 4000 | 18 | 2.666 | 0.00943 | 0.005774 | 0.5072 | 0.009598 | 0.001594 | 0.1966 |
| 4 | 8000 | 35 | 3.423 | 0.01097 | 0.005927 | 0.4643 | 0.008898 | 0.00108 | 0.2175 |
| 8 | 16000 | 61 | 4.605 | 0.009645 | 0.004494 | 0.3424 | 0.008484 | 0.0007777 | 0.244 |

## How to read this

The direct rate of bright systems, bright_rate_per_1000deg2 (the upper bound on the identifiable ones defined above), is the summed weight of the bright systems that happened to be drawn, divided by the number of simulated systems and scaled to 1000 deg2. When one system carries a large share of it (top_share_bright above about 0.2), or the rate moves by several times its error (bright_rate_se) from one row of a convergence table to the next, the direct rate and its error are not yet reliable. The marginalised rate, bright_rate_marg, replaces each system's own magnification by the magnification distribution of all simulated lens systems, which removes most of that noise. It rests on three assumptions: every lens has the same magnification distribution; that distribution is the pooled magnifications up to their (1 - f) quantile, with f = min(0.5, max(0.005, 10 / n)) for n pooled values (the 99.5% quantile for a pool of 2000 or more), and a mu^-2 law above it, so whatever part of the marginalised rate needs higher magnifications rests on that law and not on drawn systems (marg_tail_share is that part's share of the marginalised rate); and a system's peak flux scales in proportion to its total magnification. The quoted error of the marginalised rate, bright_rate_marg_se, treats the pooled magnification distribution, tail law included, as exact, so it understates the uncertainty of that estimate. A direct rate well below the marginalised one most likely means that the rare events that carry the rate have not been drawn yet. A direct rate well above the marginalised one, together with a large top_share_bright, most likely means that a single drawn system is inflating the direct estimate.

## Time and size

From `runs/pilot_timings.tsv`: 58 runs of 2,000 systems each, every one with 16 workers and 125
systems per batch.

- Simulation: a median of 388.5 seconds per run, ranging from 326 to 456 seconds. Reduction: a
  median of 5 seconds, ranging from 4 to 11 seconds.
- Core-seconds per system (seconds × 16 workers / 2,000 systems): 3.11 for the simulation at the
  median, ranging from 2.61 to 3.65, and 0.04 for the reduction (0.03 to 0.09). The machine was
  also running tests and code reviews during the night, so these figures include some contention
  for the processors.
- The classes differ little. Median seconds per run of the tilted draw, simulation (range) and
  reduction:

  | class | simulation, median (range) | reduction, median (range) |
  | --- | --- | --- |
  | Ia | 378 (326 to 452) | 5 (4 to 6) |
  | II | 395 (369 to 410) | 5 (5 to 5) |
  | IIb | 396 (380 to 456) | 5 (4 to 11) |
  | IIn | 386.5 (377 to 404) | 5 (5 to 5) |
  | Ib | 399 (381 to 409) | 5 (4 to 10) |
  | Ic | 389 (380 to 423) | 5 (4 to 6) |
  | Ic-BL | 387 (380 to 451) | 5 (4 to 5) |

  The two plain-draw runs took 387 and 385 seconds to simulate and 5 seconds each to reduce.
- Size of a reduced table of 2,000 systems (median over the 8 rounds, in MB of 10⁶ bytes): Ia
  3.24, IIn 2.32, IIb 1.83, Ic 1.67, II 1.54, Ic-BL 1.50, Ib 1.44. The 56 tables take 108 MB
  together; a run's metadata file is about 0.8 kB. The size roughly follows the kept fraction (the
  length of the light curves matters too), since only kept systems carry light curves.
- Memory: the 16 workers of a run used about 13 to 14 GB together, about 1 GB each, as seen on the
  machine during the night (the run does not record it).
- The summary command itself took 2.6 seconds and at most 0.6 GB of memory (a peak resident set
  of 578,348 KiB) for the 58 tables.

## Reading

**The three gates.** No system failed: `n_failed` is 0 in every class, out of 16,000 systems
each, so `failed_share` is 0 and the failure gate passes. The tilted draw gives an SN Ia lensed
rate of 127.6 ± 2.06 per 1000 deg² per year from 16,000 systems, and the plain draw 123.7 ± 10.91
from 4,000 systems; the difference of 3.9 is 0.35 combined standard errors, so the tilted draw and
its weights reproduce the plain draw's rate within the errors. The tilt also gives far more
effective systems per simulated system: 3,097 effective out of 16,000 tilted systems (0.19 each)
against 124.6 out of 4,000 plain ones (0.03 each). Truncated light curves are rare: 256 of the
16,000 SN Ia systems (1.6%) and 29 to 38 of the 16,000 systems of each core-collapse class (0.18
to 0.24%).

**Convergence of the rate of bright systems.** Only the SN Ia direct rate is usable yet. Its
convergence table moves by at most 2.1 times the error of the earlier row from one row to the next
(0.273 ± 0.098, 0.476 ± 0.151, 0.401 ± 0.086 and 0.353 ± 0.050 for 1, 2, 4 and 8 rounds), its
`top_share_bright` is 0.087 and its `ess_bright` 49.5. No core-collapse direct rate is usable yet:
every one has `top_share_bright` above 0.2 and `ess_bright` below 6, and three of them (IIb, IIn
and Ib) jump by many times the error of the earlier row between rows.

- II: `top_share_bright` 0.30, `ess_bright` 5.5. One system carried the whole bright rate with
  1 and 2 rounds (`top_share_bright` 1), so the rate roughly halved as the sample doubled (0.0137,
  0.0069, 0.0042) until more bright systems appeared in rounds 5 to 8 (0.0090 ± 0.0038).
- IIb: `top_share_bright` 0.38, `ess_bright` 4.1. The rate moved from 0.0025 ± 0.0020 with 2
  rounds to 0.052 ± 0.029 with 4, 25 times the earlier error, and is 0.078 ± 0.039 with 8.
- IIn: `top_share_bright` 0.34, `ess_bright` 5.0, lower than the 8.4 of the first round alone. The
  rate moved from 0.019 ± 0.006 with 1 round to 0.128 ± 0.085 with 2, 17 times the earlier error,
  and is 0.073 ± 0.033 with 8.
- Ib: `top_share_bright` 0.50, `ess_bright` 2.7. The rate stayed between 0.00014 and 0.00038 for 1
  to 4 rounds, then moved to 0.0085 ± 0.0051 with 8, about 60 times the error of the row before.
- Ic: `top_share_bright` 0.54, `ess_bright` 2.9. The rate roughly halves as the sample doubles (0.0056,
  0.0028, 0.0019, 0.0012 ± 0.0007), the pattern of one heavy system being diluted.
- Ic-BL: `top_share_bright` 0.34, `ess_bright` 4.6. The rate is steady within its errors (0.0089
  to 0.0110, 0.0096 ± 0.0045 with 8 rounds), but one system still carries a third of it.

**The cross-check.** The direct and the marginalised rate of bright systems, with 8 rounds, and
the share of the marginalised rate that rests on the μ⁻² tail law:

| class | direct rate | marginalised rate | `marg_tail_share` |
| --- | --- | --- | --- |
| Ia | 0.353 ± 0.050 | 0.444 ± 0.009 | 0.13 |
| II | 0.0090 ± 0.0038 | 0.072 ± 0.008 | 0.75 |
| IIb | 0.078 ± 0.039 | 0.074 ± 0.027 | 0.15 |
| IIn | 0.073 ± 0.033 | 0.0756 ± 0.0028 | 0.41 |
| Ib | 0.0085 ± 0.0051 | 0.0057 ± 0.0008 | 0.45 |
| Ic | 0.0012 ± 0.0007 | 0.0028 ± 0.0002 | 0.67 |
| Ic-BL | 0.0096 ± 0.0045 | 0.0085 ± 0.0008 | 0.24 |

As "How to read this" says, the error of the marginalised rate understates its uncertainty. In
the terms of that paragraph:

- Ia: the direct rate is below the marginalised one by 1.8 times its own error, and only 13% of
  the marginalised rate rests on the tail law. The rare, highly magnified events that carry part
  of the rate may not all have been drawn yet; the two estimates are not far apart.
- II and Ic: the direct rate is well below the marginalised one (8 and 2.4 times lower), which most
  likely means that the rare events that carry the rate have not been drawn yet. But 75% and 67%
  of their marginalised rates need magnifications above the 99.5% quantile, so for these two
  classes the marginalised rate rests mostly on the μ⁻² law rather than on drawn systems.
- Ib: the two estimates agree within the error of the direct rate, which is above the marginalised
  one by only half its own error. But the jump in the last row of its convergence table (about 60
  times the earlier error), together with `top_share_bright` 0.50, suggests that a single drawn
  system carries much of the direct estimate. 45% of the marginalised rate rests on the tail law.
- IIn and Ic-BL: the two estimates agree within the error of the direct rate; 41% and 24% of the
  marginalised rates rest on the tail law.
- IIb: the two estimates agree, but the cross-check is not a converged number either. The
  marginalised effective sample is itself small (`ess_bright_marg` 7.5, against 50 to 2,206 for the
  other classes), and the marginalised rate moved from 0.050 to 0.074 between the last two rows of
  the convergence table, with an error of 0.027 in the last row: one system carries about a third
  of the marginalised rate (0.36) and 0.38 of the direct one. The results note
  (`docs/pilot/pilot-results.md`, "Known limitations") traces this to rare, very bright luminosity
  draws on one template, SN 2011fu, which carry the IIb rate.

**What this means for the size of a production run.** The effective sample of bright systems per
1,000 simulated systems, from the last row of each convergence table (16,000 systems), and the
number of systems a class would need for an effective sample of 1,000 bright systems if the
effective sample grew in proportion to the number simulated:

| class | `ess_bright` at 2,000 → 16,000 systems | per 1,000 systems | systems for 1,000, by simple scaling |
| --- | --- | --- | --- |
| Ia | 7.7 → 49.5 | 3.1 | 3.2 × 10⁵ |
| II | 1.0 → 5.5 | 0.34 | 2.9 × 10⁶ |
| IIb | 3.0 → 4.1 | 0.26 | 3.9 × 10⁶ |
| IIn | 8.4 → 5.0 | 0.31 | 3.2 × 10⁶ |
| Ib | 1.96 → 2.7 | 0.17 | 5.9 × 10⁶ |
| Ic | 1.24 → 2.9 | 0.18 | 5.5 × 10⁶ |
| Ic-BL | 1.9 → 4.6 | 0.29 | 3.5 × 10⁶ |

For SN Ia the effective sample grew roughly in proportion to the number simulated (by a factor of
6.4 for 8 times as many systems), so simple scaling is a fair guide there: a few times 10⁵ systems
for an effective sample of a thousand. For the core-collapse classes it grew more slowly than the
number simulated (by factors of 0.6 to 5.5 for 8 times as many systems), because single systems
dominate, so their production size cannot be read off by simple scaling; the scaled figures in the
table are what proportional growth would give, not a prediction. The ratio
`ess_bright_marg / ess_bright` (the gain in effective sample from marginalising over the
magnification) ranges from 1.8 (IIb) to about 140 (IIn), and is 14 or more for every class except
IIb: Ia 45, II 14, IIb 1.8, IIn 140, Ib 19, Ic 62, Ic-BL 26.

*The controller's assessment* (a judgement drawn from these tables and from work outside them, not a
result of the pilot by itself): the variance sits in the magnification of the drawn source position,
not in the source redshift: marginalising over the magnification raises the effective sample by a
factor of roughly 2 (IIb) to 140 (IIn) depending on class, and by 14 or more for every class except
IIb, while a redshift proposal tuned on this pilot would gain a factor of about 1.5. Before a
production run, the sampling of source positions should be weighted towards high magnification (the
lens node can draw source positions only where the magnification exceeds a minimum, which can be set
per system from that supernova's unlensed brightness, and it returns the area of that region for the
weight; a trial on 20 lens systems of this project's population, outside the repository, solved every
system at minima of 10 and 30 at about the cost of an ordinary draw, and found that at a minimum of 30
a Monte Carlo estimate of the region's area is a median of 4.5% smaller than the area from the
region's outline, and up to 27% smaller for single systems, so the weights should use the Monte Carlo
estimate there). For the core-collapse classes the luminosity draw needs the same treatment (a draw
weighted towards bright supernovae, with exact weights), or the tail must be bounded, because after
the magnification it is the rare bright draw that carries the rate. Without these changes, a direct
production run needs, for an effective sample of about a thousand bright systems, a few times 10⁵
systems for SN Ia, where the effective sample has grown in proportion to the number simulated (about
3 per 1,000 systems), and for each core-collapse class several times 10⁶ to 10⁷ or more: simple
scaling gives 2.9 × 10⁶ (II) to 5.9 × 10⁶ (Ib), but their effective samples have grown more slowly
than the number simulated, so scaling is not reliable there.
