# Pilot results: the strategy report on the overnight pilot

This note runs the post-processing (the strategy table and its figures) on the complete overnight
pilot of 9 to 10 December 2026: 8 rounds per class (seeds 1 to 8), 16,000 simulated systems for
each of the seven classes, 112,000 in all. **Every number in this note is a demonstration that the
chain from the reduced tables to the strategy table and the figures runs on real output, not a
forecast.** What the pilot can support depends on two quantities, here under the reference
strategy `g1x/3 r1x/3 i1x/3 shared`: the effective sample size (ess, the number of equally weighted
systems that would give the same statistical precision as the weighted ones) and `top_share` (the
largest share of a rate that a single system carries). For SN Ia, the identified rate rests on an
effective sample of 23 systems (18 for the rate identified before peak, 19 for the spectroscopic
rate), from 790 systems identified, and no system carries more than 11% of it: the pilot can give
SN Ia rates with Monte Carlo errors of about 20%, and compare strategies more precisely than that
through their paired ratios. For the classes summed (`all`), the effective sample is 18 and
`top_share` 0.16, but 23% of the summed identified rate is type IIb and 18% type IIn, each resting
on two or three effective systems, so the summed rates are the SN Ia rates plus the noise of a few
core-collapse systems. No core-collapse class supports a rate: the effective samples of the
identified rate are 2.4 (II), 1.8 (IIb), 2.8 (IIn), 4.8 (Ib), 2.0 (Ic) and 6.1 (Ic-BL), and one
system carries 0.53, 0.69, 0.55, 0.33, 0.67 and 0.27 of it, respectively. The type IIb rate is, in
addition, a product of an unbounded luminosity tail on one template (see "Known limitations"), and
the bright rates of the pilot summary (`docs/pilot/pilot-summary.md`) have not converged for any
core-collapse class.

The identified rates of this note were computed with one detection brighter than the
absolute-magnitude cut; the default is now three (`min_brighter_than_cut` of `identify.Cuts`), so to
reproduce them run the report with `--min-brighter-than-cut 1`, or `MIN_BRIGHTER_THAN_CUT=1` with
`scripts/run_report.sh`.

## What was run

```bash
bash scripts/run_report.sh runs/pilot runs/pilot_report 16
```

The two steps of the script were run by hand under `time`, with the arguments the script passes
(16 threads, seed 1, the four named slices, 4 realisations per system), on the workstation with
nothing else running, at commit afafc4f:

- The report step (`python -m ztf_iv_forecasts.report`) took 2 minutes 22 seconds of wall-clock
  time, 1,174 processor-seconds, and at most 1.67 GB of memory (a peak resident set of
  1,629,964 KiB; GB here and below are 10⁹ bytes). Reading the 56 reduced tables takes about
  half a second of that.
- The figures step (`python -m ztf_iv_forecasts.figures`, once for `all` and once for `Ia`) took
  2.4 seconds for the six figures.
- The whole script, run again into a scratch directory, took 2 minutes 27 seconds and wrote a
  table identical to the first.

The report read every reduced table in `runs/pilot`: 8 files per class, seeds 1 to 8, 2,000 rows
each (its record, `runs/pilot_report/report_meta.json`, lists them). The table has 776 rows: 97 per
class and for the classes summed, from 89 distinct strategies in four slices.

### What the table holds

- **A strategy** is named like `g1x/3 r1x/3 i1x/3 shared`: for each filter (g, r, i) the exposure
  factor (1x is one standard exposure per visit; n exposures reach 1.25 log₁₀ n mag deeper) and
  the cadence in nights between visits. "Shared" means the three filters are observed on the same
  nights, "staggered" that they are offset by 0, 1 and 2 nights. The survey can cover 15,000 deg²
  of standard exposures per night; a strategy's area is 15,000 deg² divided by the sum over filters
  of exposure factor over cadence, capped at 17,400 deg², and its "budget used" is the share of
  the nightly time it uses.
- **The slices.** `cadence_only`: the three filters at a common cadence of 1, 2, 3, 4, 5 or 7
  nights, one exposure per visit (the effect of cadence alone, compared per area). `common`: the
  same cadences, each using the whole nightly time: up to 3 nights at one exposure per visit over a
  smaller area, from 4 nights at the capped area of 17,400 deg² with the smallest common exposure
  factor that uses the whole time (the effect of cadence at fixed telescope time). `one_filter`:
  one filter's cadence and exposures varied, the other two as in the reference. `area_depth`: one
  to four exposures per visit at cadences of 2 and 3 nights, so that depth is traded against area.
- **Identification.** An epoch is a detection when its signal-to-noise ratio is above 5. A system
  is identified at the first detection at which it has at least 5 detections, in at least 2
  filters, spanning at least 5 days, and including one whose magnitude minus the lens galaxy's
  distance modulus is below -20.5 (the signature of magnification). Each kept system is evaluated
  in 4 realisations, each with its own position in the strategy's cycle of nights and its own
  noise; every strategy of a class uses the same random draws, so that differences between
  strategies are not blurred by different noise.
- **Rates** (`rate`, `rate_before_peak`, `rate_spec`) are numbers of lensed supernovae per
  1000 deg² per year that are identified, identified before the peak of their light curve, and
  identified and confirmed spectroscopically (each identified system weighted by a follow-up
  efficiency of 1 / (1 + exp(4.5 (m − 19.5))) at its observed peak magnitude m, so 50% at 19.5
  mag). Each is given with its Monte Carlo standard error (`_se`) and its effective sample size
  (`ess`, `ess_before_peak`, `ess_spec`). `n_identified` is the number of systems identified in at
  least one of the 4 realisations.
- **Yields** are rates times the strategy's area over 1000 deg²: identified supernovae per year
  over the whole survey. A strategy that leaves more than 5% of the telescope time unused has no
  yield (n/a).
- **The discovery lead time** Δt_disc is the time of the peak of the noise-free light curve minus
  the time of identification, in days: positive when a system is identified before its peak. The
  tables give its 16%, 50% and 84% quantiles over the identified systems, weighted by rate, with
  errors from a bootstrap over systems.
- **Ratios to the reference.** `rate_rel` and `rate_before_peak_rel` are the ratios of a
  strategy's rates per area to those of the reference strategy for the same class, with paired
  errors that use the fact that both strategies see the same systems; they are much smaller than
  the errors of the rates themselves. In this note the ratios are given for the yield,
  `rate_rel × area / 15,000 deg²` (the reference's area), so that they compare whole surveys at
  fixed telescope time, with the paired error scaled the same way.

## Effective sample sizes under the reference strategy

Source: `runs/pilot_report/strategy_table.parquet`, slice `cadence_only`, label
`g1x/3 r1x/3 i1x/3 shared`, every class. Rates per 1000 deg² per year; yields per year over
15,000 deg².

| class | identified rate | ess | before-peak rate | ess_before_peak | spectroscopic rate | ess_spec | n_identified | top_share | yield per year | yield before peak per year |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Ia | 0.108 ± 0.022 | 23 | 0.094 ± 0.022 | 18 | 0.0326 ± 0.0075 | 19 | 790 | 0.11 | 1.62 ± 0.34 | 1.41 ± 0.33 |
| II | 0.0016 ± 0.0010 | 2.4 | 0.00094 ± 0.00084 | 1.3 | 0.00020 ± 0.00012 | 2.6 | 19 | 0.53 | 0.024 ± 0.015 | 0.014 ± 0.013 |
| IIb | 0.043 ± 0.032 | 1.8 | 0.000079 ± 0.000046 | 2.9 | 0.022 ± 0.018 | 1.6 | 52 | 0.69 | 0.64 ± 0.48 | 0.00119 ± 0.00070 |
| IIn | 0.034 ± 0.020 | 2.8 | 0.0057 ± 0.0025 | 5.0 | 0.00214 ± 0.00071 | 9.0 | 167 | 0.55 | 0.51 ± 0.30 | 0.085 ± 0.038 |
| Ib | 0.00040 ± 0.00018 | 4.8 | 0.000173 ± 0.000080 | 4.7 | 0.000086 ± 0.000032 | 7.1 | 27 | 0.33 | 0.0061 ± 0.0028 | 0.0026 ± 0.0012 |
| Ic | 0.000099 ± 0.000069 | 2.0 | 0.000096 ± 0.000069 | 1.9 | 0.000034 ± 0.000025 | 1.8 | 17 | 0.67 | 0.0015 ± 0.0010 | 0.0014 ± 0.0010 |
| Ic-BL | 0.000159 ± 0.000065 | 6.1 | 0.000123 ± 0.000058 | 4.5 | 0.000034 ± 0.000016 | 4.5 | 42 | 0.27 | 0.00239 ± 0.00097 | 0.00184 ± 0.00087 |
| all | 0.187 ± 0.044 | 18 | 0.101 ± 0.022 | 21 | 0.057 ± 0.019 | 8.9 | 1114 | 0.16 | 2.80 ± 0.66 | 1.52 ± 0.33 |

The pilot is too small to say anything about the rates of any core-collapse class, for any of the
three quantities: their effective sample sizes are 1.3 to 9.0. SN Ia reaches an effective sample of
18 to 23 for all three. The effective sample of the classes summed is computed for the sum; it is
lower than that of SN Ia alone for the identified and the spectroscopic rate, because the
core-collapse classes add heavily weighted systems.

## The effect of cadence alone

Source: slice `cadence_only`, classes `Ia` and `all`. The three filters share one cadence and one
exposure per visit; rates per 1000 deg² per year. At 4, 5 and 7 nights these strategies cover
17,400 deg² and leave telescope time unused, so they are compared per area only.

SN Ia:

| strategy | identified rate | ess | n_identified | before-peak rate | ess_before_peak |
| --- | --- | --- | --- | --- | --- |
| `g1x/1 r1x/1 i1x/1 shared` | 0.160 ± 0.029 | 30 | 928 | 0.134 ± 0.025 | 29 |
| `g1x/2 r1x/2 i1x/2 shared` | 0.129 ± 0.024 | 28 | 850 | 0.112 ± 0.024 | 23 |
| `g1x/2 r1x/2 i1x/2 staggered` | 0.135 ± 0.025 | 29 | 840 | 0.104 ± 0.022 | 22 |
| `g1x/3 r1x/3 i1x/3 shared` | 0.108 ± 0.022 | 23 | 790 | 0.094 ± 0.022 | 18 |
| `g1x/3 r1x/3 i1x/3 staggered` | 0.131 ± 0.028 | 23 | 791 | 0.096 ± 0.022 | 19 |
| `g1x/4 r1x/4 i1x/4 shared` | 0.115 ± 0.024 | 24 | 756 | 0.081 ± 0.019 | 17 |
| `g1x/4 r1x/4 i1x/4 staggered` | 0.106 ± 0.023 | 22 | 757 | 0.083 ± 0.020 | 17 |
| `g1x/5 r1x/5 i1x/5 shared` | 0.111 ± 0.024 | 22 | 724 | 0.054 ± 0.013 | 19 |
| `g1x/5 r1x/5 i1x/5 staggered` | 0.104 ± 0.023 | 21 | 721 | 0.061 ± 0.014 | 20 |
| `g1x/7 r1x/7 i1x/7 shared` | 0.095 ± 0.022 | 18 | 673 | 0.0350 ± 0.0096 | 13 |
| `g1x/7 r1x/7 i1x/7 staggered` | 0.082 ± 0.018 | 20 | 679 | 0.0271 ± 0.0074 | 13 |

All classes summed:

| strategy | identified rate | ess | n_identified | before-peak rate | ess_before_peak |
| --- | --- | --- | --- | --- | --- |
| `g1x/1 r1x/1 i1x/1 shared` | 0.281 ± 0.055 | 26 | 1326 | 0.150 ± 0.025 | 34 |
| `g1x/2 r1x/2 i1x/2 shared` | 0.224 ± 0.047 | 22 | 1200 | 0.120 ± 0.024 | 26 |
| `g1x/2 r1x/2 i1x/2 staggered` | 0.225 ± 0.046 | 24 | 1192 | 0.113 ± 0.022 | 25 |
| `g1x/3 r1x/3 i1x/3 shared` | 0.187 ± 0.044 | 18 | 1114 | 0.101 ± 0.022 | 21 |
| `g1x/3 r1x/3 i1x/3 staggered` | 0.197 ± 0.043 | 21 | 1126 | 0.103 ± 0.022 | 21 |
| `g1x/4 r1x/4 i1x/4 shared` | 0.167 ± 0.039 | 18 | 1064 | 0.086 ± 0.020 | 19 |
| `g1x/4 r1x/4 i1x/4 staggered` | 0.169 ± 0.039 | 18 | 1070 | 0.089 ± 0.020 | 19 |
| `g1x/5 r1x/5 i1x/5 shared` | 0.146 ± 0.029 | 25 | 1025 | 0.059 ± 0.013 | 22 |
| `g1x/5 r1x/5 i1x/5 staggered` | 0.141 ± 0.029 | 24 | 1021 | 0.067 ± 0.014 | 23 |
| `g1x/7 r1x/7 i1x/7 shared` | 0.111 ± 0.024 | 22 | 949 | 0.0383 ± 0.0096 | 16 |
| `g1x/7 r1x/7 i1x/7 staggered` | 0.098 ± 0.020 | 25 | 952 | 0.0299 ± 0.0075 | 16 |

## The effect of cadence at fixed telescope time

Source: slice `common`, classes `Ia` and `all`. Each cadence uses the whole nightly time: up to 3
nights at one exposure per visit over a smaller area, from 4 nights at the capped area of
17,400 deg² with longer exposures. The yield ratios in the second table of each class are
`rate_rel × area / 15,000 deg²` and `rate_before_peak_rel × area / 15,000 deg²`, with their paired
errors.

SN Ia, rates and yields:

| strategy | exposure factor | area (deg²) | budget used | identified rate | ess | n_identified | yield per year | yield before peak per year |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| `g1x/1 r1x/1 i1x/1 shared` | 1.00 | 5,000 | 1.00 | 0.160 ± 0.029 | 30 | 928 | 0.80 ± 0.15 | 0.67 ± 0.12 |
| `g1x/2 r1x/2 i1x/2 shared` | 1.00 | 10,000 | 1.00 | 0.129 ± 0.024 | 28 | 850 | 1.29 ± 0.24 | 1.12 ± 0.24 |
| `g1x/2 r1x/2 i1x/2 staggered` | 1.00 | 10,000 | 1.00 | 0.135 ± 0.025 | 29 | 840 | 1.35 ± 0.25 | 1.04 ± 0.22 |
| `g1x/3 r1x/3 i1x/3 shared` | 1.00 | 15,000 | 1.00 | 0.108 ± 0.022 | 23 | 790 | 1.62 ± 0.34 | 1.41 ± 0.33 |
| `g1x/3 r1x/3 i1x/3 staggered` | 1.00 | 15,000 | 1.00 | 0.131 ± 0.028 | 23 | 791 | 1.97 ± 0.41 | 1.43 ± 0.33 |
| `g1.15x/4 r1.15x/4 i1.15x/4 shared` | 1.15 | 17,400 | 1.00 | 0.125 ± 0.024 | 26 | 788 | 2.17 ± 0.42 | 1.59 ± 0.37 |
| `g1.15x/4 r1.15x/4 i1.15x/4 staggered` | 1.15 | 17,400 | 1.00 | 0.116 ± 0.023 | 25 | 780 | 2.01 ± 0.40 | 1.59 ± 0.38 |
| `g1.44x/5 r1.44x/5 i1.44x/5 shared` | 1.44 | 17,400 | 1.00 | 0.133 ± 0.028 | 23 | 795 | 2.31 ± 0.48 | 1.48 ± 0.34 |
| `g1.44x/5 r1.44x/5 i1.44x/5 staggered` | 1.44 | 17,400 | 1.00 | 0.126 ± 0.024 | 28 | 801 | 2.19 ± 0.41 | 1.56 ± 0.37 |
| `g2.01x/7 r2.01x/7 i2.01x/7 shared` | 2.01 | 17,400 | 1.00 | 0.152 ± 0.030 | 26 | 817 | 2.64 ± 0.52 | 1.03 ± 0.26 |
| `g2.01x/7 r2.01x/7 i2.01x/7 staggered` | 2.01 | 17,400 | 1.00 | 0.158 ± 0.033 | 22 | 803 | 2.75 ± 0.58 | 1.03 ± 0.21 |

SN Ia, lead times and ratios to the reference:

| strategy | Δt_disc 16% (days) | Δt_disc median (days) | Δt_disc 84% (days) | yield ratio, identified | yield ratio, before peak |
| --- | --- | --- | --- | --- | --- |
| `g1x/1 r1x/1 i1x/1 shared` | -0.0 ± 1.6 | 7.0 ± 1.4 | 11.4 ± 0.7 | 0.49 ± 0.07 | 0.47 ± 0.05 |
| `g1x/2 r1x/2 i1x/2 shared` | 0.9 ± 1.1 | 6.4 ± 0.9 | 10.4 ± 1.0 | 0.79 ± 0.06 | 0.80 ± 0.07 |
| `g1x/2 r1x/2 i1x/2 staggered` | -3.7 ± 3.0 | 6.6 ± 0.9 | 9.9 ± 1.1 | 0.83 ± 0.08 | 0.74 ± 0.03 |
| `g1x/3 r1x/3 i1x/3 shared` | 1.2 ± 1.4 | 5.4 ± 0.8 | 9.9 ± 1.5 | 1 (reference) | 1 (reference) |
| `g1x/3 r1x/3 i1x/3 staggered` | -3.2 ± 1.7 | 5.0 ± 1.2 | 9.9 ± 1.5 | 1.21 ± 0.15 | 1.02 ± 0.03 |
| `g1.15x/4 r1.15x/4 i1.15x/4 shared` | -3.1 ± 1.8 | 4.0 ± 0.9 | 8.1 ± 1.2 | 1.34 ± 0.11 | 1.13 ± 0.05 |
| `g1.15x/4 r1.15x/4 i1.15x/4 staggered` | -1.4 ± 1.8 | 4.4 ± 0.7 | 8.5 ± 1.1 | 1.24 ± 0.06 | 1.13 ± 0.02 |
| `g1.44x/5 r1.44x/5 i1.44x/5 shared` | -3.7 ± 1.1 | 3.0 ± 1.3 | 7.5 ± 0.7 | 1.42 ± 0.18 | 1.05 ± 0.05 |
| `g1.44x/5 r1.44x/5 i1.44x/5 staggered` | -2.5 ± 0.6 | 2.6 ± 0.5 | 6.9 ± 1.4 | 1.35 ± 0.11 | 1.11 ± 0.03 |
| `g2.01x/7 r2.01x/7 i2.01x/7 shared` | -8.9 ± 1.6 | -1.0 ± 1.4 | 4.1 ± 1.5 | 1.62 ± 0.23 | 0.73 ± 0.11 |
| `g2.01x/7 r2.01x/7 i2.01x/7 staggered` | -7.3 ± 1.5 | -2.0 ± 1.0 | 4.2 ± 1.6 | 1.70 ± 0.30 | 0.73 ± 0.10 |

All classes summed, rates and yields:

| strategy | exposure factor | area (deg²) | budget used | identified rate | ess | n_identified | yield per year | yield before peak per year |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| `g1x/1 r1x/1 i1x/1 shared` | 1.00 | 5,000 | 1.00 | 0.281 ± 0.055 | 26 | 1326 | 1.40 ± 0.28 | 0.75 ± 0.13 |
| `g1x/2 r1x/2 i1x/2 shared` | 1.00 | 10,000 | 1.00 | 0.224 ± 0.047 | 22 | 1200 | 2.24 ± 0.47 | 1.20 ± 0.24 |
| `g1x/2 r1x/2 i1x/2 staggered` | 1.00 | 10,000 | 1.00 | 0.225 ± 0.046 | 24 | 1192 | 2.25 ± 0.46 | 1.13 ± 0.22 |
| `g1x/3 r1x/3 i1x/3 shared` | 1.00 | 15,000 | 1.00 | 0.187 ± 0.044 | 18 | 1114 | 2.80 ± 0.66 | 1.52 ± 0.33 |
| `g1x/3 r1x/3 i1x/3 staggered` | 1.00 | 15,000 | 1.00 | 0.197 ± 0.043 | 21 | 1126 | 2.96 ± 0.65 | 1.54 ± 0.33 |
| `g1.15x/4 r1.15x/4 i1.15x/4 shared` | 1.15 | 17,400 | 1.00 | 0.192 ± 0.041 | 22 | 1112 | 3.34 ± 0.71 | 1.69 ± 0.37 |
| `g1.15x/4 r1.15x/4 i1.15x/4 staggered` | 1.15 | 17,400 | 1.00 | 0.187 ± 0.041 | 21 | 1098 | 3.25 ± 0.71 | 1.72 ± 0.38 |
| `g1.44x/5 r1.44x/5 i1.44x/5 shared` | 1.44 | 17,400 | 1.00 | 0.198 ± 0.039 | 26 | 1120 | 3.44 ± 0.68 | 1.60 ± 0.34 |
| `g1.44x/5 r1.44x/5 i1.44x/5 staggered` | 1.44 | 17,400 | 1.00 | 0.198 ± 0.041 | 23 | 1125 | 3.45 ± 0.72 | 1.69 ± 0.37 |
| `g2.01x/7 r2.01x/7 i2.01x/7 shared` | 2.01 | 17,400 | 1.00 | 0.245 ± 0.052 | 22 | 1144 | 4.26 ± 0.90 | 1.13 ± 0.27 |
| `g2.01x/7 r2.01x/7 i2.01x/7 staggered` | 2.01 | 17,400 | 1.00 | 0.239 ± 0.050 | 23 | 1131 | 4.16 ± 0.87 | 1.14 ± 0.22 |

All classes summed, lead times and ratios to the reference:

| strategy | Δt_disc 16% (days) | Δt_disc median (days) | Δt_disc 84% (days) | yield ratio, identified | yield ratio, before peak |
| --- | --- | --- | --- | --- | --- |
| `g1x/1 r1x/1 i1x/1 shared` | -3.9 ± 1.5 | 0.9 ± 2.4 | 10.4 ± 0.9 | 0.50 ± 0.06 | 0.49 ± 0.05 |
| `g1x/2 r1x/2 i1x/2 shared` | -4.0 ± 1.0 | 1.1 ± 2.7 | 8.9 ± 1.1 | 0.80 ± 0.07 | 0.79 ± 0.06 |
| `g1x/2 r1x/2 i1x/2 staggered` | -3.9 ± 1.7 | 0.1 ± 2.6 | 9.3 ± 0.7 | 0.80 ± 0.06 | 0.74 ± 0.03 |
| `g1x/3 r1x/3 i1x/3 shared` | -5.3 ± 1.5 | 2.0 ± 2.9 | 8.3 ± 1.2 | 1 (reference) | 1 (reference) |
| `g1x/3 r1x/3 i1x/3 staggered` | -3.9 ± 0.9 | 0.3 ± 2.7 | 8.0 ± 1.5 | 1.06 ± 0.11 | 1.02 ± 0.03 |
| `g1.15x/4 r1.15x/4 i1.15x/4 shared` | -7.0 ± 1.1 | 0.0 ± 3.2 | 6.9 ± 1.1 | 1.19 ± 0.11 | 1.12 ± 0.04 |
| `g1.15x/4 r1.15x/4 i1.15x/4 staggered` | -5.0 ± 0.6 | 1.0 ± 3.0 | 6.9 ± 1.0 | 1.16 ± 0.09 | 1.13 ± 0.02 |
| `g1.44x/5 r1.44x/5 i1.44x/5 shared` | -8.0 ± 1.8 | -0.9 ± 2.1 | 6.9 ± 1.0 | 1.23 ± 0.14 | 1.05 ± 0.04 |
| `g1.44x/5 r1.44x/5 i1.44x/5 staggered` | -8.0 ± 1.2 | -0.9 ± 2.7 | 5.8 ± 1.3 | 1.23 ± 0.11 | 1.11 ± 0.03 |
| `g2.01x/7 r2.01x/7 i2.01x/7 shared` | -11.7 ± 1.3 | -4.9 ± 1.8 | 2.6 ± 1.3 | 1.52 ± 0.19 | 0.75 ± 0.11 |
| `g2.01x/7 r2.01x/7 i2.01x/7 staggered` | -12.0 ± 1.6 | -3.9 ± 1.8 | 2.5 ± 1.6 | 1.48 ± 0.20 | 0.75 ± 0.10 |

Only differences larger than about two paired errors are described here; the paired errors rest
on the same effective sample of about 20 SN Ia systems, so they are themselves approximate. For SN
Ia at fixed telescope time, cadences of 1 and 2 nights (over 5,000 and 10,000 deg²) give fewer
identified supernovae than the reference, with yield ratios of 0.49 ± 0.07 and 0.79 ± 0.06, and
the same holds before peak (0.47 ± 0.05 and 0.80 ± 0.07). The longer cadences over the capped
area give more identified supernovae (1.34 ± 0.11 at 4 nights, 1.42 ± 0.18 at 5, 1.62 ± 0.23 at
7). Before peak the 4-night cadence gains about 13% (1.13 ± 0.05 shared, 1.13 ± 0.02 staggered)
and the 5-night cadence less (1.05 ± 0.05 shared, 1.11 ± 0.03 staggered), while the 7-night
cadence gives fewer (0.73 ± 0.11); the median lead time falls from 7.0 ± 1.4 days at 1 night to
-1.0 ± 1.4 days at 7 nights. Shared and staggered filters can be compared through a paired error
only at 3 nights, where the staggered strategy is the one compared with the reference:
1.21 ± 0.15 identified and 1.02 ± 0.03 before peak, both within two paired errors of 1, so this
pilot cannot tell them apart. The summed classes show the same pattern, with larger Monte Carlo
errors on the rates, and a median lead time within about two days of zero up to 5 nights (-0.9
to 2.0 days) and of about -4 to -5 days at 7.

## Sanity check against the literature

The yields of the reference strategy next to the ZTF yields quoted in the abstracts of Goldstein,
Nugent and Goobar 2019 (arXiv:1809.10147) and Sagués Carracedo et al. 2024 (arXiv:2406.00052).
The abstracts' numbers and selections are taken from `docs/pilot/literature-abstracts.md`, where
they were copied from arXiv on 10 December 2026; nothing here is added from memory. The two
papers use different selections from each other and from this project, so only the order of
magnitude is compared. Our reference strategy observes g, r and i every third night over
15,000 deg² with one exposure per visit, and identifies systems by the criterion above.

| source | selection | SN Ia per year | core collapse per year | total per year |
| --- | --- | --- | --- | --- |
| Goldstein et al. 2019 | pixel-level simulations including dust, observing strategy and several subtypes; discovery with the resolution-insensitive strategy of Goldstein et al. (2018); fiducial observing strategies | 1.22, plus 0.17 91T-like and 0.02 91bg-like | IIP 2.76, IIL 0.31, Ib/c 0.36, IIn at least 3.75 (sum, computed here: at least 7.18) | at least 8.60 |
| Sagués Carracedo et al. 2024 | simulated light curves over 5.33 years of the survey from the actual ZTF observation logs; identification with the magnification method | about 1.36 | about 3.08 | sum, computed here: about 4.44 |
| Sagués Carracedo et al. 2024, with m < 19 mag | the same, plus a spectroscopic-style cut at m < 19 mag | 0.17 | 0.32 | sum, computed here: 0.49 |
| this pilot, identified | the reference strategy and the identification above | 1.62 ± 0.34 | 1.18 ± 0.57: IIb 0.64, IIn 0.51, II 0.024, Ib, Ic and Ic-BL together 0.010 ± 0.003 | 2.80 ± 0.66 |
| this pilot, spectroscopic | the same, weighted by a follow-up efficiency of 50% at 19.5 mag | 0.49 ± 0.11 | 0.37 ± 0.26 | 0.86 ± 0.29 |

(Our core-collapse yields are the sums of the class yields in the table of effective sample sizes,
with their errors added in quadrature.)

- **SN Ia agrees in order of magnitude.** Our 1.62 ± 0.34 per year is 1.3 times the 1.22 of
  Goldstein et al. and 1.2 times the 1.36 of Sagués Carracedo et al.; our spectroscopic 0.49 ± 0.11
  is 2.9 times their 0.17 with m < 19 mag, a stricter cut than our efficiency of 50% at 19.5 mag.
- **The totals agree in order of magnitude**: 2.80 ± 0.66 against at least 8.60 (a factor of at
  least 3) and about 4.44 (a factor of 1.6).
- **The core-collapse classes do not agree, class by class.** Our total of 1.18 ± 0.57 per year is
  2.6 times lower than the 3.08 of Sagués Carracedo et al. and about 6 times lower than the at
  least 7.18 of Goldstein et al., so within an order of magnitude of both, but it is made up
  differently. Type II: 0.024 ± 0.015 per year against 2.76 + 0.31 = 3.07 for IIP and IIL in
  Goldstein et al., about 130 times lower, two orders of magnitude. Ib, Ic and Ic-BL together:
  0.010 ± 0.003 against 0.36 for Ib/c, about 36 times lower, more than an order of magnitude.
  IIn: 0.51 ± 0.30 against at least 3.75, at least 7 times lower. Half of our core-collapse total
  is type IIb (0.64 ± 0.48, from 1.8 effective systems), a class the abstract of Goldstein et al.
  does not list and whose rate here is a product of the luminosity tail described under "Known
  limitations". The pilot summary's cross-check suggests that the direct type II rate is low
  because the rare events that carry it have not been drawn yet (its marginalised bright rate is 8
  times its direct one), but even 8 times our type II yield would be more than an order of
  magnitude below Goldstein et al. This note adjusts nothing.
- The abstract of Sagués Carracedo et al. also notes that ZTF was expected to detect more than one
  lensed supernova per year and that only one was identified in its first four years.

**Magnifications.** Goldstein et al. give a median total magnification of 30 for ZTF's lensed
supernovae. In this pilot, the median total magnification (`mu_total`, the summed magnification
of the images) of the systems identified under the reference strategy, weighted by their
contribution to the identification rate, is 22.9 for SN Ia (16% to 84% range 11.9 to 32.4, 790
systems) and 22.9 for all classes together (7.4 to 47.7, 1,114 systems), the same order as
theirs. These were computed for this note by evaluating the reference strategy again with the
report's own random streams (the rates reproduce the table exactly) and reading `mu_total` from
the reduced tables; the script is `docs/pilot/analysis/identified_magnifications.py`.

## Figures

The six figures are in `docs/pilot/figures/`, written by `scripts/run_report.sh`. In every
figure an open symbol marks a point whose effective sample size (of the quantity drawn) is below 10,
so that its value and its error rest on a few systems. In these six figures every point of SN Ia
and of the summed classes has an effective sample of 12 or more, so every symbol is filled. The
note under each figure repeats the reference strategy's effective sample sizes for the class drawn.

- [`common_cadence.pdf`](figures/common_cadence.pdf) (all classes summed) and
  [`common_cadence_Ia.pdf`](figures/common_cadence_Ia.pdf) (SN Ia): against the common cadence,
  the rate per 1000 deg² at one exposure (top, slice `cadence_only`), the yield of the whole survey
  at fixed telescope time with each cadence's exposure factor and area (middle, slice `common`),
  and the median lead time with its error and the 16% to 84% range of the lead times (bottom);
  shared filters are drawn with circles and solid lines, staggered ones with squares and dashed
  lines, offset slightly sideways. The error bars are the Monte Carlo errors of each value, which
  are much larger than the paired errors of the differences between strategies given in the
  tables above.
- [`filter_importance.pdf`](figures/filter_importance.pdf) and
  [`filter_importance_Ia.pdf`](figures/filter_importance_Ia.pdf): one panel per filter, the
  before-peak yield relative to the reference against that filter's cadence, one line per number
  of exposures in that filter, the other two filters as in the reference (slice `one_filter`).
  The error bars are paired errors of the ratio: below 0.01 in the g panel, so hidden by the
  symbols, up to 0.06 in the i panel and up to 0.3 in the r panel; points are missing where a
  strategy would leave more than 5% of the telescope time unused.
- [`area_depth.pdf`](figures/area_depth.pdf) and [`area_depth_Ia.pdf`](figures/area_depth_Ia.pdf):
  the yield per year of the whole survey, identified (left) and identified before peak (right),
  against the number of exposures per visit at fixed telescope time, for cadences of 2 and 3
  nights, each point labelled with its area (slice `area_depth`). For SN Ia at 3 nights the yield
  falls from 1.62 ± 0.34 per year at one exposure over 15,000 deg² to 1.10 ± 0.17 at four
  exposures over 3,750 deg², a paired yield ratio of 0.68 ± 0.13.

## Known limitations

- **The pilot's rates are not converged.** The bright rates of the pilot summary
  (`docs/pilot/pilot-summary.md`) are usable for SN Ia only; for every core-collapse class one
  system carries more than a fifth of the bright rate, and three classes jump by many times their
  error as rounds are added. See its convergence tables and its section "Reading".
- **The core-collapse templates start and end abruptly.** Several begin at 30 to 50% of their
  peak brightness, so their rise is missing, and the lead times of core-collapse supernovae are
  somewhat too short.
- **Plateau type II templates peak late**, which makes "identified before peak" generous for them.
- **One Ic-BL template (SN 2006aj) rings near its peak** and is 0.14 mag brighter at its maximum
  than its calibration. It is also the template that carries the Ic-BL bright rate (see the item
  on the luminosity tail below).
- **Milky Way reddening is the SFD map unscaled** (the dust map of Schlegel, Finkbeiner and Davis),
  which gives about 16% more extinction than with the recalibration of Schlafly and Finkbeiner
  2011.
- **The absolute-magnitude cut is applied to the noisy observed magnitude**, so noise helps
  systems near the cut of -20.5 to pass it.
- **All systems are treated as unresolved**: the images of a system are summed into one light
  curve.
- **The core-collapse luminosity functions have an unbounded bright tail, and it carries the
  core-collapse bright rates, type IIb above all.** The systems that can be identified sit at
  source redshifts of about 0.6 to 1.7, where the g, r and i filters see the rest-frame
  ultraviolet, and they must be very bright. The core-collapse rates of bright systems are
  therefore carried by the bright end of each class's luminosity function, which the model builds
  from the templates' own spread plus a Gaussian scatter with no upper limit (a class r.m.s., root
  mean square, of 0.95 to 1.38 mag). The table below was computed for this note from the reduced
  tables' `template_index`, `mag_shift` and `host_av` columns. This analysis was done by the
  session's controller (the orchestrating model), separately from the implementation of this note;
  its scripts are in `docs/pilot/analysis/` (`lf_tail.py` for the table and the redshifts,
  `top_marg.py`, `iib_templates.py` and `template_lightcurves.py` for the statements that follow
  it). To redo the table: for each system, the peak absolute magnitude in the Bessell R band (Vega)
  after host dust is the peak of the template as sncosmo gives it (before the correction this
  project applies to two templates, which is already part of `mag_shift`) plus `mag_shift` plus the
  R-band extinction of its `host_av`, and each system is weighted by its contribution to the
  marginalised bright rate of the pilot summary (`weight` times its marginalised probability of
  being bright).

  | class | share of the marginalised bright rate from systems brighter than the class mean by more than 2 / 2.5 / 3 r.m.s. | median peak M_R of the contributing systems (class mean) | template with the largest share |
  | --- | --- | --- | --- |
  | II | 0.36 / 0.17 / 0.11 | -18.3 (-15.97) | SN 2013by, 0.26 |
  | IIb | 0.82 / 0.65 / 0.48 | -20.6 (-16.69) | SN 2011fu, 0.89 |
  | IIn | 0.01 / 0.00 / 0.00 | -18.9 (-17.90) | SN 2007pk, 0.44 |
  | Ib | 0.59 / 0.38 / 0.15 | -19.1 (-16.07) | SN 2005hg, 0.27 |
  | Ic | 0.31 / 0.09 / 0.07 | -18.2 (-16.75) | SN 2004aw, 0.43 |
  | Ic-BL | 0.07 / 0.01 / 0.00 | -18.1 (-16.79) | SN 2006aj, 0.96 |

  For II, IIb, Ib and Ic about a third or more of the marginalised bright rate comes from draws
  more than 2 r.m.s. brighter than the class mean. For IIb about half comes from beyond 3 r.m.s.;
  the median contributing system has a peak M_R of about -20.6, 2.8 r.m.s. brighter than the class
  mean of -16.69.

  Two classes rest on one template each: SN 2011fu for IIb (0.89 of the marginalised bright rate)
  and SN 2006aj for Ic-BL (0.96). Both are far brighter in the rest-frame near ultraviolet than the
  other templates of their class.
  - SN 2011fu: the template's brightest point is its first peak, two days before its phase zero,
    at about -18.5 mag in a rest-frame band from 5500 to 7000 Å and -18.6 mag (AB) from 2700 to
    3400 Å, before any class offset. As the model uses the templates (with the class offset of
    -0.19 mag and the template corrections), SN 2011fu reaches -18.7 mag (AB) from 2700 to 3400 Å
    and the other ten type IIb templates -13.2 to -16.4 mag. Its red band then dips and reaches a
    second, fainter maximum near day +18 (-18.0 mag), while the ultraviolet falls by more than 2 mag
    within 8 days. The template begins 4 days before phase zero about 4 mag below its first peak
    (-14.5 mag (AB) from 2700 to 3400 Å at its first phase) and rises to that peak within two days.
  - SN 2006aj: the template begins half a day before phase zero at about -20.1 mag (AB) from 2000
    to 2600 Å and -19.0 mag from 2700 to 3400 Å, reaches its ultraviolet maximum at about phase
    zero (-21.3 and -20.0 to -20.1 mag), and two days after phase zero is 3.5 and 1.4 mag fainter
    in those bands than at phase zero (all before any class offset), so the Ic-BL bright systems of
    the pilot summary are bright through a flash that lasts one to two rest-frame days.
    The bright rate of the pilot summary, an upper bound that uses only the peak magnitude,
    therefore overstates what can be identified for this class in particular: identification needs
    five detections spread over at least five days, which the report's rates do apply.

  The type IIb rate of this pilot (its marginalised bright rate in the pilot summary, 0.074 per
  1000 deg² per year, is as large as those of type II, 0.072, and IIn, 0.076, although its lensed
  rate is 6 times lower than that of type II) should therefore be read as a product of the
  unbounded Gaussian tail on one ultraviolet-bright template, not as a forecast. The Ib, II and Ic
  rates are sensitive to the same tail to a lesser degree. Whether to truncate the luminosity
  scatter (for example at 2 or 2.5 r.m.s.) or to use another form is a modelling decision for the
  project's author; this note changes nothing. The IIb shares themselves rest on few systems (the
  marginalised effective sample of IIb is about 7.5, and one system carries about a third (0.36) of
  the marginalised rate), so they are indicative. This is also why the cross-check of the pilot
  summary does not converge for IIb: with the magnification marginalised, what remains is the rare
  bright luminosity draw.

## Running this at production size

**Memory.** The report holds, for the whole run, every class's light curves as an array of kept
systems × longest light curve (nights) × 3 filters × 4 bytes, plus about 70 MB of temporaries per
thread at the default chunk of 500 systems. From this pilot's kept fractions and longest light
curves, a million systems per class would need:

| class | kept fraction | longest light curve (nights) | light curves for 10⁶ systems |
| --- | --- | --- | --- |
| Ia | 0.412 | 377 | 1.86 GB |
| II | 0.108 | 766 | 0.99 GB |
| IIb | 0.142 | 825 | 1.41 GB |
| IIn | 0.252 | 814 | 2.46 GB |
| Ib | 0.110 | 631 | 0.84 GB |
| Ic | 0.138 | 577 | 0.96 GB |
| Ic-BL | 0.157 | 815 | 1.53 GB |
| all | | | 10.0 GB |

That is about 10 GB for the light curves, plus about 1.1 GB of temporaries for 16 threads. In the
pilot the light curves took 0.16 GB and the report's peak memory was 1.67 GB, most of it the
threads' temporaries. The longest light curve of a larger sample can only be as long or longer,
and while a class is read its table is held as well (one class at a time), which this pilot does
not measure at that size.

**Time.** The report step took 142 seconds of wall-clock time with 16 threads (1,174
processor-seconds) for 89 strategies and 21,106 kept systems: 7.6 × 10⁻⁵ seconds of wall-clock
time, or 6.3 × 10⁻⁴ processor-seconds, per strategy and kept system. A million systems per class
gives 1.32 million kept systems at this pilot's kept fractions, so the four slices would take about
8,900 seconds (2.5 hours) with 16 threads, or about 20 processor-hours. The 16 threads kept on
average 8.3 processors busy, so more threads may not shorten this in proportion, and the time per
system grows with the longest light curve.

**The full grid** of 27,332 strategies would take about 307 times as long, about 2.7 × 10⁶
seconds (32 days) with 16 threads, or about 6,300 processor-hours. That is not feasible in one
process at that size, and the report cannot yet split the grid across jobs: it evaluates either
the named slices or the whole grid in one process.
