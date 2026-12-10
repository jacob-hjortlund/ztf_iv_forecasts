# Analysis scripts behind the pilot results note

`lf_tail.py`, `top_marg.py`, `iib_templates.py` and `template_lightcurves.py` are the analysis
scripts behind the luminosity-tail limitation of `docs/pilot/pilot-results.md`. The session's
controller (the orchestrating model) wrote them during the session, separately from the
implementation of the note. `identified_magnifications.py` backs the note's paragraph on the
magnifications of the identified systems and was written with the note. Each script's docstring
says what it prints, which statement it backs and how to run it (from the repository root, with
`PYTHONPATH=src`). They are not part of the package and have no tests.

`mu_bounded_paired.py`, `mu_bounded_own_bound.py`, `mu_bounded_high_mu_rate.py` and
`mu_bounded_margin_gain.py` back the
validation of the magnification-bounded sampling and the table of its estimated gains in the design
document's section "Amendments of 2026-12-10" (and in `docs/runbook.md`). The controller wrote them
on 10 December 2026; when they were committed their paths became arguments, and their output on the
complete data was checked unchanged with `cmp`. Run them from the repository root with
`PYTHONPATH=src`.

- `mu_bounded_paired.py` compares the magnification-bounded SN Ia run on the pilot's own seeds with
  the pilot, system by system: whether sources, lenses and caustic-mode draws repeat; failed and
  singly imaged rows, Monte Carlo over contour areas and `n_draws`; the bright rate against the
  pilot's magnification-marginalised estimate; the reference strategy's identified, before-peak and
  spectroscopic rates with their paired difference and the gain in effective sample; and where the
  variance of the identified rate sits. It reads `runs/pilot` (the SN Ia tables of the seeds the
  bounded run has, and every class's tables for the magnification pool) and `runs/mu_bounded_paired`
  (`Ia_seed1` to `Ia_seed8`):
  `PYTHONPATH=src python docs/pilot/analysis/mu_bounded_paired.py runs/pilot runs/mu_bounded_paired`.
- `mu_bounded_own_bound.py` tests the region weights directly: for each system the bounded run drew in
  a magnification region, the rate of multiply imaged positions at or above that system's own
  `mu_min`, which the bounded run samples exactly and the pilot (the same system, the whole caustic
  region) estimates from its rows with `mu_total >= mu_min`; the ratio bounded over pilot for all
  region systems and by range of `mu_min`. It reads the SN Ia tables of `runs/pilot` and
  `runs/mu_bounded_paired`:
  `PYTHONPATH=src python docs/pilot/analysis/mu_bounded_own_bound.py runs/pilot runs/mu_bounded_paired`.
- `mu_bounded_high_mu_rate.py` gives, for one class, the rate of multiply imaged systems above a total
  magnification of 30, 50, 100 and 300 in the bounded run and in the pilot, which estimate the same
  rate since every minimum magnification is at most 30 (the amendments quote 30, 50 and 100; above 300
  the pilot has a single system). It reads the class's tables in both
  directories:
  `PYTHONPATH=src python docs/pilot/analysis/mu_bounded_high_mu_rate.py Ia runs/pilot runs/mu_bounded_paired`.
- `mu_bounded_margin_gain.py` estimates from the pilot the gain in effective sample of bright systems
  per simulated system under bounded sampling, for several margins and floors (cap 30), with the
  pooled magnification distribution of all classes. It reads every class's tables in `runs/pilot`:
  `PYTHONPATH=src python docs/pilot/analysis/mu_bounded_margin_gain.py runs/pilot`.

`identified_magnifications.py` and `mu_bounded_paired.py` evaluate identification. They pin one
detection brighter than the absolute-magnitude cut (`Cuts(min_brighter_than_cut=1)`), the rule when
the numbers they back were quoted; the default of `identify.Cuts` is now three. Their output was
checked unchanged with `cmp` after the change.
