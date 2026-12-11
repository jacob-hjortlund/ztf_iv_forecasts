# Runbook: the production run on Sunrise

Everything between angle brackets is a placeholder to fill in. Anything about the cluster
(module names, paths, limits, network access) is a thing to check on Sunrise, not a fact
this document knows. Run all commands from the repository root on Sunrise.

One array task simulates one class with one seed (`$SLURM_ARRAY_TASK_ID`) on one 64-core
`cops` node and reduces it to `<class>_seed<seed>_reduced.parquet`.

## 1. Set up the environment

Create a conda or micromamba environment (the job scripts activate it with
`micromamba activate $ENV_NAME`; check that `micromamba` is available on the compute nodes,
or load it by a module if not). Install, from the pilot's commits:

- lightcurvelynx at commit `5609ec54` on `main` of `git@github.com:jacob-hjortlund/lightcurvelynx.git`
- caustics at commit `d3f063c` on branch `feat/adaptive_refactor` of `git@github.com:jacob-hjortlund/caustics.git`
- the packages this repository imports: numpy, scipy, pandas, pyarrow, nested-pandas,
  astropy, sncosmo, dustmaps, extinction, torch, cloudpickle, joblib; matplotlib for the
  post-processing; and pytest for the fast tests of section 3

```bash
git clone git@github.com:jacob-hjortlund/lightcurvelynx.git && git -C lightcurvelynx checkout 5609ec54
git clone git@github.com:jacob-hjortlund/caustics.git && git -C caustics checkout d3f063c
micromamba activate <env>
pip install -e ./lightcurvelynx -e ./caustics
```

Check that the cloning machine has access to those GitHub repositories (an SSH key on the
cluster, or clone elsewhere and copy). The package of this repository is not installed;
the job scripts use `PYTHONPATH=$REPO_DIR/src`.

The metadata file of each run, `<class>_seed<seed>_meta.json`, is written last, once the
simulation has succeeded. It records what regenerates the run and the code that ran it:

- the setup: `sn_class`, `z_min`, `z_max`, `tilt_sigma`, `n_nights`, `rest_window`; `lf_model`,
  the luminosity-function model of the core-collapse classes (`vincenzi21` or `goldstein19`,
  section 5); `sampling`, how the source positions were drawn (`caustic` or `mu_bounded`, section 5),
  and for a magnification-bounded run the bound it used: `mu_cap`, `mu_margin_mag`, `mu_floor`, the
  absolute-magnitude cut `m_cut` and the deepest stacked depth per filter `deepest_depth`;
- the Milky Way reddening: `sfd_recalibration`, the factor (0.86, Schlafly & Finkbeiner 2011) by
  which the simulation multiplies the SFD map's E(B-V) before applying it with the Fitzpatrick (1999)
  law at R_V = 3.1. The reduced column `ebv_mw` holds the recalibrated value, and the reduced table's
  schema metadata records the factor too. Runs made before the recalibration (their metadata has no
  `sfd_recalibration`) applied the raw map value, and a table without the key counts as 1.0; the
  report and the pilot summary refuse a class whose tables mix 1.0 and 0.86 (section 7), so such runs
  cannot be pooled with later ones (`runs/pilot` predates the recalibration). The two tables of the
  validation run in `runs/mu_bounded_check` were reduced again after the key was added, and record
  0.86;
- the draws: `num_samples`, `seed`, `batch_size`, `num_jobs` and `effective_batch_size`
  (lightcurvelynx simulates `min(batch_size, ceil(num_samples / num_jobs))` systems per batch,
  with one seed per batch, so the draws of a seed depend on the number of workers), and
  `class_index` and `rng_scheme` (the run's generator is
  `numpy.random.default_rng([seed, SN_CLASSES.index(sn_class)])`);
- the code: `commit` (the HEAD of this repository) and `dirty` (whether it had modified tracked
  files); `lightcurvelynx_commit` and `caustics_commit` (`git rev-parse HEAD` in each package's
  source directory, `null` when that is not a git checkout); `lightcurvelynx_version` and
  `caustics_version` (each package's `__version__`, which for an editable install is fixed when
  the package is installed and can lag behind the checkout); and `versions`, the `__version__`
  of numpy, scipy, astropy, sncosmo and torch.

The metadata does not record whether the library checkouts have modified tracked files, so
check that, and their commits, before submitting:

```bash
git -C lightcurvelynx rev-parse --short HEAD    # expect 5609ec54
git -C caustics rev-parse --short HEAD          # expect d3f063c
git -C lightcurvelynx status --short            # no modified tracked files
git -C caustics status --short
```

## 2. Stage the data

Compute nodes may have no network, so fetch everything a job loads on a login node (or
elsewhere, then copy) before submitting. Check where sncosmo caches data on Sunrise
(`SNCOSMO_DATA_DIR`, default `~/.astropy/cache/sncosmo`) and make sure the compute nodes can
read it.

1. sncosmo data: the `salt3` model, the three ZTF bandpasses, and for each core-collapse class
   its `v19-*-corr` templates (65 in all) and the Vega spectrum its calibration needs.
   `calibrate_class` loads a class's templates and the Vega spectrum. On a node with network:

   ```bash
   PYTHONPATH=$PWD/src python - <<'PY'
   import sncosmo
   from ztf_iv_forecasts.conditions import CC_CLASSES
   from ztf_iv_forecasts.sources_cc import calibrate_class, templates_for_class

   sncosmo.get_source("salt3")
   for band in ("ztfg", "ztfr", "ztfi"):
       sncosmo.get_bandpass(band)
   for sn_class in CC_CLASSES:
       calibrate_class(sn_class)          # loads the class's templates and the Vega spectrum
       print(sn_class, len(templates_for_class(sn_class)), "templates")
   print("loaded salt3, ztfg, ztfr, ztfi and the Vega spectrum")
   PY
   ```

   It prints the number of templates per class (22, 11, 6, 13, 7 and 6 for II, IIb, IIn, Ib,
   Ic and Ic-BL), then the last line.
2. SFD dust maps: put `SFD_dust_4096_ngp.fits` and `SFD_dust_4096_sgp.fits` in
   `<dustmaps>/sfd/` and export `ZTF_IV_DUSTMAPS_DIR=<dustmaps>`. The code never
   downloads them. Export it in your shell before `sbatch` (the scripts use `--export=ALL`,
   so it is passed through). The simulation job script stops at the start if the variable is
   unset or either map is missing.

## 3. Test two systems interactively

On a login or interactive node (check the site's rules for what may run on a login node):

```bash
export ZTF_IV_DUSTMAPS_DIR=<dustmaps>
export PYTHONPATH=$PWD/src CASKADE_BACKEND=torch OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1
micromamba activate <env>
python -m pytest -m "not slow" -q
python -u -m ztf_iv_forecasts.simulate --sn-class Ia --num-samples 2 --seed 999 --out <scratch>/ztf_iv/test --overwrite
python -u -m ztf_iv_forecasts.reduce --run-dir <scratch>/ztf_iv/test --sn-class Ia --seed 999
ls <scratch>/ztf_iv/test
```

Run the fast tests once, as above (under a minute): they pin the template counts and the
calibration, which depend on the installed sncosmo. Expect `Ia_seed999_meta.json` and
`Ia_seed999_reduced.parquet`. Repeat for one core-collapse class (e.g. `II`) to exercise the
templates. Remove the test directory afterwards. If this fails on missing data, step 2 is
incomplete; also try it from a compute node (`srun -p cops --pty bash`) to find out whether
the nodes can see the staged data.

## 4. Choose NUM_SAMPLES and the array size

Read `docs/pilot/pilot-summary.md` (from the pilot on the workstation). Its section "Time and
size" gives the seconds per run and the core-seconds per system for the pilot's systems and job
count, and its first table and its convergence tables give `ess_bright` per class: the effective
sample size of the kept systems that, in some filter, peak brighter than the deepest stacked
depth and at `peak_mag - distmod(z_lens) < -20.5`.
It is an upper bound on what the deepest strategy could identify; `ess_kept` overstates that
several times over, so size the run from `ess_bright`.

- Time per system per core: `seconds * pilot_jobs / pilot_systems` (the pilot used 16 jobs
  by default; use the value printed in the summary). A node with 64 workers takes about
  `NUM_SAMPLES * time_per_system_per_core / 64` seconds. Pick `NUM_SAMPLES` so that this is
  well under the 48-hour limit (aim for 24 hours or less, to leave room for slow batches),
  and remember the reduction time on top.
- With the `ess_bright` per system from the pilot (`ess_bright / n`), the formula
  `array_size = ceil(target_ess_bright / (ess_bright_per_system * NUM_SAMPLES))` holds only for
  a class whose `ess_bright` has grown in proportion to the number simulated in the summary's
  convergence table (in the overnight pilot that is SN Ia only, about 3 per 1,000 systems). For
  a class where a single system carries a large share (`top_share_bright` above about 0.2) the
  effective sample grows more slowly, and the formula gives a lower limit on the size; the
  summary's section "Reading" ("What this means for the size of a production run") says what the
  pilot found and what it recommends before a production run. The target is the precision the
  analysis needs; decide it before submitting.
- Check the partition's limits on array size and on simultaneous exclusive nodes (`scontrol
  show partition cops`, `sacctmgr show qos`); use `--array=1-50%10` to cap how many tasks
  run at once.

## 5. Submit, monitor, resubmit

Create the log directory once (`#SBATCH -o` writes to `logs/` under the submit directory):

```bash
mkdir -p logs
```

Submit one array per class (`Ia II IIb IIn Ib Ic Ic-BL`). The seed of a task is its array
index, and the same indices may be used for every class: the random stream depends on the class
as well as the seed (section 1), so the classes draw different systems. Changing the number of
CPUs per task (or `BATCH_SIZE`) changes the draws of a seed, since it changes the number of
systems per batch (`effective_batch_size`, section 1). Files are named `<class>_seed<seed>`, so
all classes can share one `OUT_DIR`.

Submit a single task first, with the real `NUM_SAMPLES`, and when it has finished read its
`MaxRSS` and elapsed time and check them against the node and the 48-hour limit:

```bash
export ZTF_IV_DUSTMAPS_DIR=<dustmaps>
sbatch --array=1 \
    --export=ALL,SN_CLASS=Ia,NUM_SAMPLES=<n>,OUT_DIR=<scratch>/ztf_iv/runs,REPO_DIR=$PWD,ENV_NAME=<env> \
    scripts/sunrise_simulate.sbatch
sacct -j <jobid> --format=JobID,State,Elapsed,MaxRSS
```

Memory: on the workstation, 16 workers at 125 systems per batch used about 1 to 1.4 GB each. A
worker's memory grows with the number of systems per batch, which is
`min(batch size, ceil(NUM_SAMPLES / workers))` with a default batch size of 1000, and the 64
workers of a node add up. A smaller batch size lowers the memory (`BATCH_SIZE=<n>` in
`--export`, optional, passed as `--batch-size`), and so do fewer CPUs per task
(`sbatch --cpus-per-task=<n> ...`, the script uses what it is given as the number of workers).
The script asks for the whole node (`--exclusive`) but sets no memory request; if the site
applies a default memory per CPU even with `--exclusive`, add `--mem=<size>` to `sbatch`.

Only then submit the rest, and the other classes:

```bash
sbatch --array=2-50 \
    --export=ALL,SN_CLASS=Ia,NUM_SAMPLES=<n>,OUT_DIR=<scratch>/ztf_iv/runs,REPO_DIR=$PWD,ENV_NAME=<env> \
    scripts/sunrise_simulate.sbatch
```

Repeat with `--array=1-50` and `SN_CLASS=II` and so on. A missing variable or dust map stops
the task at the start with a message naming it.

Three optional variables choose what is simulated; unset, each leaves its default (the
`goldstein19` model, and the magnification-bounded sampling with a margin of 0.5 mag). With
`LF_MODEL=vincenzi21` and `MU_BOUNDED=0` (the caustic sampling) a seed draws what it drew before the
variables existed, apart from the Milky Way reddening, which was recalibrated in the same change
(section 1): a seed's E(B-V) values are now 0.86 times those of an earlier run.

- `LF_MODEL=<name>` passes `--lf-model`: the luminosity-function model of the core-collapse classes.
  `vincenzi21` calibrates each class to the Li et al. 2011 functions in Bessell R after host dust, as
  Vincenzi et al. 2021 do (design, section 5.5). `goldstein19` (the default) draws each class's peak
  Bessell B (Vega) absolute magnitude before host dust from the Gaussian functions of Goldstein et
  al. 2019, Table 1 (II from IIP and IIL, mixed with the Li et al. 2011 shares; IIn from IIn; IIb, Ib,
  Ic and Ic-BL from Ib/c), scales the drawn template so that its own B-band peak equals it, and
  applies the host dust on top. SN Ia ignores it (but records it). An unknown name stops the task
  before anything is deleted.
- `MU_BOUNDED` chooses the sampling of source positions. Unset or `1` (passed as `--mu-bounded`):
  the magnification-bounded sampling, the default (design, "Amendments of 2026-12-10"). Each system's
  lens node draws the source where the total magnification is at least `mu_min`, set from the
  supernova's unlensed peak magnitudes and the lens redshift so that no system the deepest strategy
  could identify is left out (with a margin of 0.5 mag by default, capped at 30), and weights it by
  the Monte Carlo area of that region; a system whose `mu_min` would be below 3 is drawn inside the
  caustics as usual. `0` (passed as `--no-mu-bounded`): the caustic sampling, every source position
  drawn inside the caustics. Any other value stops the task at the start.
- `MU_MARGIN_MAG=<mag>` passes `--mu-margin-mag`, the margin of the bound, unless `MU_BOUNDED=0` (then
  the script ignores the variable with a warning, and the command line refuses the option with
  `--no-mu-bounded`). See "The margin of the bound" below.

For example, a core-collapse array with the caustic sampling and the Vincenzi et al. calibration,
neither of which is a default:

```bash
sbatch --array=1-50 \
    --export=ALL,SN_CLASS=IIn,NUM_SAMPLES=<n>,OUT_DIR=<scratch>/ztf_iv/runs,REPO_DIR=$PWD,ENV_NAME=<env>,LF_MODEL=vincenzi21,MU_BOUNDED=0 \
    scripts/sunrise_simulate.sbatch
```

Keep each class's settings the same over all its seeds: the report and the pilot summary refuse a
class whose reduced tables mix two luminosity-function models or two sampling modes (section 7).
Different classes may use different settings.

**The magnification-bounded sampling, the default, and when to use the caustic one.** The systems a
survey can identify are rare, highly magnified ones: in the caustic sampling only 4.7% of the pilot's
draws had a total magnification above 10, so a few drawn systems carry most of each rate
(`docs/pilot/pilot-summary.md`, "Reading"). The bounded sampling spends the draws on those positions
instead, and is the default, for runs whose purpose is the identified rates of the report. What it
gives up: the sample holds no source positions of low magnification, so the rates of all lensed and
of all kept systems, their effective sample sizes, the tilted-versus-plain comparison and the
magnification-marginalised cross-check of the pilot summary are not defined for it (the summary
writes them as `n/a`). The bright rate, its effective sample size, the largest share and the
convergence tables stay. A run that needs those quantities uses the caustic sampling
(`--no-mu-bounded`, `MU_BOUNDED=0` in the job script), which gives them. A bounded sample is valid
only for what it was bounded for: the report refuses a cut on the absolute magnitude fainter than the
bound's `m_cut`, a brightening `--class-mag-shift` that leaves less than 0.5 mag of the bound's
margin, and a deepest stacked depth deeper, in some filter, than the one the bound was drawn for
(which would happen to old tables if `DEPTH_5SIGMA` or `MAX_EXPOSURES` were changed). Each system's
`mu_min`, the area its weight used and the area of the traced region are in the reduced table
(`mu_min`, `area_arcsec2`, `area_contour_arcsec2`, `n_draws`). In a magnification region the lens node
can also draw a singly imaged position: that row stays in the table with its weight and
`num_images = 1`, but it is never kept, so it enters no rate. A system for which the node finds no
source, or whose region cannot be built, is a failed system as before and counts against the failure
gate. A solved system of a magnification region without a finite, positive Monte Carlo area stops the
reduction with an error naming it, rather than get a weight of 0 (the lens node always gives one, so
this would mean a change in lightcurvelynx or caustics).

**The margin of the bound.** A system's minimum magnification is `mu_min = min(30, mu_need / 10 **
(0.4 * margin))`, where `mu_need` is the magnification at which it could just be bright enough for the
deepest strategy and the absolute-magnitude cut; below 3 the system is drawn in caustic mode. The
margin is 0.5 mag, the smallest allowed (`conditions.MIN_MARGIN_MAG`), unless `MU_MARGIN_MAG`
(`--mu-margin-mag`) sets another; it must be finite and at least 0.5 mag, or the run stops before
anything is deleted. The run's
metadata and the reduced tables record it (`mu_margin_mag`). In the pilot the noise needed about
0.2 mag of it (no identified SN Ia had a total magnification below 0.83 of its needed one); the rest
buys room for a brightening `--class-mag-shift` in the report, which checks a shift against the
smallest margin a class's tables record: a margin m allows shifts down to -(m - 0.5) mag. With the
default margin the report therefore accepts no brightening shift on a bounded sample; a run that needs
room for one must choose a larger margin. A class's
tables may mix margins (each is an unbiased sample of the identifiable systems). A smaller margin draws
more systems in a region and spends more of each region's draws where the system is bright. The gain
in effective sample of bright systems per simulated system, against the unbounded sampling, estimated
from the pilot (bright systems, the `vincenzi21` functions, the pooled magnification distribution of
all classes; floor 3, cap 30; `docs/pilot/analysis/mu_bounded_margin_gain.py`):

| class | 1.5 mag | 1.0 | 0.75 | 0.5 |
|---|---|---|---|---|
| Ia | 3.6 | 8.3 | 13.5 | 21.2 |
| II | 16.2 | 35.1 | 48.7 | 65.8 |
| IIb | 1.8 | 2.1 | 2.3 | 2.3 |
| IIn | 7.4 | 23.1 | 35.2 | 51.0 |
| Ib | 10.6 | 18.3 | 20.7 | 22.5 |
| Ic | 16.9 | 54.8 | 73.2 | 93.3 |
| Ic-BL | 4.4 | 10.7 | 15.6 | 25.1 |

The default of 0.5 mag is the author's choice, between sample size and room for brightening shifts.
On the pilot's own SN Ia seeds (16,000 systems) the bounded sampling at a margin of 1.5 mag reproduced the
pilot's rates within their errors and grew the effective sample 3.0 times for the bright rate and 1.5
times for the identified rate (design, "Amendments of 2026-12-10", "The paired validation").

Monitor:

```bash
squeue -u $USER                      # pending and running tasks
sacct -j <jobid> --format=JobID,State,Elapsed,ExitCode,MaxRSS
tail -n 5 logs/ztf_iv_sim_<jobid>_<task>.log
ls <scratch>/ztf_iv/runs/*_reduced.parquet | wc -l   # finished tasks
```

Resubmit failed tasks (find them with `sacct -j <jobid> --state=FAILED,TIMEOUT,CANCELLED,OUT_OF_MEMORY`).
A task that died while simulating leaves partial output, and the simulate command refuses to
run over existing output for that class and seed unless it is given `--overwrite`. Resubmit
the failed seeds with the optional `OVERWRITE=1` variable, which makes the script pass
`--overwrite` (it removes exactly that class and seed's old files and nothing else):

```bash
sbatch --array=3,7 \
    --export=ALL,SN_CLASS=Ia,NUM_SAMPLES=<n>,OUT_DIR=<scratch>/ztf_iv/runs,REPO_DIR=$PWD,ENV_NAME=<env>,OVERWRITE=1 \
    scripts/sunrise_simulate.sbatch
```

A task that simulated and died in the reduction needs no resimulation: reduce only that run.

```bash
sbatch --array=3,7 \
    --export=ALL,SN_CLASS=Ia,OUT_DIR=<scratch>/ztf_iv/runs,REPO_DIR=$PWD,ENV_NAME=<env> \
    scripts/sunrise_reduce.sbatch
```

The reduction checks that the parts hold the run's `num_samples` systems before it writes the
table or deletes any part: if a part is missing it stops with an error, and that seed must be
simulated again (`OVERWRITE=1`). A task killed while deleting the parts is found already
reduced when resubmitted, and its leftover parts are removed.

A task whose reduction exited with status 3 (its failed systems carry more than 1% of the
summed `weight_sis`; see section 6) must not simply be resubmitted: a run is deterministic, so
the same class, seed and number of CPUs fail the same systems again. Its table is written and
its parts are deleted. Find the cause first, in the task's log: the reduction's line
`<class>_seed<seed>: <k> of <n> systems failed, carrying <share> of the summed weight_sis`, and
the simulation's message for each failed system,
`Lens system <i> failed and is flagged: <type>: <message>`.

## 6. Collect the results

The reduced files are `<OUT_DIR>/<class>_seed<seed>_reduced.parquet`, with the run's
`<class>_seed<seed>_meta.json` beside them. Bring both home for post-processing, for example:

```bash
rsync -av --include='*_reduced.parquet' --include='*_meta.json' --exclude='*' \
    <login-host>:<scratch>/ztf_iv/runs/ runs/sunrise/
```

A production table is trustworthy when all of these hold:

1. Every task is `COMPLETED` in `sacct -j <jobid> --format=JobID,State,ExitCode`. A reduction
   whose failed systems carry more than 1% of the summed `weight_sis` exits with status 3, after
   writing its table and deleting the parts, so its task shows `FAILED` with exit code 3; its log
   gives the number of failed systems and their share.
2. There is one `<class>_seed<seed>_reduced.parquet` per class and seed, with no
   `.partial` sibling (a reduction that did not finish). The reduction writes the table only
   when it holds the run's `num_samples` rows.
3. Every `_meta.json` records the same values, apart from `seed`, and `sn_class`,
   `class_index` and `rest_window` between classes (and `lf_model`, `sampling` and the bound's keys
   between classes simulated with different settings): in particular `num_samples`, `num_jobs`,
   `effective_batch_size`, `z_max`, `tilt_sigma`, `sfd_recalibration`, the three commits, `dirty`
   (false) and `versions`. To list the keys whose values differ:

   ```bash
   python - <<'PY'
   import json, pathlib
   metas = [json.loads(p.read_text()) for p in sorted(pathlib.Path("<runs>").glob("*_meta.json"))]
   if not metas:
       raise SystemExit("no *_meta.json file in <runs>")
   for key in sorted({key for m in metas for key in m}):
       values = {json.dumps(m.get(key), sort_keys=True) for m in metas}
       if len(values) > 1:
           print(key, sorted(values)[:5])
   PY
   ```
4. The pilot summary, run on the production directory, is the overall check (sample sizes,
   failed shares, effective sample sizes, rates and the failure gate):

   ```bash
   python -m ztf_iv_forecasts.pilot_report --run-dir <runs> --out <file>
   ```

   It states the luminosity-function model, the sampling mode and the reddening factor of each class,
   as the reduced tables record them (a table that records none counts as `vincenzi21`, `caustic` and
   1.0), and stops with an error if a class's tables mix two values of any of them.

## 7. Post-process the results

Check the production directory first with the pilot summary of section 6, item 4 (with
`PYTHONPATH=$PWD/src` as in section 3), and read it as `docs/pilot/pilot-summary.md` is read
(its sections "How to read this" and "Reading"): the failure gate must
pass; in each class's convergence table the bright rate should no longer move by several times
its error from one row to the next; `top_share_bright` (the share of the bright rate carried by
one system) should be well below 0.2; and the direct and marginalised bright rates should agree,
with a small `marg_tail_share`. A class that fails these has rates that rest on a few systems. For a
magnification-bounded class the marginalised rate is not available, so only the first three checks
apply.

Then run the report and its figures, from any directory:

```bash
bash scripts/run_report.sh <reduced dir> <output dir> [jobs, default 16]
```

`N_REALISATIONS=<n>` in the environment sets the realisations of each system's phase and noise
(default 4). Before it loads anything the report checks the run settings that the reduced tables
record: it stops with an error for a class whose tables mix two luminosity-function models, two
sampling modes or two reddening factors (a table that records none counts as `vincenzi21`, `caustic`
and 1.0), and for a magnification-bounded class whose bound does not cover the evaluation (an
absolute-magnitude cut fainter than the bound's `m_cut`, a brightening `--class-mag-shift` that leaves
less than 0.5 mag of the smallest margin the class's tables record, which it logs as it logs the
reduction's faint margin, a
current deepest depth deeper than the bound's in some filter, or a table that lacks the record of its
bound, or a `--min-brighter-than-cut` of 0). The cuts it checks and records are the cuts it applies.
`MIN_BRIGHTER_THAN_CUT=<n>` in the environment passes `--min-brighter-than-cut <n>`: the number of
detections brighter than the absolute-magnitude cut that an identification needs, 3 by default (the
default of `identify.Cuts`); 1 is the rule before the setting existed, and 0 switches the magnitude
requirement off. Every identified rate quoted in the documents of 9 and 10 December 2026, the pilot
results and both validation paragraphs of the design's amendments included, was computed with one
detection brighter than the cut, the value 1 (`docs/pilot/pilot-results.md` says how to reproduce
them). A report records the value under `cuts` in `report_meta.json`; a report without the key used 1.
The script writes
`strategy_table.parquet` and `strategy_table.csv` (one row per
slice, strategy and class, and for the classes summed), `report_meta.json` (the arguments, the
files and seeds read per class, the reductions' commits, each class's `run_settings`, the bounds of
the bounded classes and their checks, and this repository's commit) and
`figures/`, for the classes summed and for SN Ia: the three figures (`common_cadence.pdf`,
`filter_importance.pdf` and `area_depth.pdf`, with `_Ia` before `.pdf` for SN Ia; the two panels of
`area_depth` share one y axis) and the spectroscopic set of the same three (`common_cadence_spec.pdf`,
`filter_importance_spec.pdf` and `area_depth_spec.pdf`, and `common_cadence_spec_Ia.pdf` and so on),
in which every rate, yield and ratio includes the efficiency of spectroscopic follow-up,
1 / (1 + exp(4.5 (m − 19.5))) at the observed peak magnitude m, and the lead times are those of the
same sample. The table's columns are listed in the docstring of `report.py`. Besides the
identification, spectroscopic and before-peak rates, their yields, the lead-time quantiles and the
ratios `rate_rel` and `rate_before_peak_rel` to the reference strategy, it has the spectroscopic
before-peak rate `rate_spec_before_peak` (each system identified before peak weighted by its
efficiency) with its error, `ess_spec_before_peak` and `yield_spec_before_peak_per_year`, the
lead-time quantiles of the spectroscopic sample `dt_spec_q16`, `dt_spec_q50` and `dt_spec_q84` with
their errors, and the ratios `rate_spec_rel` and `rate_spec_before_peak_rel` with their paired
errors. These come after all the other columns, which keep their names, their places and, for the
same reduced tables and options, their values, so a new table can be compared column by column with
one written before them. From a table written before them the figures command writes the three
figures only, and prints a line saying that the table predates the spectroscopic columns. The
post-processing needs
numpy, pandas, pyarrow, matplotlib and astropy, but neither torch nor caustics. The report holds
every class's light curves for the whole run, about 10 GB for a million systems per class at the
pilot's kept fractions, plus about 70 MB per thread; at that size the four slices take about 2.5
hours with 16 threads (`docs/pilot/pilot-results.md`, "Running this at production size"). The full
grid of 27,332 strategies would take about 300 times as long and cannot yet be split across jobs.
