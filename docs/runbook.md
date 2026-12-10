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

- the setup: `sn_class`, `z_min`, `z_max`, `tilt_sigma`, `n_nights`, `rest_window`;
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
   `class_index` and `rest_window` between classes: in particular `num_samples`, `num_jobs`,
   `effective_batch_size`, `z_max`, `tilt_sigma`, the three commits, `dirty` (false) and
   `versions`. To list the keys whose values differ:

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

## 7. Post-process the results

Check the production directory first with the pilot summary of section 6, item 4 (with
`PYTHONPATH=$PWD/src` as in section 3), and read it as `docs/pilot/pilot-summary.md` is read
(its sections "How to read this" and "Reading"): the failure gate must
pass; in each class's convergence table the bright rate should no longer move by several times
its error from one row to the next; `top_share_bright` (the share of the bright rate carried by
one system) should be well below 0.2; and the direct and marginalised bright rates should agree,
with a small `marg_tail_share`. A class that fails these has rates that rest on a few systems.

Then run the report and its figures, from any directory:

```bash
bash scripts/run_report.sh <reduced dir> <output dir> [jobs, default 16]
```

`N_REALISATIONS=<n>` in the environment sets the realisations of each system's phase and noise
(default 4). The script writes `strategy_table.parquet` and `strategy_table.csv` (one row per
slice, strategy and class, and for the classes summed), `report_meta.json` (the arguments, the
files and seeds read per class, the reductions' commits and this repository's commit) and
`figures/`, the three figures for the classes summed and for SN Ia. The post-processing needs
numpy, pandas, pyarrow, matplotlib and astropy, but neither torch nor caustics. The report holds
every class's light curves for the whole run, about 10 GB for a million systems per class at the
pilot's kept fractions, plus about 70 MB per thread; at that size the four slices take about 2.5
hours with 16 threads (`docs/pilot/pilot-results.md`, "Running this at production size"). The full
grid of 27,332 strategies would take about 300 times as long and cannot yet be split across jobs.
