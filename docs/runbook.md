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
  astropy, sncosmo, dustmaps, extinction, torch, cloudpickle, joblib; and matplotlib for the
  post-processing

```bash
git clone git@github.com:jacob-hjortlund/lightcurvelynx.git && git -C lightcurvelynx checkout 5609ec54
git clone git@github.com:jacob-hjortlund/caustics.git && git -C caustics checkout d3f063c
micromamba activate <env>
pip install -e ./lightcurvelynx -e ./caustics
```

Check that the cloning machine has access to those GitHub repositories (an SSH key on the
cluster, or clone elsewhere and copy). The package of this repository is not installed;
the job scripts use `PYTHONPATH=$REPO_DIR/src`.

The two commits are the ones the simulation records in every run's metadata file,
`<class>_seed<seed>_meta.json` (keys `lightcurvelynx_version`, `caustics_version`, `commit`).
The versions listed above are the ones the pilot ran against; confirm against
`runs/pilot/Ia_seed1_meta.json` on the workstation, and compare with the first
`*_meta.json` the cluster produces.

## 2. Stage the data

Compute nodes may have no network, so fetch everything on a login node (or elsewhere, then
copy) before submitting. Check where sncosmo caches data on Sunrise (`SNCOSMO_DATA_DIR`,
default `~/.astropy/cache/sncosmo`) and make sure the compute nodes can read it.

1. sncosmo sources: `salt3` and every `v19-*-corr` template (65 are used;
   `ztf_iv_forecasts.sources_cc.templates_for_class` lists them per class). Loading each once
   downloads it:

   ```bash
   PYTHONPATH=$PWD/src python - <<'PY'
   import sncosmo
   from ztf_iv_forecasts.sources_cc import templates_for_class
   from ztf_iv_forecasts.simulate import SN_CLASSES
   sncosmo.get_source("salt3")
   names = {n for c in SN_CLASSES if c != "Ia" for n in templates_for_class(c)}
   for n in sorted(names):
       sncosmo.get_source(n)
   print(len(names), "templates")
   PY
   ```

   The goal is only that each source has been loaded once; if the script fails, read
   `sources_cc.py` for the right call.
2. ZTF passbands: `sncosmo.get_bandpass(b)` for `b` in `ztfg`, `ztfr`, `ztfi`.
3. SFD dust maps: put `SFD_dust_4096_ngp.fits` and `SFD_dust_4096_sgp.fits` in
   `<dustmaps>/sfd/` and export `ZTF_IV_DUSTMAPS_DIR=<dustmaps>`. The code never
   downloads them. Export it in your shell before `sbatch` (the scripts use `--export=ALL`,
   so it is passed through).

## 3. Test two systems interactively

On a login or interactive node (check the site's rules for what may run on a login node):

```bash
export ZTF_IV_DUSTMAPS_DIR=<dustmaps>
export PYTHONPATH=$PWD/src CASKADE_BACKEND=torch OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
micromamba activate <env>
python -u -m ztf_iv_forecasts.simulate --sn-class Ia --num-samples 2 --seed 999 --out <scratch>/ztf_iv/test --overwrite
python -u -m ztf_iv_forecasts.reduce --run-dir <scratch>/ztf_iv/test --sn-class Ia --seed 999
ls <scratch>/ztf_iv/test
```

Expect `Ia_seed999_meta.json` and `Ia_seed999_reduced.parquet`. Repeat for one core-collapse
class (e.g. `II`) to exercise the templates. Remove the test directory afterwards. If this
fails on missing data, step 2 is incomplete; also try it from a compute node
(`srun -p cops --pty bash`) to find out whether the nodes can see the staged data.

## 4. Choose NUM_SAMPLES and the array size

Read `docs/pilot/pilot-summary.md` (from the pilot on the workstation). Its last section
gives the wall-clock seconds per class for the pilot's systems and job count, and its table
gives `ess_kept` per class.

- Time per system per core: `seconds * pilot_jobs / pilot_systems` (the pilot used 16 jobs
  by default; use the value printed in the summary). A node with 64 workers takes about
  `NUM_SAMPLES * time_per_system_per_core / 64` seconds. Pick `NUM_SAMPLES` so that this is
  well under the 48-hour limit (aim for 24 hours or less, to leave room for slow batches),
  and remember the reduction time on top.
- The effective sample size adds across seeds roughly in proportion to the number of
  systems. Take the `ess_kept` per system from the pilot (`ess_kept / n`), then
  `array_size = ceil(target_ess_kept / (ess_kept_per_system * NUM_SAMPLES))`.
  Classes with a low `ess_kept` need more tasks. The target is the precision the analysis
  needs; decide it before submitting.
- Check the partition's limits on array size and on simultaneous exclusive nodes (`scontrol
  show partition cops`, `sacctmgr show qos`); use `--array=1-50%10` to cap how many tasks
  run at once.

## 5. Submit, monitor, resubmit

Create the log directory once (`#SBATCH -o` writes to `logs/` under the submit directory):

```bash
mkdir -p logs
```

One array per class (`Ia II IIb IIn Ib Ic Ic-BL`); the seed of each task is its array index,
so give each class distinct output only through the class name (files are named
`<class>_seed<seed>`). All classes can share one `OUT_DIR`:

```bash
export ZTF_IV_DUSTMAPS_DIR=<dustmaps>
sbatch --array=1-50 \
    --export=ALL,SN_CLASS=Ia,NUM_SAMPLES=<n>,OUT_DIR=<scratch>/ztf_iv/runs,REPO_DIR=$PWD,ENV_NAME=<env> \
    scripts/sunrise_simulate.sbatch
```

Repeat with `SN_CLASS=II` and so on. A missing variable stops the task at the start with a
message naming it.

Monitor:

```bash
squeue -u $USER                      # pending and running tasks
sacct -j <jobid> --format=JobID,State,Elapsed,ExitCode,MaxRSS
tail -n 5 logs/ztf_iv_sim_<jobid>_<task>.log
ls <scratch>/ztf_iv/runs/*_reduced.parquet | wc -l   # finished tasks
```

Resubmit failed tasks (find them with `sacct -j <jobid> --state=FAILED,TIMEOUT,CANCELLED,OUT_OF_MEMORY`).
A task that died while simulating leaves partial output, and the simulate command refuses to
run over it, so a rerun needs `--overwrite`. The script does not pass that flag by design;
either delete the partial files for that class and seed
(`<class>_seed<seed>*` in `OUT_DIR`) and resubmit with `--array=<failed seeds>`, or run the
command by hand on an interactive node with `--overwrite`. A task that simulated and died
in the reduction needs no resimulation: reduce only that run.

```bash
sbatch --array=3,7 \
    --export=ALL,SN_CLASS=Ia,OUT_DIR=<scratch>/ztf_iv/runs,REPO_DIR=$PWD,ENV_NAME=<env> \
    scripts/sunrise_reduce.sbatch
```

Reduction with `--delete-parts` removes the simulation parts once reduced; if you are
unsure whether the parts are complete, rerun the simulation instead.

## 6. Collect the results

The reduced files are `<OUT_DIR>/<class>_seed<seed>_reduced.parquet`, with the run's
`<class>_seed<seed>_meta.json` beside them. Bring both home for post-processing, for example:

```bash
rsync -av --include='*_reduced.parquet' --include='*_meta.json' --exclude='*' \
    <login-host>:<scratch>/ztf_iv/runs/ runs/sunrise/
```

Check that the number of reduced files per class equals the array size, and that every
`_meta.json` records the same `lightcurvelynx_version`, `caustics_version` and `commit`.
