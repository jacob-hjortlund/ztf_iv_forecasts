#!/bin/bash
#SBATCH -J ztf_iv_check
#SBATCH -p cops
#SBATCH -t 04:00:00
#SBATCH -o logs/%x_%j.log
#SBATCH -e logs/%x_%j.log
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=64
#SBATCH --exclusive
# The pilot summary and the cadence_only slice of the report for the reduced tables in RUNS_DIR (default
# runs/), written to reports/<jobid>/, or reports/manual/ when run outside Slurm. From the repository
# root (logs/ must exist):
#   sbatch scripts/sunrise_check.sbatch
#   sbatch -p jon -t 01:00:00 --export=ALL,RUNS_DIR=/path/to/runs scripts/sunrise_check.sbatch
#   JOBS=16 bash scripts/sunrise_check.sbatch          (on the login node, with 16 processes)
# The report runs through scripts/process_report.py: its evaluations (11 strategies x 7 classes = 77 for
# cadence_only) are shared by JOBS worker processes, by default one per CPU of the job
# (--cpus-per-task), or 10 outside Slurm. It logs its progress every ZTF_IV_PROGRESS_INTERVAL seconds
# (default 60). The partition allocates whole nodes, so a job gets the node's 64 cores and its memory
# whatever is asked for.
set -euo pipefail

REPO_DIR=${SLURM_SUBMIT_DIR:-$PWD}
RUNS_DIR=${RUNS_DIR:-$REPO_DIR/runs}
ENV_NAME=${ENV_NAME:-ztf_forecast}
JOBS=${JOBS:-${SLURM_CPUS_PER_TASK:-10}}
OUT=$REPO_DIR/reports/${SLURM_JOB_ID:-manual}

# The hook and the activation read variables that may be unset, so nounset is off around them.
set +u
eval "$("${MAMBA_EXE:-micromamba}" shell hook --shell bash)"
micromamba activate "$ENV_NAME"
set -u

export PYTHONPATH="$REPO_DIR/src"
# One thread per worker process: numpy uses MKL here, which would otherwise start its own threads in each
# (the report's work is element-wise numpy, which runs on one thread whatever these say, and one keeps its
# single BLAS call, a dot product in the errors, repeatable), and pyarrow sizes its pool by OMP_NUM_THREADS.
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1

mkdir -p "$OUT"
echo "Reduced tables: $RUNS_DIR ($(ls "$RUNS_DIR"/*_reduced.parquet | wc -l) files); output: $OUT; $JOBS worker processes on $(hostname)"

echo "$(date +%T) pilot summary"
python -m ztf_iv_forecasts.pilot_report --run-dir "$RUNS_DIR" --out "$OUT/pilot_summary.md"

echo "$(date +%T) report, slice cadence_only"
python "$REPO_DIR/scripts/process_report.py" --reduced "$RUNS_DIR" --out "$OUT/report" \
    --seed 1 --slices cadence_only --num-jobs "$JOBS"
echo "$(date +%T) done"
