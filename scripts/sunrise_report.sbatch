#!/bin/bash
#SBATCH -J ztf_iv_report
#SBATCH -p cops
#SBATCH -t 08:00:00
#SBATCH -o logs/%x_%j.log
#SBATCH -e logs/%x_%j.log
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=64
#SBATCH --exclusive
# The pilot summary, then everything scripts/run_report.sh does (the report table of its slices and the
# figures), for the reduced tables in RUNS_DIR (default runs/), written to reports/<jobid>/. Submit from
# the repository root (logs/ must exist):
#   sbatch scripts/sunrise_report.sbatch
#   sbatch --export=ALL,RUNS_DIR=/path/to/runs,N_REALISATIONS=8 scripts/sunrise_report.sbatch
# run_report.sh is called unchanged, with PY set to scripts/process_report.py, which stands in for this
# environment's python (run_report.sh's default is a path on the workstation): it runs the report with
# its evaluations (89 strategies x 7 classes = 623 for the four slices) shared by JOBS worker processes,
# by default one per CPU of the job (--cpus-per-task), or 10 outside Slurm; logs its progress every
# ZTF_IV_PROGRESS_INTERVAL seconds (default 60); and runs the figures exactly as python would.
# run_report.sh's own variables N_REALISATIONS and MIN_BRIGHTER_THAN_CUT pass through from the
# environment; the log prints them, and report_meta.json records the values used. The partition
# allocates whole nodes, so the job gets the node's 64 cores and its memory whatever is asked for.
set -euo pipefail

REPO_DIR=${SLURM_SUBMIT_DIR:-$PWD}
RUNS_DIR=${RUNS_DIR:-$REPO_DIR/runs}
ENV_NAME=${ENV_NAME:-ztf_forecast}
JOBS=${JOBS:-${SLURM_CPUS_PER_TASK:-10}}
OUT=$REPO_DIR/reports/${SLURM_JOB_ID:-manual}
RUN_REPORT=$REPO_DIR/scripts/run_report.sh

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
echo "N_REALISATIONS=${N_REALISATIONS:-unset (4)}; MIN_BRIGHTER_THAN_CUT=${MIN_BRIGHTER_THAN_CUT:-unset (the default of the report)}; progress every ${ZTF_IV_PROGRESS_INTERVAL:-60} s"

echo "$(date +%T) pilot summary"
python -m ztf_iv_forecasts.pilot_report --run-dir "$RUNS_DIR" --out "$OUT/pilot_summary.md"

echo "$(date +%T) run_report.sh"
PY="$REPO_DIR/scripts/process_report.py" bash "$RUN_REPORT" "$RUNS_DIR" "$OUT/report" "$JOBS"
echo "$(date +%T) done"
