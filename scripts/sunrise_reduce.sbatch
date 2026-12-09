#!/bin/bash
#SBATCH -J ztf_iv_reduce
#SBATCH -t 04:00:00
#SBATCH -p cops
#SBATCH -o logs/%x_%A_%a.log
#SBATCH -e logs/%x_%A_%a.log
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=1
# Reruns only the reduction of SN_CLASS for seed $SLURM_ARRAY_TASK_ID, for a task that
# died after simulating. Submit one array task per seed:
#   sbatch --array=3,7 \
#       --export=ALL,SN_CLASS=Ia,OUT_DIR=<scratch>/ztf_iv/runs,REPO_DIR=$PWD,ENV_NAME=<env> \
#       scripts/sunrise_reduce.sbatch
# Raise --mem if a reduction runs out of memory.
set -euo pipefail

missing=0
for name in SN_CLASS OUT_DIR REPO_DIR ENV_NAME; do
    if [ -z "${!name:-}" ]; then
        echo "error: $name is unset (export it, or pass it with sbatch --export=ALL,$name=...)" >&2
        missing=1
    fi
done
if [ -z "${SLURM_ARRAY_TASK_ID:-}" ]; then
    echo "error: SLURM_ARRAY_TASK_ID is unset (submit the script as an array job: sbatch --array=<seeds> ...)" >&2
    missing=1
fi
if [ "$missing" -ne 0 ]; then
    exit 2
fi

# The hook and the activation read variables that may be unset, so nounset is off around them.
set +u
eval "$("${MAMBA_EXE:-micromamba}" shell hook --shell bash)"
micromamba activate "$ENV_NAME"
set -u

export PYTHONPATH="$REPO_DIR/src"
export CASKADE_BACKEND=torch
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1

echo "Reducing $SN_CLASS seed $SLURM_ARRAY_TASK_ID in $OUT_DIR on $(hostname)"

python -u -m ztf_iv_forecasts.reduce --run-dir "$OUT_DIR" --sn-class "$SN_CLASS" \
    --seed "$SLURM_ARRAY_TASK_ID" --delete-parts
