#!/bin/bash
#SBATCH -J ztf_iv_sim
#SBATCH -t 48:00:00
#SBATCH -p cops
#SBATCH -o logs/%x_%A_%a.log
#SBATCH -e logs/%x_%A_%a.log
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=64
#SBATCH --exclusive
# One array task simulates SN_CLASS with seed $SLURM_ARRAY_TASK_ID, then reduces it.
# Submit from the repository root (the log directory logs/ must exist there), one array per class:
#   sbatch --array=1-50 \
#       --export=ALL,SN_CLASS=Ia,NUM_SAMPLES=20000,OUT_DIR=<scratch>/ztf_iv/runs,REPO_DIR=$PWD,ENV_NAME=<env> \
#       scripts/sunrise_simulate.sbatch
# Optional variables: OVERWRITE=1 passes --overwrite (to resubmit a failed seed, which removes
# that class and seed's old files); BATCH_SIZE=<n> passes --batch-size (lowers worker memory).
set -euo pipefail

missing=0
for name in SN_CLASS NUM_SAMPLES OUT_DIR REPO_DIR ENV_NAME SLURM_ARRAY_TASK_ID; do
    if [ -z "${!name:-}" ]; then
        echo "error: $name is unset (pass it with sbatch --export=ALL,$name=...; SLURM_ARRAY_TASK_ID needs sbatch --array)" >&2
        missing=1
    fi
done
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
# The workers are single-threaded; the parallelism comes from --num-jobs.
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1

extra_args=()
if [ "${OVERWRITE:-}" = "1" ]; then
    extra_args+=(--overwrite)
fi
if [ -n "${BATCH_SIZE:-}" ]; then
    extra_args+=(--batch-size "$BATCH_SIZE")
fi

echo "Running $SN_CLASS seed $SLURM_ARRAY_TASK_ID ($NUM_SAMPLES systems) on $(hostname) with ${SLURM_CPUS_PER_TASK:-1} CPUs"
echo "Output: $OUT_DIR"

python -u -m ztf_iv_forecasts.simulate --sn-class "$SN_CLASS" --num-samples "$NUM_SAMPLES" \
    --seed "$SLURM_ARRAY_TASK_ID" --out "$OUT_DIR" --num-jobs "${SLURM_CPUS_PER_TASK:-1}" ${extra_args[@]+"${extra_args[@]}"}

python -u -m ztf_iv_forecasts.reduce --run-dir "$OUT_DIR" --sn-class "$SN_CLASS" \
    --seed "$SLURM_ARRAY_TASK_ID" --delete-parts
