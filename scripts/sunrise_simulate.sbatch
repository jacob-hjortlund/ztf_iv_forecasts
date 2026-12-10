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
# Submit from the repository root (the log directory logs/ must exist there), one array per class,
# with ZTF_IV_DUSTMAPS_DIR exported (the directory whose sfd/ holds the two SFD maps):
#   sbatch --array=1-50 \
#       --export=ALL,SN_CLASS=Ia,NUM_SAMPLES=20000,OUT_DIR=<scratch>/ztf_iv/runs,REPO_DIR=$PWD,ENV_NAME=<env> \
#       scripts/sunrise_simulate.sbatch
# Optional variables: OVERWRITE=1 passes --overwrite (to resubmit a failed seed, which removes
# that class and seed's old files); BATCH_SIZE=<n> passes --batch-size (lowers worker memory);
# LF_MODEL=<name> passes --lf-model, the luminosity-function model of the core-collapse classes
# (goldstein19, the default, or vincenzi21; an unknown name stops the task before anything is deleted);
# MU_BOUNDED chooses the sampling of source positions: unset or 1, the magnification-bounded sampling
# (the default, passed as --mu-bounded); 0, the caustic sampling (--no-mu-bounded); any other value
# stops the task at the start;
# MU_MARGIN_MAG=<mag> passes --mu-margin-mag, the margin of the bound (default 0.5, the smallest allowed),
# unless MU_BOUNDED=0 (it is then ignored, with a warning).
set -euo pipefail

missing=0
for name in SN_CLASS NUM_SAMPLES OUT_DIR REPO_DIR ENV_NAME ZTF_IV_DUSTMAPS_DIR; do
    if [ -z "${!name:-}" ]; then
        echo "error: $name is unset (export it, or pass it with sbatch --export=ALL,$name=...)" >&2
        missing=1
    fi
done
if [ -z "${SLURM_ARRAY_TASK_ID:-}" ]; then
    echo "error: SLURM_ARRAY_TASK_ID is unset (submit the script as an array job: sbatch --array=<seeds> ...)" >&2
    missing=1
fi
case "${MU_BOUNDED:-1}" in
    0|1) ;;
    *)
        echo "error: MU_BOUNDED must be 1 (the magnification-bounded sampling, also when unset) or 0 (the caustic sampling), got '$MU_BOUNDED'" >&2
        missing=1
        ;;
esac
if [ "$missing" -ne 0 ]; then
    exit 2
fi
# The workers read the dust maps only after their first batch of lens solves, so check them now.
for map in SFD_dust_4096_ngp.fits SFD_dust_4096_sgp.fits; do
    if [ ! -f "$ZTF_IV_DUSTMAPS_DIR/sfd/$map" ]; then
        echo "error: $ZTF_IV_DUSTMAPS_DIR/sfd/$map not found (ZTF_IV_DUSTMAPS_DIR must name the directory whose sfd/ holds the SFD maps)" >&2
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
if [ "${MU_BOUNDED:-1}" = "1" ]; then
    extra_args+=(--mu-bounded)
    if [ -n "${MU_MARGIN_MAG:-}" ]; then
        extra_args+=(--mu-margin-mag "$MU_MARGIN_MAG")
    fi
else
    extra_args+=(--no-mu-bounded)
    if [ -n "${MU_MARGIN_MAG:-}" ]; then
        echo "warning: MU_MARGIN_MAG is ignored with MU_BOUNDED=0" >&2
    fi
fi

echo "Running $SN_CLASS seed $SLURM_ARRAY_TASK_ID ($NUM_SAMPLES systems) on $(hostname) with ${SLURM_CPUS_PER_TASK:-1} CPUs"
echo "Output: $OUT_DIR"

python -u -m ztf_iv_forecasts.simulate --sn-class "$SN_CLASS" --num-samples "$NUM_SAMPLES" \
    --seed "$SLURM_ARRAY_TASK_ID" --out "$OUT_DIR" --num-jobs "${SLURM_CPUS_PER_TASK:-1}" \
    --lf-model "${LF_MODEL:-goldstein19}" ${extra_args[@]+"${extra_args[@]}"}

python -u -m ztf_iv_forecasts.reduce --run-dir "$OUT_DIR" --sn-class "$SN_CLASS" \
    --seed "$SLURM_ARRAY_TASK_ID" --delete-parts
