#!/usr/bin/env bash
# The pilot: all seven classes (seed 1) plus a plain-draw SN Ia run (seed 2), reduced and summarised.
# Usage: scripts/run_pilot.sh [systems per class=2000] [jobs=16] [output root=runs] [summary=docs/pilot/pilot-summary.md]
set -euo pipefail

N=${1:-2000}
JOBS=${2:-16}
ROOT=${3:-runs}
SUMMARY=${4:-docs/pilot/pilot-summary.md}
PY=${PY:-/home/jacob/PhD/Projects/JOLTEON/.mamba/envs/JOLTEON/bin/python}
CLASSES=(Ia II IIb IIn Ib Ic Ic-BL)

export PYTHONPATH=src CASKADE_BACKEND=torch OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1

run_one() {  # class seed out [extra simulate args...]
    local cls=$1 seed=$2 out=$3
    shift 3
    local start=$SECONDS
    "$PY" -m ztf_iv_forecasts.simulate --sn-class "$cls" --num-samples "$N" --seed "$seed" --out "$out" \
        --num-jobs "$JOBS" --overwrite "$@"
    # Status 3: the table is written but its failed systems are above the failure gate. Carry on, so
    # the other classes run and the summary, which reports the gate, is written; stop on any other error.
    local status=0
    "$PY" -m ztf_iv_forecasts.reduce --run-dir "$out" --sn-class "$cls" --seed "$seed" --delete-parts || status=$?
    if [ "$status" -eq 3 ]; then
        echo "warning: $cls seed $seed is above the failure gate; continuing so the summary reports it" >&2
    elif [ "$status" -ne 0 ]; then
        exit "$status"
    fi
    TIMINGS+=("| $cls | $seed | $((SECONDS - start)) |")
}

TIMINGS=()
for cls in "${CLASSES[@]}"; do
    run_one "$cls" 1 "$ROOT/pilot"
done
run_one Ia 2 "$ROOT/pilot_plain" --no-tilt

mkdir -p "$(dirname "$SUMMARY")"
"$PY" -m ztf_iv_forecasts.pilot_report --run-dir "$ROOT/pilot" --plain-dir "$ROOT/pilot_plain" --out "$SUMMARY"
{
    echo
    echo "Wall-clock time per class (simulation and reduction), $N systems, $JOBS jobs:"
    echo
    echo "| class | seed | seconds |"
    echo "| --- | --- | --- |"
    printf '%s\n' "${TIMINGS[@]}"
} >> "$SUMMARY"
