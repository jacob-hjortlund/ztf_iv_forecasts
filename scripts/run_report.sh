#!/usr/bin/env bash
# The report table of the four named slices (seed 1) from a directory of reduced tables, and its three figures.
# Usage: scripts/run_report.sh REDUCED_DIR OUTPUT_DIR [jobs=16]   (run from the repository root)
# Writes OUTPUT_DIR/strategy_table.parquet, strategy_table.csv, report_meta.json and OUTPUT_DIR/figures/*.pdf.
# It can run while a simulation is still adding rounds to REDUCED_DIR: the report reads the reduced files
# present when it lists the directory, and a file being written is not one of them (the reduction writes
# it under a .partial name and renames it when complete).
set -euo pipefail

if [ $# -lt 2 ] || [ $# -gt 3 ]; then
    echo "usage: $0 REDUCED_DIR OUTPUT_DIR [jobs=16]" >&2
    exit 2
fi
REDUCED=$1
OUT=$2
JOBS=${3:-16}
PY=${PY:-/home/jacob/PhD/Projects/JOLTEON/.mamba/envs/JOLTEON/bin/python}

export PYTHONPATH=src

"$PY" -m ztf_iv_forecasts.report --reduced "$REDUCED" --out "$OUT" --seed 1 \
    --slices cadence_only common one_filter area_depth --num-jobs "$JOBS"
"$PY" -m ztf_iv_forecasts.figures --table "$OUT/strategy_table.parquet" --out "$OUT/figures"
