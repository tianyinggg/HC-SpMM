#!/usr/bin/env bash
set -euo pipefail

REPEATS="${REPEATS:-3}"
INCLUDE_YEAST="${INCLUDE_YEAST:-0}"
DATASETS=("DD_A" "AMAZON_A" "PROTEINS_full_A")
if [[ "${INCLUDE_YEAST}" == "1" ]]; then
  DATASETS+=("Yeast_A_new")
fi

mkdir -p logs/spmm

for ds in "${DATASETS[@]}"; do
  for ((i=1; i<=REPEATS; i++)); do
    ts=$(date +%Y%m%d_%H%M%S)
    log="logs/spmm/${ds}_run${i}_${ts}.log"
    echo "[Run] dataset=${ds} repeat=${i}/${REPEATS} -> ${log}"
    python HC-SpMM_main.py --dataset "${ds}" --single_kernel 2>&1 | tee "${log}"
  done
done
