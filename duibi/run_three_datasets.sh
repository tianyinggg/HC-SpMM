#!/usr/bin/env bash
set -euo pipefail

MODEL="${MODEL:-gcn}"
EPOCHS="${EPOCHS:-200}"
DIM="${DIM:-96}"
LAYERS="${LAYERS:-6}"
HIDDEN="${HIDDEN:-32}"
CLASSES="${CLASSES:-22}"

DATASETS=("DD_A" "AMAZON_A" "PROTEINS_full_A")
mkdir -p logs

for ds in "${DATASETS[@]}"; do
  echo "[Run] dataset=${ds} model=${MODEL} epochs=${EPOCHS}"
  python HC-SpMM_main.py \
    --dataset "${ds}" \
    --model "${MODEL}" \
    --epochs "${EPOCHS}" \
    --dim "${DIM}" \
    --num_layers "${LAYERS}" \
    --hidden "${HIDDEN}" \
    --classes "${CLASSES}" \
    2>&1 | tee "logs/${ds}_${MODEL}.log"
done
