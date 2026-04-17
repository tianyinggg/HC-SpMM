#!/usr/bin/env python3
"""
（验证准确率和性能影响）
Validate an exported core selector model against benchmark CSV.

Expected CSV columns:
  - sparsity
  - nnz_cols
  - cuda_ms
  - tensor_ms

Model json fields:
  - w_sparsity
  - w_nnz_cols
  - bias

Decision convention:
  score = w1*sparsity + w2*nnz_cols + b
  predict CUDA if score > 0, else Tensor.
"""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
from typing import Dict, List

import numpy as np


def read_rows(csv_path: Path) -> List[Dict[str, float]]:
    rows: List[Dict[str, float]] = []
    with csv_path.open("r", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        required = {"sparsity", "nnz_cols", "cuda_ms", "tensor_ms"}
        missing = required - set(reader.fieldnames or [])
        if missing:
            raise ValueError(f"CSV missing columns: {sorted(missing)}")
        for r in reader:
            rows.append(
                {
                    "sparsity": float(r["sparsity"]),
                    "nnz_cols": float(r["nnz_cols"]),
                    "cuda_ms": float(r["cuda_ms"]),
                    "tensor_ms": float(r["tensor_ms"]),
                }
            )
    if not rows:
        raise ValueError("CSV has no data rows.")
    return rows


def main():
    parser = argparse.ArgumentParser(description="Validate adaptive core selector model.")
    parser.add_argument("--csv", type=Path, required=True, help="Input benchmark CSV.")
    parser.add_argument("--model", type=Path, required=True, help="Model json from train_core_selector.py.")
    args = parser.parse_args()

    rows = read_rows(args.csv)
    model = json.loads(args.model.read_text(encoding="utf-8"))
    w1 = float(model["w_sparsity"])
    w2 = float(model["w_nnz_cols"])
    b = float(model["bias"])

    # y_true: 1 if CUDA is actually faster.
    y_true = np.array([1 if r["cuda_ms"] < r["tensor_ms"] else 0 for r in rows], dtype=np.int32)
    scores = np.array([w1 * r["sparsity"] + w2 * r["nnz_cols"] + b for r in rows], dtype=np.float64)
    y_pred = (scores > 0.0).astype(np.int32)

    acc = float((y_true == y_pred).mean())
    tp = int(((y_true == 1) & (y_pred == 1)).sum())
    tn = int(((y_true == 0) & (y_pred == 0)).sum())
    fp = int(((y_true == 0) & (y_pred == 1)).sum())
    fn = int(((y_true == 1) & (y_pred == 0)).sum())

    oracle_ms = np.array([min(r["cuda_ms"], r["tensor_ms"]) for r in rows], dtype=np.float64).mean()
    pred_ms = np.array(
        [r["cuda_ms"] if p == 1 else r["tensor_ms"] for r, p in zip(rows, y_pred)],
        dtype=np.float64,
    ).mean()
    always_cuda_ms = np.array([r["cuda_ms"] for r in rows], dtype=np.float64).mean()
    always_tensor_ms = np.array([r["tensor_ms"] for r in rows], dtype=np.float64).mean()

    print(f"Samples: {len(rows)}")
    print(f"Accuracy: {acc * 100:.2f}%")
    print(f"Confusion matrix: TP={tp} TN={tn} FP={fp} FN={fn}")
    print()
    print(f"Avg time (oracle best):   {oracle_ms:.6f} ms")
    print(f"Avg time (model decision):{pred_ms:.6f} ms")
    print(f"Avg time (always CUDA):   {always_cuda_ms:.6f} ms")
    print(f"Avg time (always Tensor): {always_tensor_ms:.6f} ms")
    if pred_ms > 0:
        print(f"Model vs always CUDA speedup:   {always_cuda_ms / pred_ms:.4f}x")
        print(f"Model vs always Tensor speedup: {always_tensor_ms / pred_ms:.4f}x")
    if oracle_ms > 0:
        print(f"Model / Oracle gap: {pred_ms / oracle_ms:.4f}x")


if __name__ == "__main__":
    main()

