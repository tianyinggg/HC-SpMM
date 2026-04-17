#!/usr/bin/env python3
"""
（生成数据+训练+导出系数）
Train the adaptive core selector (logistic regression) from benchmark CSV.

Expected CSV columns:
  - sparsity      (float)
  - nnz_cols      (float/int, number of non-zero columns)
  - cuda_ms       (float)
  - tensor_ms     (float)

Label rule (paper-style):
  y = 1 if cuda_ms < tensor_ms else 0
where y=1 means "CUDA core is faster".

The script trains a lightweight logistic regression with PyTorch and exports:
  1) model json with coefficients
  2) a C/CUDA expression line for hybrid_type assignment
"""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
from typing import Dict, List

import numpy as np
import torch


def read_rows(csv_path: Path) -> List[Dict[str, float]]:
    rows: List[Dict[str, float]] = []
    with csv_path.open("r", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        required = {"sparsity", "nnz_cols", "cuda_ms", "tensor_ms"}
        missing = required - set(reader.fieldnames or [])
        if missing:
            raise ValueError(f"CSV missing columns: {sorted(missing)}")
        for r in reader:
            row = {
                "sparsity": float(r["sparsity"]),
                "nnz_cols": float(r["nnz_cols"]),
                "cuda_ms": float(r["cuda_ms"]),
                "tensor_ms": float(r["tensor_ms"]),
            }
            rows.append(row)
    if not rows:
        raise ValueError("CSV has no data rows.")
    return rows


def build_dataset(rows: List[Dict[str, float]], label_cuda_faster_as_one: bool = True):
    x = np.array([[r["sparsity"], r["nnz_cols"]] for r in rows], dtype=np.float32)
    if label_cuda_faster_as_one:
        y = np.array([1.0 if r["cuda_ms"] < r["tensor_ms"] else 0.0 for r in rows], dtype=np.float32)
    else:
        y = np.array([1.0 if r["tensor_ms"] < r["cuda_ms"] else 0.0 for r in rows], dtype=np.float32)
    return x, y


def train_logreg_torch(
    x: np.ndarray,
    y: np.ndarray,
    epochs: int = 3000,
    lr: float = 0.05,
    weight_decay: float = 1e-4,
    seed: int = 42,
):
    torch.manual_seed(seed)
    x_t = torch.tensor(x, dtype=torch.float32)
    y_t = torch.tensor(y, dtype=torch.float32).view(-1, 1)

    # Feature standardization for stable training.
    mu = x_t.mean(dim=0, keepdim=True)
    sigma = x_t.std(dim=0, keepdim=True)
    sigma = torch.where(sigma < 1e-6, torch.ones_like(sigma), sigma)
    z = (x_t - mu) / sigma

    model = torch.nn.Linear(2, 1, bias=True)
    opt = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=weight_decay)
    loss_fn = torch.nn.BCEWithLogitsLoss()

    for _ in range(epochs):
        opt.zero_grad()
        logits = model(z)
        loss = loss_fn(logits, y_t)
        loss.backward()
        opt.step()

    with torch.no_grad():
        logits = model(z)
        probs = torch.sigmoid(logits).squeeze(1)
        preds = (probs >= 0.5).float()
        acc = float((preds == y_t.squeeze(1)).float().mean().item())

    # Convert standardized coefficients back to original feature space:
    # logit = w_std * ((x - mu) / sigma) + b_std
    #       = (w_std / sigma) * x + (b_std - w_std * mu / sigma)
    w_std = model.weight.detach().cpu().numpy().reshape(-1)  # [2]
    b_std = float(model.bias.detach().cpu().numpy().reshape(-1)[0])
    mu_np = mu.detach().cpu().numpy().reshape(-1)
    sigma_np = sigma.detach().cpu().numpy().reshape(-1)

    w = w_std / sigma_np
    b = b_std - float((w_std * mu_np / sigma_np).sum())

    return {
        "w_sparsity": float(w[0]),
        "w_nnz_cols": float(w[1]),
        "bias": float(b),
        "train_acc": acc,
        "mu": [float(mu_np[0]), float(mu_np[1])],
        "sigma": [float(sigma_np[0]), float(sigma_np[1])],
    }


def main():
    parser = argparse.ArgumentParser(description="Train adaptive core selector (logistic regression).")
    parser.add_argument("--csv", type=Path, required=True, help="Input benchmark CSV.")
    parser.add_argument("--out", type=Path, default=Path("core_selector_model.json"), help="Output model json.")
    parser.add_argument("--epochs", type=int, default=3000)
    parser.add_argument("--lr", type=float, default=0.05)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    rows = read_rows(args.csv)
    x, y = build_dataset(rows, label_cuda_faster_as_one=True)
    model = train_logreg_torch(x, y, epochs=args.epochs, lr=args.lr, seed=args.seed)

    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(model, indent=2), encoding="utf-8")

    w1 = model["w_sparsity"]
    w2 = model["w_nnz_cols"]
    b = model["bias"]

    print(f"Trained samples: {len(rows)}")
    print(f"Train accuracy: {model['train_acc'] * 100:.2f}%")
    print(f"Saved model: {args.out}")
    print()
    print("C/CUDA rule (0=CUDA, 1=Tensor):")
    print(
        "hybrid_type[winId] = "
        f"(({w1:.9g}f * sparsity) + ({w2:.9g}f * nnz_cols) + ({b:.9g}f) > 0.0f) ? 0 : 1;"
    )


if __name__ == "__main__":
    main()

