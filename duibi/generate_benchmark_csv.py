#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
生成用于训练自适应核选择器的基准 CSV。

核心思路：
1) 随机生成 16 行稀疏窗口（每列至少 1 个非零）
2) 构造 CSR 并调用 HCSPMM.preprocess
3) 强制 hybrid_type 全 0（只走 CUDA 路径）测速
4) 强制 hybrid_type 全 1（只走 Tensor 路径）测速
5) 输出 train_core_selector.py 需要的 CSV 列：
   sparsity,nnz_cols,cuda_ms,tensor_ms

注意：
- 当前内核实现中 MAX_BLK=3，对 Tensor 路径可承载列数有约束。
- 为避免越界，默认 nnz_cols 最大值限制为 24（3 * BLK_W, BLK_W=8）。
"""

from __future__ import annotations

import argparse
import csv
import random
from dataclasses import dataclass
from pathlib import Path
from typing import List, Sequence, Tuple

import torch

import HCSPMM


BLK_H = 16


@dataclass
class SampleSpec:
    """单个样本的规格。"""

    sparsity: float
    nnz_cols: int
    repeat_id: int


def parse_sparsity_list(text: str) -> List[float]:
    """解析命令行传入的稀疏度列表，例如 '0.1,0.2,0.3'。"""
    vals = []
    for x in text.split(","):
        x = x.strip()
        if not x:
            continue
        vals.append(float(x))
    if not vals:
        raise ValueError("sparsity 列表为空，请至少提供一个值。")
    for v in vals:
        if not (0.0 < v <= 1.0):
            raise ValueError(f"非法 sparsity={v}，需在 (0,1]。")
    return vals


def build_specs(
    sparsities: Sequence[float],
    min_cols: int,
    max_cols: int,
    repeats: int,
) -> List[SampleSpec]:
    """按稀疏度、列数、重复次数展开样本列表。"""
    specs: List[SampleSpec] = []
    for s in sparsities:
        for c in range(min_cols, max_cols + 1):
            for r in range(repeats):
                specs.append(SampleSpec(sparsity=s, nnz_cols=c, repeat_id=r))
    return specs


def make_window_edges(rows: int, cols: int, sparsity: float, rng: random.Random) -> List[Tuple[int, int]]:
    """
    生成一个 rows x cols 的稀疏窗口边集（row, col）。
    要求：每列至少 1 个非零。
    """
    total = rows * cols
    target_nnz = int(round(total * sparsity))
    target_nnz = max(target_nnz, cols)  # 每列至少一个
    target_nnz = min(target_nnz, total)

    edges = set()

    # 先保证每列至少一个非零
    for col in range(cols):
        row = rng.randrange(rows)
        edges.add((row, col))

    # 再补足到目标 nnz
    while len(edges) < target_nnz:
        row = rng.randrange(rows)
        col = rng.randrange(cols)
        edges.add((row, col))

    # 排序后返回，便于稳定构造 CSR
    return sorted(edges)


def build_csr_from_edges(num_nodes: int, edges: Sequence[Tuple[int, int]]) -> Tuple[torch.Tensor, torch.Tensor, int]:
    """
    从 (row, col) 边列表构造 CSR 的 row_pointers / column_index（CPU IntTensor）。
    """
    # row -> [col...]
    buckets: List[List[int]] = [[] for _ in range(num_nodes)]
    for r, c in edges:
        buckets[r].append(c)

    column_index: List[int] = []
    row_pointers: List[int] = [0]
    for r in range(num_nodes):
        # 行内排序，保证 CSR 有序
        row_cols = sorted(buckets[r])
        column_index.extend(row_cols)
        row_pointers.append(len(column_index))

    col_t = torch.IntTensor(column_index)
    row_t = torch.IntTensor(row_pointers)
    return row_t, col_t, len(column_index)


def run_forward_fixed32_timed(
    x: torch.Tensor,
    row_pointers: torch.Tensor,
    column_index: torch.Tensor,
    block_partition: torch.Tensor,
    edge_to_col: torch.Tensor,
    edge_to_row: torch.Tensor,
    hybrid_type: torch.Tensor,
    row_nzr: torch.Tensor,
    col_nzr: torch.Tensor,
    warmup: int,
    rounds: int,
) -> float:
    """
    计时 forward_fixed32，返回平均毫秒。
    """
    # 预热
    for _ in range(warmup):
        _ = HCSPMM.forward_fixed32(
            x,
            row_pointers,
            column_index,
            block_partition,
            edge_to_col,
            edge_to_row,
            hybrid_type,
            row_nzr,
            col_nzr,
        )[0]
    torch.cuda.synchronize()

    start = torch.cuda.Event(enable_timing=True)
    end = torch.cuda.Event(enable_timing=True)

    start.record()
    for _ in range(rounds):
        _ = HCSPMM.forward_fixed32(
            x,
            row_pointers,
            column_index,
            block_partition,
            edge_to_col,
            edge_to_row,
            hybrid_type,
            row_nzr,
            col_nzr,
        )[0]
    end.record()
    torch.cuda.synchronize()
    total_ms = start.elapsed_time(end)
    return float(total_ms / rounds)


def main():
    parser = argparse.ArgumentParser(description="生成 CUDA/Tensor 基准 CSV（用于训练核选择模型）")
    parser.add_argument("--out_csv", type=Path, default=Path("duibi/benchmark_real.csv"))
    parser.add_argument("--dim", type=int, default=96, help="输入特征维度（建议与主实验一致）")
    parser.add_argument("--min_cols", type=int, default=1, help="nnz_cols 最小值")
    parser.add_argument(
        "--max_cols",
        type=int,
        default=24,
        help="nnz_cols 最大值；默认 24 以适配当前 Tensor 路径缓冲上限",
    )
    parser.add_argument(
        "--sparsities",
        type=str,
        default="0.0625,0.125,0.25,0.375,0.5,0.625,0.75,0.875,0.9375",
        help="逗号分隔的稀疏度列表",
    )
    parser.add_argument("--repeats_per_point", type=int, default=3, help="每个点生成多少随机样本")
    parser.add_argument("--warmup", type=int, default=20, help="每个样本每条路径预热轮数")
    parser.add_argument("--rounds", type=int, default=100, help="每个样本每条路径计时轮数")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    if not torch.cuda.is_available():
        raise RuntimeError("需要 CUDA 环境来生成基准数据。")
    if args.min_cols <= 0 or args.max_cols < args.min_cols:
        raise ValueError("列范围非法，请检查 min_cols/max_cols。")
    if args.dim % 32 != 0:
        print(f"[警告] dim={args.dim} 不是 32 的倍数，建议使用 32/64/96 这类维度。")

    sparsities = parse_sparsity_list(args.sparsities)
    specs = build_specs(sparsities, args.min_cols, args.max_cols, args.repeats_per_point)

    rng = random.Random(args.seed)
    args.out_csv.parent.mkdir(parents=True, exist_ok=True)

    fieldnames = [
        "sample_id",
        "sparsity",
        "nnz_cols",
        "num_nodes",
        "num_edges",
        "cuda_ms",
        "tensor_ms",
    ]

    with args.out_csv.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()

        for i, spec in enumerate(specs):
            # 这里将节点数设为 nnz_cols，确保列索引合法且样本简单可控
            num_nodes = max(BLK_H, spec.nnz_cols)
            edges = make_window_edges(BLK_H, spec.nnz_cols, spec.sparsity, rng)
            row_pointers_cpu, column_index_cpu, num_edges = build_csr_from_edges(num_nodes, edges)

            # 搬到 GPU
            row_pointers = row_pointers_cpu.cuda()
            column_index = column_index_cpu.cuda()
            x = torch.randn(num_nodes, args.dim, device="cuda", dtype=torch.float32)

            num_row_windows = (num_nodes + BLK_H - 1) // BLK_H
            (
                block_partition,
                edge_to_col,
                edge_to_row,
                hybrid_type,
                row_nzr,
                col_nzr,
            ) = HCSPMM.preprocess(column_index, row_pointers, num_nodes, num_edges, num_row_windows)

            # 强制两条路径
            hybrid_cuda = hybrid_type.clone()
            hybrid_cuda.fill_(0)

            hybrid_tensor = hybrid_type.clone()
            hybrid_tensor.fill_(1)

            # 计时
            cuda_ms = run_forward_fixed32_timed(
                x,
                row_pointers,
                column_index,
                block_partition,
                edge_to_col,
                edge_to_row,
                hybrid_cuda,
                row_nzr,
                col_nzr,
                warmup=args.warmup,
                rounds=args.rounds,
            )
            tensor_ms = run_forward_fixed32_timed(
                x,
                row_pointers,
                column_index,
                block_partition,
                edge_to_col,
                edge_to_row,
                hybrid_tensor,
                row_nzr,
                col_nzr,
                warmup=args.warmup,
                rounds=args.rounds,
            )

            writer.writerow(
                {
                    "sample_id": i,
                    "sparsity": f"{spec.sparsity:.8f}",
                    "nnz_cols": spec.nnz_cols,
                    "num_nodes": num_nodes,
                    "num_edges": num_edges,
                    "cuda_ms": f"{cuda_ms:.6f}",
                    "tensor_ms": f"{tensor_ms:.6f}",
                }
            )

            if (i + 1) % 20 == 0 or i == len(specs) - 1:
                print(f"[{i + 1}/{len(specs)}] 已完成，最近样本: sparsity={spec.sparsity}, nnz_cols={spec.nnz_cols}")

    print(f"生成完成: {args.out_csv}")
    print("可直接用于训练：")
    print(f"python duibi/train_core_selector.py --csv {args.out_csv} --out duibi/core_selector_model.json")


if __name__ == "__main__":
    main()

