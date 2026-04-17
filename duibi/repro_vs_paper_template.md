# HC-SpMM Reproduction vs Paper (Template)

## 1) Experiment Metadata
- Date:
- Operator:
- Machine:
- GPU:
- CUDA:
- PyTorch:
- Driver:
- Command mode: `--single_kernel` (SpMM-only)
- Notes:

## 2) Paper Reference (Section VI)
- SpMM kernel average gain (paper claim): ~`1.33x` over SOTA kernels (overall statement)
- GNN training average gain (paper claim): ~`1.23x`
- Relevant sections:
  - `VI-A` Experimental Setup
  - `VI-B` Evaluations on SpMM kernel
  - `VI-C` Evaluations on GNN training

## 3) SpMM-Only Reproduction (Your Runs)
Run each dataset at least 3 times with:
`python HC-SpMM_main.py --dataset <DATASET> --single_kernel`

| Dataset | Run1 Prep(ms) | Run1 SAG Avg(ms) | Run2 Prep(ms) | Run2 SAG Avg(ms) | Run3 Prep(ms) | Run3 SAG Avg(ms) | SAG Mean(ms) | SAG Std(ms) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| DD_A |  |  |  |  |  |  |  |  |
| AMAZON_A |  |  |  |  |  |  |  |  |
| PROTEINS_full_A |  |  |  |  |  |  |  |  |
| Yeast_A_new |  |  |  |  |  |  |  |  |

## 4) Dataset Scale Check (from paper Table II)
| Dataset | #Vertices | #Edges | Feature Dim |
|---|---:|---:|---:|
| PROTEINS_full_A | 43,471 | 162,088 | 29 |
| DD_A | 334,925 | 1,686,092 | 89 |
| AMAZON_A | 410,236 | 3,356,824 | 96 |
| Yeast_A_new | 1,710,902 | 3,636,546 | 74 |

## 5) Reproduction Judgment
- SpMM stability (std < 5%?):
- Relative trend (large graphs faster/slower behavior aligns with paper?):
- Absolute latency gap vs paper appendix values:
- Possible causes if mismatch exists:
  - GPU model mismatch (paper uses RTX 3090)
  - CUDA / Torch version mismatch
  - Build flags / extension version mismatch
  - Different preprocessing or warmup behavior

## 6) Optional GNN End-to-End (If Needed Later)
Run (GCN/GIN):
`python HC-SpMM_main.py --dataset <DATASET> --model gcn`

| Dataset | Framework | Forward(ms/epoch) | Backward(ms/epoch) | Total(ms/epoch) | Speedup vs Baseline |
|---|---|---:|---:|---:|---:|
| DD_A | HC-SpMM |  |  |  |  |
| DD_A | GE-SpMM |  |  |  |  |
| DD_A | TC-GNN |  |  |  |  |

## 7) Final Summary (One Paragraph)
- Example:
  - "Under our environment (GPU=..., CUDA=..., Torch=...), HC-SpMM SpMM-only runs on 4 datasets show stable latency (std <= ...). The performance trend is [consistent / partially consistent] with Section VI-B. Main discrepancy likely comes from ..."
