# EAGLE results

These files are **reconstructions from the tables reported in the paper**, provided
in machine-readable form for convenience. They are not raw log files from a specific
training run.

| File | Source in paper |
|---|---|
| `summary.csv`        | Table 10 (overall comparison, 7 models) |
| `per_class_test.csv` | Table 17 (per-class, 7 models × 2 classes) |
| `all_runs.json`      | Table 11 (per-seed mAP50–95; **3 models only**) |
| `ablation.csv`       | Table 14 (component ablation) |

## Important notes

- **Per-seed results** are available only for the three models reported in
  Table 11 of the paper (`YOLO26s`, `YOLO26s-P2-3Head`, `DAPR-YOLO26-3Head`).
  For the other four models (`YOLO26s-P2-4Head`, `DAPR-YOLO26-4Head`, `YOLO11s`,
  `YOLO12s`), only mean ± std from Table 10 are available in `summary.csv`.
- **Naming convention.** The paper's Table 10 calls the 4-head YOLO26s-P2 baseline
  `YOLO26s-P2`; in the CSV files here it is `YOLO26s-P2-4Head`, to match the
  naming used in `results/VEDAI/summary.csv`.
- Re-running `yolo val` with your own `best.pt` may produce slightly different
  numbers due to floating-point non-determinism and package/version differences.
