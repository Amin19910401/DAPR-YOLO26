# -*- coding: utf-8 -*-
"""final_cleanup.py — removes extra files, updates README, commits, pushes, moves tag, prints hash."""
import subprocess, sys
from pathlib import Path

REPO = Path(r"D:\DAPR-YOLO26")

def run(cmd, check=True):
    r = subprocess.run(cmd, cwd=REPO, capture_output=True, text=True)
    print(">", " ".join(cmd))
    if r.stdout.strip(): print(r.stdout.strip())
    if r.stderr.strip(): print("  [stderr]", r.stderr.strip())
    if check and r.returncode != 0:
        print("FAILED:", cmd); sys.exit(1)
    return r

# --- Step 1: remove extra files from git
print("=" * 78); print("STEP 1: Remove extra files"); print("=" * 78)
for f in ["fix_all_readme.py", "configs/dapr_yolo26s_3head.yaml"]:
    if (REPO / f).exists():
        run(["git", "rm", f])
    else:
        run(["git", "rm", "--cached", f], check=False)

# --- Step 2: compare utils/dapr.py vs block.py
print("\n" + "=" * 78); print("STEP 2: Compare utils/dapr.py vs block.py"); print("=" * 78)
u = REPO / "utils/dapr.py"
b = REPO / "ultralytics/nn/modules/block.py"
if u.exists() and b.exists():
    if u.read_bytes() == b.read_bytes():
        print("  IDENTICAL -> removing utils/dapr.py")
        run(["git", "rm", "utils/dapr.py"])
    else:
        print(f"  DIFFER (dapr.py={u.stat().st_size}B, block.py={b.stat().st_size}B)")
        print("  Keeping both; block.py is canonical per paper Section 4.2")
else:
    print("  One missing; skipping")

# --- Step 3: write README
print("\n" + "=" * 78); print("STEP 3: Write README"); print("=" * 78)

README = r'''# DAPR-YOLO26: A Dynamic Adaptive Prototype-Based Refinement Module for Real-Time Efficient Small Vehicle Detection in Aerial Imagery

Official implementation of the paper.

**Authors:** Amin Doustali, Mahdi Hasanlou, Alireza Sharifi, and Motahare Taheri

## Overview

DAPR (Dynamic Adaptive Prototype-based Refinement) is a lightweight feature-refinement module for YOLO26. It decomposes spatial features into a compact set of soft-assigned parts, dynamically refines class-slot-conditioned prototypes per spatial configuration, matches parts to prototypes via temperature-scaled cross-attention, and selectively fuses the refined representation through a learned confidence gate. DAPR is integrated at the P4 feature level of YOLO26s, and a P2 detection branch is added to form a P2–P3–P4 multi-scale detection head.

## Key results

### EAGLE benchmark (2-class: Car, Truck)

Mean ± std over three random seeds (7, 42, 123). Latency is the IQR-filtered median over 45 measurements on a single NVIDIA RTX 4070 GPU (FP32, batch 1, model-only forward pass).

| Model | Head | mAP50 | mAP50–95 | Params (M) | GFLOPs | Latency (ms) | FPS |
|---|---|---|---|---|---|---|---|
| YOLO26s | P3–P5 | 0.767 ± 0.005 | 0.509 ± 0.004 | 9.95 | 22.50 | 5.72 | 175 |
| YOLO26s-P2 | P2–P5 | 0.784 ± 0.003 | 0.528 ± 0.003 | 9.66 | 26.38 | 7.15 | 140 |
| YOLO26s-P2-3Head | P2–P4 | 0.785 ± 0.003 | 0.529 ± 0.002 | 6.99 | 24.23 | 6.02 | 166 |
| DAPR-YOLO26 (4-head) | P2–P5 | 0.783 ± 0.002 | 0.532 ± 0.001 | 9.85 | 26.92 | 8.03 | 125 |
| **DAPR-YOLO26 (3-head)** | **P2–P4** | **0.788 ± 0.002** | **0.536 ± 0.001** | **7.18** | **24.77** | **7.62** | **131** |
| YOLO11s | P3–P5 | 0.781 ± 0.003 | 0.520 ± 0.001 | 9.43 | 21.55 | 4.58 | 218 |
| YOLO12s | P3–P5 | 0.794 ± 0.002 | 0.537 ± 0.001 | 9.25 | 21.52 | 6.92 | 145 |

DAPR-YOLO26 (3-head) is the default configuration. Relative to YOLO26s: +2.7% mAP50, +5.3% mAP50–95, 27.8% fewer parameters. Relative to the matched DAPR-free P2–P3–P4 control: +0.007 mAP50–95 (paired two-sided t-test: t = 7.14, p = 0.019). YOLO12s reaches a marginally higher mAP50–95 (+0.001) at 28.8% more parameters; DAPR-YOLO26 targets the accuracy–efficiency trade-off rather than absolute accuracy.

### VEDAI benchmark (9-class generalization)

See `docs/VEDAI_README.md` and `results/VEDAI/` for details.

| Model | Overall | Rare | Frequent |
|---|---|---|---|
| YOLO26s-P2 | 0.414 ± 0.014 | 0.353 ± 0.026 | 0.462 ± 0.005 |
| DAPR-YOLO26 (4-head) | 0.433 ± 0.024 | 0.395 ± 0.023 | 0.463 ± 0.026 |
| YOLO26s-P2-3Head | 0.402 ± 0.017 | 0.357 ± 0.025 | 0.438 ± 0.020 |
| DAPR-YOLO26 (3-head) | 0.425 ± 0.015 | 0.365 ± 0.011 | 0.472 ± 0.021 |

## Installation

```bash
git clone https://github.com/Amin19910401/DAPR-YOLO26.git
cd DAPR-YOLO26
pip install -r requirements.txt