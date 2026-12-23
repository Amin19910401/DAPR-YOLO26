# DAPR-YOLO26: A Dynamic Adaptive Prototype-Based Refinement Module for Real-Time Efficient Small Vehicle Detection in Aerial Imagery

Official implementation of the paper.

**Authors:** Amin Doustali, Mahdi Hasanlou, Alireza Sharifi, and Motahare Taheri

## Overview

DAPR (Dynamic Adaptive Prototype-based Refinement) is a lightweight feature-refinement module for YOLO26. It decomposes spatial features into a compact set of soft-assigned parts, dynamically refines class-slot-conditioned prototypes per spatial configuration, matches parts to prototypes via temperature-scaled cross-attention, and selectively fuses the refined representation through a learned confidence gate. DAPR is integrated at the P4 feature level of YOLO26s, and a P2 detection branch is added to form a P2–P3–P4 multi-scale detection head.

## Key results

### EAGLE benchmark (2-class: Car, Truck)

Mean ± std over three random seeds (7, 42, 123). Latency: IQR-filtered median over 45 measurements on a single NVIDIA RTX 4070 GPU (FP32, batch 1, model-only forward pass).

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
```

The custom DAPR module (class `DAPR_only_v3` and its ablation variants) is defined in `ultralytics/nn/modules/block.py`. To use it, place this file inside the Ultralytics package directory as `dapr.py`:

```bash
# Linux / macOS
cp ultralytics/nn/modules/block.py <python_env>/site-packages/ultralytics/nn/modules/dapr.py
```

```bat
:: Windows
copy ultralytics\nn\modules\block.py <python_env>\Lib\site-packages\ultralytics\nn\modules\dapr.py
```

Then import the DAPR classes in `ultralytics/nn/modules/__init__.py` and `ultralytics/nn/tasks.py` so that they can be resolved from the YAML configuration files.

## Dataset

### EAGLE (2-class: Car, Truck)

Download EAGLE from DLR under its original CC BY-NC-ND 3.0 license and organize it as:

```
Dataset/
├── images/{train,val,test}/
├── labels/{train,val,test}/
└── data.yaml
```

Example `data.yaml`:

```yaml
path: /path/to/Dataset
train: images/train
val: images/val
test: images/test
nc: 2
names: ['car', 'truck']
```

HBB annotations are generated from the original OBB annotations via `scripts/convert_eagle_obb_to_hbb.py`. Images and raw labels are not redistributed here.

### VEDAI (9-class generalization)

See `docs/VEDAI_README.md`. Conversion and split scripts are in `scripts/`.

## Training

```bash
python src/train.py
```

| Parameter | Value |
|---|---|
| Input size | 640 × 640 |
| Batch size | 4 |
| Epochs | 100 |
| Early-stopping patience | 15 |
| Optimizer | MuSGD (auto-resolved) |
| Base learning rate | 0.01 |
| Random seeds | 7, 42, 123 |
| Mixed precision (AMP) | enabled |
| Pretrained weights | none (from scratch) |

## DAPR configuration

| Parameter | Value |
|---|---|
| Prototype dimension D | 48 |
| Classes C | 2 |
| Parts per class P | 4 |
| Total parts K = C·P | 8 |
| Temperature τ | 0.50 |
| Internal dimension c_int | min(64, max(c_half/4, 32)) |
| MLP_Δ hidden | 32 |
| Position MLP hidden | max(D/4, 8) = 12 |
| Prototype generator hidden | 32 |
| Confidence gate hidden | max(c_int/4, 16) |
| Base prototype init | N(0, 0.02²) |

## Repository structure

```
DAPR-YOLO26/
├── README.md
├── LICENSE
├── requirements.txt
├── .gitignore
├── configs/
│   ├── EAGLE/
│   │   ├── yolo26s_p2_eagle_3head.yaml
│   │   ├── yolo26s_p2_eagle_4head.yaml
│   │   ├── yolo26s_p2_dapr_3head_eagle.yaml
│   │   └── yolo26s_p2_dapr_4head_eagle.yaml
│   └── VEDAI/
│       ├── yolo26s_p2_vedai_3head.yaml
│       ├── yolo26s_p2_vedai_4head.yaml
│       ├── yolo26s_p2_dapr_3head_vedai.yaml
│       └── yolo26s_p2_dapr_4head_vedai.yaml
├── manifests/
│   ├── runs_summary.csv
│   ├── checkpoint_fitness_summary.csv
│   ├── ancestry_audit.json
│   └── VEDAI/
│       ├── class_mapping.json
│       ├── split_manifest.json
│       ├── val_counts.json
│       ├── runs_summary.csv
│       └── checkpoint_fitness_summary.csv
├── scripts/
│   ├── generate_splits.py
│   ├── filter_original_test.py
│   ├── convert_eagle_obb_to_hbb.py
│   ├── convert_vedai_to_yolo.py
│   └── generate_vedai_splits.py
├── ultralytics/nn/modules/block.py
├── src/train.py
├── results/
│   ├── EAGLE/
│   └── VEDAI/
│       ├── all_runs.json
│       ├── per_class_test.csv
│       └── summary.csv
├── docs/VEDAI_README.md
└── splits/README.md
```

## Ablation variants

`ultralytics/nn/modules/block.py` provides:

- `DAPR_only_v3` — full model
- `DAPR_noPosition` — w/o positional embedding
- `DAPR_noDelta` — w/o adaptive prototype offset
- `DAPR_noGate` — w/o confidence gate
- `DAPR_noClassPart` — w/o class-part conditioning

Component ablation (Table 14 of the paper; mean ± std over three seeds):

| Variant | mAP50 | mAP50–95 | Δ mAP50–95 |
|---|---|---|---|
| Full DAPR-YOLO26 | 0.7880 ± 0.0020 | 0.5358 ± 0.0014 | — |
| w/o Position | 0.7827 ± 0.0019 | 0.5330 ± 0.0017 | −0.0028 |
| w/o Delta | 0.7892 ± 0.0014 | 0.5313 ± 0.0019 | −0.0045 |
| w/o Gate | 0.7806 ± 0.0021 | 0.5297 ± 0.0016 | −0.0061 |
| w/o ClassPart | 0.7793 ± 0.0018 | 0.5302 ± 0.0020 | −0.0056 |

Removing any component degrades the primary metric mAP50–95. Note that `w/o Delta` slightly increases mAP50 (0.7892 vs. 0.7880) while decreasing mAP50–95 (−0.0045), indicating that DAPR's contribution is primarily at higher IoU thresholds.

## Citation

```bibtex
@misc{doustali2026dapr,
  title   = {DAPR-YOLO26: A Dynamic Adaptive Prototype-Based Refinement Module for Real-Time Efficient Small Vehicle Detection in Aerial Imagery},
  author  = {Doustali, Amin and Hasanlou, Mahdi and Sharifi, Alireza and Taheri, Motahare},
  year    = {2026}
}
```

## License

MIT License (see `LICENSE`). EAGLE and VEDAI are third-party benchmarks and are not redistributed here; users must obtain them from their original sources under the original licenses.
