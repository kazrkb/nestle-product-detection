# Merge Batches + Stratified Split + YOLO26m Training Pipeline

## Dataset Inventory

| Source | Images | Labels | Background |
|---|---|---|---|
| Dataset/train | 3,675 | 2,296 | 1,379 |
| Dataset/val | 788 | 504 | 284 |
| Dataset/test | 787 | 502 | 285 |
| 61341-BOTH | 793 | 454 | 339 |
| 61342-BOTH | 793 | 427 | 366 |
| 61343-BOTH | 794 | 399 | 395 |
| 61344-BOTH | 793 | 452 | 341 |
| **Total** | **8,423** | **5,034** | **3,389** |

- All 5 sources share the same 13 classes — no ID remapping needed.
- No duplicate filenames across sources.
- Image resolutions: mostly 3000×4000 / 3072×4080 (high-res).

### Class Imbalance & Oversampling Strategy

| ID | Class | Total Count | Oversample Factor (train) |
|---|---|---|---|
| 0 | magi_noodles | 6,104 | 1x (no change) |
| 1 | mr_noodles | 12,547 | 1x |
| 2 | chopstick_noodles | 1,762 | 1x |
| 3 | nido_milk_packet | **96** | **~20x** |
| 4 | dano_milk_packet | 15,577 | 1x |
| 5 | diploma_milk_packet | 3,098 | 1x |
| 6 | marks_milk_packet | 665 | **~3x** |
| 7 | nescafe_coffee_single | 8,460 | 1x |
| 8 | ama_coffee_single | 3,674 | 1x |
| 9 | diploma_milk_box | 359 | **~6x** |
| 10 | nido_milk_box | 2,156 | 1x |
| 11 | dano_milk_box | **148** | **~14x** |
| 12 | marks_milk_box | 260 | **~8x** |

Oversampling target: every class reaches at least ~2,000 annotation instances in training. Done via **symlinks** (saves disk space). Val/test remain untouched for honest evaluation.

---

## Phase 1: Merge, Stratified Split & Cleanup

### [NEW] [merge_and_split.py](file:///home/rakib/Desktop/Nestle/merge_and_split.py)

**Step 1 — Pool all data**
- Collect all image/label pairs from `Dataset/{train,val,test}` and `6134{1,2,3,4}-BOTH/images/train` + `labels/train`.
- Build a multi-label class vector per image (13 classes + background flag).

**Step 2 — Stratified split (70/15/15)**
- Use iterative multi-label stratified splitting to preserve class ratios across train/val/test.
- Background images distributed proportionally.

**Step 3 — Copy into `DATASET/`**
```
DATASET/
├── train/
│   ├── images/
│   └── labels/
├── val/
│   ├── images/
│   └── labels/
├── test/
│   ├── images/
│   └── labels/
└── data.yaml
```

**Step 4 — Oversample rare classes (train only)**
- For minority classes (3, 6, 9, 11, 12), create symlinks of images containing those classes.
- Symlinked images get a unique suffix (e.g., `orig_name__dup3.jpg`) with corresponding label copies.
- Target: ≥2,000 instances per class in train.

**Step 5 — Print verification stats**
- Per-split class counts and percentages.
- Confirm 70/15/15 ratio holds per class.

**Step 6 — Cleanup source folders**
- Delete `61341-BOTH/`, `61342-BOTH/`, `61343-BOTH/`, `61344-BOTH/` after successful merge.
- Delete the old `Dataset/` folder (replaced by `DATASET/`).

---

## Phase 2: YOLO26m Training

### [NEW] [train_nestle_yolo26m.py](file:///home/rakib/Desktop/Nestle/train_nestle_yolo26m.py)

A single Python script (not notebook) to run end-to-end: training → validation → test → inference visualization.

### Training Config

```python
model = YOLO("yolo26m.pt")
results = model.train(
    data="DATASET/data.yaml",
    epochs=200,
    patience=30,
    batch=8,
    imgsz=832,
    device=0,
    
    # Mosaic + Copy-Paste augmentation
    mosaic=1.0,
    close_mosaic=20,
    copy_paste=0.3,
    copy_paste_mode="flip",
    
    # Additional augmentations
    mixup=0.1,
    degrees=5.0,
    translate=0.1,
    scale=0.5,
    fliplr=0.5,
    hsv_h=0.015,
    hsv_s=0.5,
    hsv_v=0.4,
    erasing=0.3,
    
    # Optimizer
    optimizer="SGD",
    lr0=0.01,
    lrf=0.01,
    momentum=0.937,
    weight_decay=0.0005,
    warmup_epochs=5,
    
    # Save
    project="output/train_results",
    name="yolo26m-run",
    save_period=10,
    plots=True,
    workers=4,
)
```

### Tiling / Slicing (SAHI) — Inference Time
- Install `sahi` in the `yolo` conda env.
- Used for test-time inference on full-res images.
- Slice: 640×640 window, 20% overlap, NMS merge.

---

## Phase 3: Output Structure & Deliverables

```
output/
├── train_results/
│   ├── curves/
│   │   ├── train_box_loss.png
│   │   ├── train_cls_loss.png
│   │   ├── train_dfl_loss.png
│   │   ├── lr_schedule.png
│   │   └── ...
│   ├── csv/
│   │   ├── train_box_loss.csv
│   │   ├── train_cls_loss.csv
│   │   ├── train_dfl_loss.csv
│   │   ├── lr_schedule.csv
│   │   └── ...
│   └── weights/
│       ├── best.pt
│       └── last.pt
│
├── val_results/
│   ├── curves/
│   │   ├── precision_curve.png
│   │   ├── recall_curve.png
│   │   ├── F1_curve.png
│   │   ├── PR_curve.png
│   │   ├── confusion_matrix.png
│   │   ├── confusion_matrix_normalized.png
│   │   ├── AUROC_curve.png          ← per-class + macro AUROC
│   │   ├── PRAUC_curve.png          ← per-class + macro PR-AUC
│   │   └── ...
│   ├── csv/
│   │   ├── precision_per_class.csv
│   │   ├── recall_per_class.csv
│   │   ├── F1_per_class.csv
│   │   ├── PR_curve_data.csv
│   │   ├── AUROC_per_class.csv
│   │   ├── PRAUC_per_class.csv
│   │   ├── val_summary.csv          ← mAP50, mAP50-95, per-class AP
│   │   └── ...
│   └── plots/
│       └── (ultralytics built-in val plots)
│
├── test_results/
│   ├── curves/
│   │   ├── precision_curve.png
│   │   ├── recall_curve.png
│   │   ├── F1_curve.png
│   │   ├── PR_curve.png
│   │   ├── confusion_matrix.png
│   │   ├── confusion_matrix_normalized.png
│   │   ├── AUROC_curve.png
│   │   ├── PRAUC_curve.png
│   │   └── ...
│   ├── csv/
│   │   ├── precision_per_class.csv
│   │   ├── recall_per_class.csv
│   │   ├── F1_per_class.csv
│   │   ├── PR_curve_data.csv
│   │   ├── AUROC_per_class.csv
│   │   ├── PRAUC_per_class.csv
│   │   ├── test_summary.csv
│   │   └── ...
│   └── inference/
│       ├── image_001.jpg             ← GT boxes (green) + pred boxes (red) + conf scores
│       ├── image_002.jpg
│       ├── ...
│       └── (every test image with both GT and prediction overlaid)
```

### What Each Output Contains

#### `train_results/`
- **Training loss curves**: box_loss, cls_loss, dfl_loss per epoch
- **Learning rate schedule** curve
- **Metrics per epoch**: mAP50, mAP50-95, precision, recall
- All curves saved as both `.png` and `.csv`
- Model weights (`best.pt`, `last.pt`)

#### `val_results/`
- **Precision/Recall/F1 curves** (per class, at varying confidence thresholds)
- **PR curve** (Precision-Recall)
- **Confusion matrix** (raw + normalized)
- **AUROC curve** — per-class ROC + macro-average AUC (computed from confidence scores vs GT)
- **PR-AUC curve** — per-class Precision-Recall AUC
- All data exported as `.csv`
- Summary CSV with mAP50, mAP50-95, per-class AP

#### `test_results/`
- Same curves and CSVs as val_results but on the test split
- **`inference/` folder**: every test image rendered with:
  - **Green boxes** = ground truth labels
  - **Red boxes** = model predictions + confidence score text
  - Saved as `.jpg` files

### AUROC & PR-AUC Implementation

> [!IMPORTANT]
> YOLO is a detection model, not a classifier — standard AUROC/PR-AUC need adaptation. The approach:
> 1. Match each prediction to a GT box using IoU ≥ 0.5.
> 2. For each class, collect (confidence_score, is_true_positive) pairs.
> 3. Unmatched GT boxes become false negatives at confidence=0.
> 4. Compute per-class ROC curve (TPR vs FPR) → AUROC.
> 5. Compute per-class PR curve → PR-AUC.
> 6. Plot macro-averaged curves + per-class curves.

This will be implemented as a custom function since Ultralytics doesn't provide AUROC/PR-AUC natively.

---

## Proposed Changes Summary

### [NEW] [merge_and_split.py](file:///home/rakib/Desktop/Nestle/merge_and_split.py)
- Pools all data, stratified split, oversampling, creates `DATASET/`, cleanup.

### [NEW] [train_nestle_yolo26m.py](file:///home/rakib/Desktop/Nestle/train_nestle_yolo26m.py)
- Full pipeline: train → val evaluation → test evaluation → inference visualization → AUROC/PR-AUC → CSV export.

### [DELETE] `61341-BOTH/`, `61342-BOTH/`, `61343-BOTH/`, `61344-BOTH/`, `Dataset/`
- Removed after successful merge into `DATASET/`.

---

## Verification Plan

### Automated Tests
```bash
# Phase 1: Merge and verify split ratios
conda run -n yolo python merge_and_split.py

# Phase 2: Train and evaluate
conda run -n yolo python train_nestle_yolo26m.py
```

### Manual Verification
- Check `output/test_results/inference/` images — visually verify GT (green) vs predictions (red).
- Review AUROC and PR-AUC curves for minority classes (3, 11, 12).
- Confirm all CSVs are populated and match the plot data.
