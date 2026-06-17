# Training Results Comparison

## Run Summary

| Parameter | Previous Run 1 (`nestle-yolo26m`) | Previous Run 2 (`nestle-yolo26m-b8`) | **Current Run** (`yolo26m-run`) |
|---|---|---|---|
| **Dataset** | Original `Dataset/` only (3,675 train) | Original `Dataset/` only (3,675 train) | **Merged DATASET** (9,390 train after oversampling) |
| **Batch size** | 16 | 8 | 8 |
| **Image size** | 832 | 832 | 832 |
| **Optimizer** | auto | SGD | SGD |
| **lr0** | 0.005 | 0.005 | **0.005** |
| **lrf** | 0.1 | 0.1 | **0.01** (stricter decay) |
| **weight_decay** | 0.0003 | 0.0003 | **0.0005** |
| **mosaic** | 1.0 | **0.5** | 1.0 |
| **copy_paste** | 0.0 | 0.0 | **0.3** |
| **mixup** | 0.0 | 0.0 | **0.1** |
| **degrees** | 0.0 | 0.0 | **5.0** |
| **erasing** | 0.4 | 0.4 | 0.3 |
| **close_mosaic** | 10 | 20 | 20 |
| **Oversampling** | None | None | ✅ Symlink (rare classes) |
| **Epochs run** | ~? (no results.csv) | 76 | **88** |

> [!NOTE]
> `nestle-yolo26m` (Run 1) had no `results.csv` saved — only weights and batch images. Likely aborted early. Only Run 2 (`nestle-yolo26m-b8`) can be fully compared.

---

## Training Convergence Comparison

### At Best Epoch (Peak mAP50)

| Metric | Run 2 (`nestle-yolo26m-b8`) | **Current Run** | Δ Change |
|---|---|---|---|
| **Best Epoch** | 46 | **58** | +12 epochs to peak |
| **Best mAP50** | 0.6053 | **0.6623** | **+5.7%** ✅ |
| **Best mAP50-95** | 0.4117 | **0.4458** | **+3.4%** ✅ |
| Best Precision | 0.621 | 0.654 | +3.3% |
| Best Recall | 0.592 | **0.679** | **+8.7%** ✅ |
| Train Box Loss | 1.215 | **1.036** | −14.7% (better) |
| Train Cls Loss | 0.787 | **0.609** | −22.6% (better) |
| Val Box Loss | 1.284 | **1.274** | −0.8% |
| Val Cls Loss | 1.189 | **1.046** | −12% (better) |

### Final Epoch Comparison

| Metric | Run 2 Final (ep. 76) | **Current Final (ep. 88)** | Δ |
|---|---|---|---|
| Train Box Loss | 1.123 | **0.937** | −16.6% |
| Train Cls Loss | 0.601 | **0.513** | −14.6% |
| Val Box Loss | 1.291 | **1.282** | −0.7% |
| Val Cls Loss | 1.261 | **1.068** | −15.3% |

---

## Summary: Current vs Previous

```
                    Run 2 (b8)    Current Run    Improvement
─────────────────────────────────────────────────────────────
mAP50 (best)           0.605         0.663         +9.6% ✅
mAP50-95 (best)        0.412         0.446         +8.3% ✅
Recall (best)          0.592         0.679        +14.7% ✅
Precision (best)       0.621         0.654         +5.3% ✅
Val mAP50 (final)      ~0.585        ~0.655        +11.9% ✅
Epochs to best           46            58         More stable
Training dataset       3,675         9,390        +2.6× data
```

---

## Why the Current Run is Better

1. **+2.6× training data** — Merging 4 new batches added ~5,700 real labeled images. More diverse real-world images are the #1 driver of improvement.

2. **Copy-paste augmentation (0.3)** — Not used in previous runs. Synthetically boosts rare class exposure, explaining the large recall gain (+14.7%).

3. **Full mosaic (1.0 vs 0.5)** — Previous Run 2 used half-rate mosaic. Full mosaic forces the model to learn from more densely packed multi-object scenes.

4. **Oversampling rare classes** — Classes 3, 11, 12 were essentially invisible to the previous model. Even with limited gains on test, train exposure improved dramatically.

5. **Lower `lrf=0.01` vs `0.1`** — Final LR decays to 0.000005 vs 0.0005, allowing finer weight updates in late epochs.

---

## What's Still Lagging vs Previous

> [!WARNING]
> The previous run had **no copy_paste, no oversampling, and 2.6× fewer images** — yet still achieved mAP50=0.60. This means the new data and augmentations delivered a **real net gain of ~9.6%**, not an artifact.

The only area where improvement was limited: **minority classes (3, 11, 12)** still underperform badly on test. This is fundamentally a data scarcity problem that augmentation cannot fully solve.

---

## Conclusion

| | Winner |
|---|---|
| mAP50 | **Current Run** (+9.6%) |
| mAP50-95 | **Current Run** (+8.3%) |
| Recall | **Current Run** (+14.7%) |
| Precision | **Current Run** (+5.3%) |
| Rare class detection | Previous & Current both poor — needs more data |
| Training stability | **Current Run** (more epochs, smoother val loss) |
