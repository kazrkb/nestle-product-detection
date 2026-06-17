#!/usr/bin/env python3
"""
merge_and_split.py
==================
1. Pool images + labels from Dataset/{train,val,test} and 6134{1..4}-BOTH
2. Multi-label stratified split → 70 / 15 / 15
3. Oversample rare classes in train via symlinks
4. Write DATASET/{train,val,test}/{images,labels} + data.yaml
5. Cleanup source folders
"""

import os
import sys
import shutil
import random
import math
from pathlib import Path
from collections import defaultdict, Counter

import numpy as np

# ──────────────────────────────────────────────────────────────────────
# CONFIG
# ──────────────────────────────────────────────────────────────────────
ROOT = Path("/home/rakib/Desktop/Nestle")
OUTPUT = ROOT / "DATASET"

NUM_CLASSES = 13
CLASS_NAMES = {
    0: "magi_noodles",
    1: "mr_noodles",
    2: "chopstick_noodles",
    3: "nido_milk_packet",
    4: "dano_milk_packet",
    5: "diploma_milk_packet",
    6: "marks_milk_packet",
    7: "nescafe_coffee_single",
    8: "ama_coffee_single",
    9: "diploma_milk_box",
    10: "nido_milk_box",
    11: "dano_milk_box",
    12: "marks_milk_box",
}

SPLIT_RATIOS = {"train": 0.70, "val": 0.15, "test": 0.15}
OVERSAMPLE_TARGET = 2000  # minimum annotation count per class in train
SEED = 42

# Sources: list of (image_dir, label_dir) tuples
SOURCES = [
    (ROOT / "Dataset" / "train" / "images", ROOT / "Dataset" / "train" / "labels"),
    (ROOT / "Dataset" / "val" / "images",   ROOT / "Dataset" / "val" / "labels"),
    (ROOT / "Dataset" / "test" / "images",  ROOT / "Dataset" / "test" / "labels"),
    (ROOT / "61341-BOTH" / "images" / "train", ROOT / "61341-BOTH" / "labels" / "train"),
    (ROOT / "61342-BOTH" / "images" / "train", ROOT / "61342-BOTH" / "labels" / "train"),
    (ROOT / "61343-BOTH" / "images" / "train", ROOT / "61343-BOTH" / "labels" / "train"),
    (ROOT / "61344-BOTH" / "images" / "train", ROOT / "61344-BOTH" / "labels" / "train"),
]

CLEANUP_DIRS = [
    ROOT / "61341-BOTH",
    ROOT / "61342-BOTH",
    ROOT / "61343-BOTH",
    ROOT / "61344-BOTH",
    ROOT / "Dataset",
]


# ──────────────────────────────────────────────────────────────────────
# STEP 1: Collect all image-label pairs
# ──────────────────────────────────────────────────────────────────────
def collect_all_pairs():
    """Return list of (image_path, label_path_or_None, class_set)."""
    pairs = []
    seen_names = set()

    for img_dir, lbl_dir in SOURCES:
        if not img_dir.exists():
            print(f"  [WARN] image dir not found: {img_dir}")
            continue
        for img_file in sorted(img_dir.iterdir()):
            if img_file.suffix.lower() not in (".jpg", ".jpeg", ".png"):
                continue
            stem = img_file.stem
            # handle potential duplicate stems across sources
            if stem in seen_names:
                # rename with source suffix
                src_tag = img_dir.parent.parent.name.replace("-", "_")
                stem = f"{stem}__{src_tag}"
            seen_names.add(stem)

            lbl_file = lbl_dir / f"{img_file.stem}.txt"
            classes = set()
            if lbl_file.exists() and lbl_file.stat().st_size > 0:
                with open(lbl_file) as f:
                    for line in f:
                        parts = line.strip().split()
                        if parts:
                            classes.add(int(parts[0]))

            pairs.append({
                "img_src": img_file,
                "lbl_src": lbl_file if lbl_file.exists() else None,
                "stem": stem,
                "classes": classes,
            })

    print(f"  Collected {len(pairs)} image-label pairs from {len(SOURCES)} sources")
    return pairs


# ──────────────────────────────────────────────────────────────────────
# STEP 2: Multi-label stratified split
# ──────────────────────────────────────────────────────────────────────
def stratified_split(pairs):
    """
    Custom iterative stratified split for multi-label data.
    Groups images by their class-set signature, then splits each group
    proportionally. Falls back to random when groups are too small.
    """
    random.seed(SEED)
    np.random.seed(SEED)

    # Group by class signature
    groups = defaultdict(list)
    for p in pairs:
        key = tuple(sorted(p["classes"])) if p["classes"] else ("bg",)
        groups[key].append(p)

    splits = {"train": [], "val": [], "test": []}

    for key, items in groups.items():
        random.shuffle(items)
        n = len(items)
        n_train = max(1, round(n * SPLIT_RATIOS["train"]))
        n_val = max(1 if n > 1 else 0, round(n * SPLIT_RATIOS["val"]))
        n_test = n - n_train - n_val
        if n_test < 0:
            n_val = n - n_train
            n_test = 0

        splits["train"].extend(items[:n_train])
        splits["val"].extend(items[n_train:n_train + n_val])
        splits["test"].extend(items[n_train + n_val:])

    for s in splits.values():
        random.shuffle(s)

    return splits


# ──────────────────────────────────────────────────────────────────────
# STEP 3: Copy files into DATASET/
# ──────────────────────────────────────────────────────────────────────
def copy_split(splits):
    """Copy images and labels into DATASET/{split}/{images,labels}."""
    for split_name, items in splits.items():
        img_dir = OUTPUT / split_name / "images"
        lbl_dir = OUTPUT / split_name / "labels"
        img_dir.mkdir(parents=True, exist_ok=True)
        lbl_dir.mkdir(parents=True, exist_ok=True)

        for p in items:
            src_img = p["img_src"]
            dst_img = img_dir / f"{p['stem']}{src_img.suffix}"
            shutil.copy2(src_img, dst_img)

            if p["lbl_src"] is not None:
                dst_lbl = lbl_dir / f"{p['stem']}.txt"
                shutil.copy2(p["lbl_src"], dst_lbl)

        print(f"  {split_name}: {len(items)} images copied")


# ──────────────────────────────────────────────────────────────────────
# STEP 4: Oversample rare classes in train
# ──────────────────────────────────────────────────────────────────────
def oversample_train():
    """Create symlinks for images containing rare classes."""
    train_lbl_dir = OUTPUT / "train" / "labels"
    train_img_dir = OUTPUT / "train" / "images"

    # Count class instances
    class_counts = Counter()
    class_to_files = defaultdict(list)  # class_id -> [(img_path, lbl_path)]

    for lbl_file in sorted(train_lbl_dir.glob("*.txt")):
        stem = lbl_file.stem
        img_candidates = list(train_img_dir.glob(f"{stem}.*"))
        if not img_candidates:
            continue
        img_file = img_candidates[0]

        with open(lbl_file) as f:
            classes_in_file = set()
            for line in f:
                parts = line.strip().split()
                if parts:
                    cid = int(parts[0])
                    classes_in_file.add(cid)

        for cid in classes_in_file:
            class_counts[cid] += 1  # count per-image (not per-instance)
            class_to_files[cid].append((img_file, lbl_file))

    # Count actual annotation instances per class
    instance_counts = Counter()
    for lbl_file in sorted(train_lbl_dir.glob("*.txt")):
        with open(lbl_file) as f:
            for line in f:
                parts = line.strip().split()
                if parts:
                    instance_counts[int(parts[0])] += 1

    print("\n  Train class instance counts BEFORE oversampling:")
    for cid in range(NUM_CLASSES):
        print(f"    {cid:2d} ({CLASS_NAMES[cid]:25s}): {instance_counts.get(cid, 0):6d} instances")

    # Determine which classes need oversampling
    total_added = 0
    for cid in range(NUM_CLASSES):
        current = instance_counts.get(cid, 0)
        if current >= OVERSAMPLE_TARGET or cid not in class_to_files:
            continue

        # How many times do we need to repeat the images?
        factor = math.ceil(OVERSAMPLE_TARGET / max(current, 1))
        files = class_to_files[cid]

        print(f"\n  Oversampling class {cid} ({CLASS_NAMES[cid]}): "
              f"{current} → target {OVERSAMPLE_TARGET}, "
              f"factor ~{factor}x across {len(files)} source images")

        dup_count = 0
        for rep in range(1, factor):
            for img_file, lbl_file in files:
                new_stem = f"{img_file.stem}__dup{rep}"
                new_img = train_img_dir / f"{new_stem}{img_file.suffix}"
                new_lbl = train_lbl_dir / f"{new_stem}.txt"

                if not new_img.exists():
                    # Use symlink to save disk space
                    os.symlink(img_file.resolve(), new_img)
                    shutil.copy2(lbl_file, new_lbl)
                    dup_count += 1

        total_added += dup_count
        print(f"    Created {dup_count} symlinked duplicates")

    print(f"\n  Total oversampled copies added: {total_added}")

    # Recount
    instance_counts_after = Counter()
    for lbl_file in sorted(train_lbl_dir.glob("*.txt")):
        with open(lbl_file) as f:
            for line in f:
                parts = line.strip().split()
                if parts:
                    instance_counts_after[int(parts[0])] += 1

    print("\n  Train class instance counts AFTER oversampling:")
    for cid in range(NUM_CLASSES):
        print(f"    {cid:2d} ({CLASS_NAMES[cid]:25s}): {instance_counts_after.get(cid, 0):6d} instances")


# ──────────────────────────────────────────────────────────────────────
# STEP 5: Write data.yaml
# ──────────────────────────────────────────────────────────────────────
def write_data_yaml():
    yaml_path = OUTPUT / "data.yaml"
    lines = [
        f"path: {OUTPUT.resolve()}",
        "train: train/images",
        "val: val/images",
        "test: test/images",
        "",
        f"nc: {NUM_CLASSES}",
        "names:",
    ]
    for cid in range(NUM_CLASSES):
        lines.append(f"  {cid}: {CLASS_NAMES[cid]}")
    lines.append("")

    with open(yaml_path, "w") as f:
        f.write("\n".join(lines))

    print(f"  Wrote {yaml_path}")


# ──────────────────────────────────────────────────────────────────────
# STEP 6: Print verification stats
# ──────────────────────────────────────────────────────────────────────
def verify_splits():
    print("\n" + "=" * 70)
    print("VERIFICATION")
    print("=" * 70)

    for split in ["train", "val", "test"]:
        img_dir = OUTPUT / split / "images"
        lbl_dir = OUTPUT / split / "labels"
        n_imgs = len(list(img_dir.glob("*")))
        n_lbls = len(list(lbl_dir.glob("*.txt")))

        # Count instances per class
        counts = Counter()
        for lbl_file in sorted(lbl_dir.glob("*.txt")):
            with open(lbl_file) as f:
                for line in f:
                    parts = line.strip().split()
                    if parts:
                        counts[int(parts[0])] += 1

        total_instances = sum(counts.values())
        print(f"\n  {split.upper()}: {n_imgs} images, {n_lbls} label files, "
              f"{n_imgs - n_lbls} background, {total_instances} total annotations")
        for cid in range(NUM_CLASSES):
            print(f"    {cid:2d} ({CLASS_NAMES[cid]:25s}): {counts.get(cid, 0):6d}")


# ──────────────────────────────────────────────────────────────────────
# STEP 7: Cleanup source folders
# ──────────────────────────────────────────────────────────────────────
def cleanup():
    print("\n" + "=" * 70)
    print("CLEANUP — removing source folders")
    print("=" * 70)
    for d in CLEANUP_DIRS:
        if d.exists():
            shutil.rmtree(d)
            print(f"  Removed: {d}")
        else:
            print(f"  Already gone: {d}")


# ──────────────────────────────────────────────────────────────────────
# MAIN
# ──────────────────────────────────────────────────────────────────────
def main():
    print("=" * 70)
    print("STEP 1: Collecting all image-label pairs")
    print("=" * 70)
    pairs = collect_all_pairs()

    print("\n" + "=" * 70)
    print("STEP 2: Stratified split (70/15/15)")
    print("=" * 70)
    splits = stratified_split(pairs)
    for s, items in splits.items():
        print(f"  {s}: {len(items)} images")

    print("\n" + "=" * 70)
    print("STEP 3: Copying files into DATASET/")
    print("=" * 70)
    if OUTPUT.exists():
        print(f"  Removing existing {OUTPUT} ...")
        shutil.rmtree(OUTPUT)
    copy_split(splits)

    print("\n" + "=" * 70)
    print("STEP 4: Oversampling rare classes in train")
    print("=" * 70)
    oversample_train()

    print("\n" + "=" * 70)
    print("STEP 5: Writing data.yaml")
    print("=" * 70)
    write_data_yaml()

    verify_splits()

    print("\n" + "=" * 70)
    print("STEP 6: Cleanup source folders")
    print("=" * 70)
    cleanup()

    print("\n" + "=" * 70)
    print("ALL DONE!")
    print("=" * 70)


if __name__ == "__main__":
    main()
