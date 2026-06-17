"""
Generate side-by-side Ground Truth and Prediction images for the report.
- Ground Truth: draws bounding boxes from YOLO label .txt files with class names (green)
- Prediction:   loads the trained model, runs inference, draws boxes in magenta with class names
"""

import cv2
import os
from ultralytics import YOLO

# ── Paths ──────────────────────────────────────────────────────────────────────
PROJECT   = "/home/rakib/Desktop/OFFICE/Projects/Nestle"
WEIGHTS   = os.path.join(PROJECT, "output/train_results/yolo26m-run/weights/best.pt")
IMG_DIR   = os.path.join(PROJECT, "DATASET/test/images")
LBL_DIR   = os.path.join(PROJECT, "DATASET/test/labels")
OUT_DIR   = os.path.join(PROJECT, "figures")
os.makedirs(OUT_DIR, exist_ok=True)

# ── Class names (from data.yaml) ──────────────────────────────────────────────
CLASS_NAMES = {
    0: "Maggi Noodles",
    1: "Mr. Noodles",
    2: "Chopstick Noodles",
    3: "Nido Milk Packet",
    4: "Dano Milk Packet",
    5: "Diploma Milk Packet",
    6: "Marks Milk Packet",
    7: "Nescafe Coffee",
    8: "AMA Coffee",
    9: "Diploma Milk Box",
    10: "Nido Milk Box",
    11: "Dano Milk Box",
    12: "Marks Milk Box",
}

# ── Images to process ─────────────────────────────────────────────────────────
IMAGES = [
    "4To79vUhgKp2nlo27SXW.jpg",
    "02XzDPXxd5KRCIH1V9az.jpg",
    "XP2e5qPR1bkplCzq8KeW.jpg",
]

# ── Colours (BGR) ─────────────────────────────────────────────────────────────
GT_COLOR   = (0, 255, 0)        # Green for ground truth
PRED_COLOR = (255, 0, 255)      # Magenta for predictions

# ── Load YOLO model ───────────────────────────────────────────────────────────
print("Loading model …")
model = YOLO(WEIGHTS)
print("Model loaded ✓")

# ── Helper: draw boxes ────────────────────────────────────────────────────────
def draw_boxes(img, boxes, color, thickness=3, font_scale=0.7):
    """
    boxes: list of (cls_id, x1, y1, x2, y2)   – pixel coords
    """
    for cls_id, x1, y1, x2, y2 in boxes:
        cv2.rectangle(img, (x1, y1), (x2, y2), color, thickness)
        label = CLASS_NAMES.get(cls_id, str(cls_id))
        # Background rectangle for text
        (tw, th), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, font_scale, 2)
        cv2.rectangle(img, (x1, y1 - th - 8), (x1 + tw + 4, y1), color, -1)
        cv2.putText(img, label, (x1 + 2, y1 - 5),
                    cv2.FONT_HERSHEY_SIMPLEX, font_scale, (255, 255, 255), 2)
    return img

def draw_bright_text(img, text):
    font = cv2.FONT_HERSHEY_SIMPLEX
    scale = 5.5
    thick = 12
    pos = (40, 160)
    # Massive Black border for ultimate visibility
    cv2.putText(img, text, pos, font, scale, (0, 0, 0), thick + 15)
    # Bright Yellow fill
    cv2.putText(img, text, pos, font, scale, (0, 255, 255), thick)

for img_name in IMAGES:
    img_path = os.path.join(IMG_DIR, img_name)
    lbl_path = os.path.join(LBL_DIR, img_name.rsplit(".", 1)[0] + ".txt")

    img = cv2.imread(img_path)
    if img is None:
        print(f"⚠  Could not read {img_path}")
        continue
    h, w = img.shape[:2]

    # ── Ground Truth ──────────────────────────────────────────────────────────
    gt_img  = img.copy()
    gt_boxes = []
    if os.path.exists(lbl_path):
        with open(lbl_path) as f:
            for line in f:
                parts = line.strip().split()
                if len(parts) < 5:
                    continue
                cls_id = int(parts[0])
                xc, yc, bw, bh = map(float, parts[1:5])
                x1 = int((xc - bw / 2) * w)
                y1 = int((yc - bh / 2) * h)
                x2 = int((xc + bw / 2) * w)
                y2 = int((yc + bh / 2) * h)
                gt_boxes.append((cls_id, x1, y1, x2, y2))
    gt_img = draw_boxes(gt_img, gt_boxes, GT_COLOR)
    draw_bright_text(gt_img, f"GT Count: {len(gt_boxes)}")
    gt_out = os.path.join(OUT_DIR, f"gt_{img_name}")
    cv2.imwrite(gt_out, gt_img)
    print(f"✓ Saved GT  → {gt_out}")

    # ── Prediction ────────────────────────────────────────────────────────────
    pred_img = img.copy()
    results  = model.predict(img_path, imgsz=832, conf=0.25, verbose=False)
    pred_boxes = []
    for r in results:
        for box in r.boxes:
            cls_id = int(box.cls[0])
            x1, y1, x2, y2 = map(int, box.xyxy[0].tolist())
            pred_boxes.append((cls_id, x1, y1, x2, y2))
    pred_img = draw_boxes(pred_img, pred_boxes, PRED_COLOR)
    draw_bright_text(pred_img, f"Detection Count: {len(pred_boxes)}")
    pred_out = os.path.join(OUT_DIR, f"pred_{img_name}")
    cv2.imwrite(pred_out, pred_img)
    print(f"✓ Saved Pred → {pred_out}")

print("\nDone! All images saved to figures/")
