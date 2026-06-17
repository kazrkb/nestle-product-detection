import cv2
import numpy as np
import base64
from pathlib import Path
from typing import List, Tuple, Optional
from ultralytics import YOLO

# ── Class config ──────────────────────────────────────────────────────────────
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

MODEL_PATH = Path(__file__).parent / "model" / "best.pt"

# Colors
GT_COLOR   = (0, 220, 0)    # green (BGR)
PRED_COLOR = (0, 0, 220)    # red   (BGR)

_model: Optional[YOLO] = None


def get_model() -> YOLO:
    global _model
    if _model is None:
        _model = YOLO(str(MODEL_PATH))
    return _model


# ── Label parsing ─────────────────────────────────────────────────────────────
def parse_yolo_label(label_bytes: bytes, img_w: int, img_h: int) -> List[dict]:
    """Parse raw YOLO label bytes → list of GT box dicts."""
    boxes = []
    for line in label_bytes.decode().splitlines():
        parts = line.strip().split()
        if len(parts) < 5:
            continue
        cid = int(parts[0])
        cx, cy, w, h = float(parts[1]), float(parts[2]), float(parts[3]), float(parts[4])
        x1 = (cx - w / 2) * img_w
        y1 = (cy - h / 2) * img_h
        x2 = (cx + w / 2) * img_w
        y2 = (cy + h / 2) * img_h
        boxes.append({
            "class_id": cid,
            "class_name": CLASS_NAMES.get(cid, str(cid)),
            "confidence": None,
            "bbox": [round(x1, 1), round(y1, 1), round(x2, 1), round(y2, 1)],
        })
    return boxes


# ── Drawing ───────────────────────────────────────────────────────────────────
def _draw_box(img: np.ndarray, x1: int, y1: int, x2: int, y2: int,
              label: str, color: Tuple[int, int, int], thickness: int = 3):
    h, w = img.shape[:2]
    font_scale = max(0.55, min(w, h) / 2500)
    font_thick = max(1, int(min(w, h) / 1200))
    cv2.rectangle(img, (x1, y1), (x2, y2), color, thickness)
    (tw, th), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, font_scale, font_thick)
    # background rect for label
    lbl_y1 = max(y1 - th - 10, 0)
    lbl_y2 = lbl_y1 + th + 8
    cv2.rectangle(img, (x1, lbl_y1), (x1 + tw + 6, lbl_y2), color, -1)
    cv2.putText(img, label, (x1 + 3, lbl_y2 - 4),
                cv2.FONT_HERSHEY_SIMPLEX, font_scale, (255, 255, 255), font_thick)
    return img


# ── Core inference ────────────────────────────────────────────────────────────
def run_single(
    image_bytes: bytes,
    label_bytes: Optional[bytes],
    conf_threshold: float = 0.25,
) -> dict:
    """Run inference on one image. Returns full result dict."""
    model = get_model()

    # Decode image
    nparr = np.frombuffer(image_bytes, np.uint8)
    img = cv2.imdecode(nparr, cv2.IMREAD_COLOR)
    if img is None:
        raise ValueError("Could not decode image")
    h, w = img.shape[:2]
    vis = img.copy()

    # ── GT boxes ──
    ground_truth = []
    if label_bytes:
        ground_truth = parse_yolo_label(label_bytes, w, h)
        for box in ground_truth:
            x1, y1, x2, y2 = [int(v) for v in box["bbox"]]
            _draw_box(vis, x1, y1, x2, y2,
                      f"GT: {box['class_name']}", GT_COLOR, thickness=3)

    # ── Predictions ──
    results = model.predict(img, imgsz=832, conf=conf_threshold, iou=0.5,
                            verbose=False, device="cpu")
    predictions = []
    class_counts: dict = {}

    if results and results[0].boxes is not None:
        boxes_t = results[0].boxes
        for i in range(len(boxes_t)):
            x1, y1, x2, y2 = boxes_t.xyxy[i].cpu().numpy().astype(int)
            conf = float(boxes_t.conf[i])
            cid = int(boxes_t.cls[i])
            cname = CLASS_NAMES.get(cid, str(cid))

            predictions.append({
                "class_id": cid,
                "class_name": cname,
                "confidence": round(conf, 4),
                "bbox": [float(x1), float(y1), float(x2), float(y2)],
            })
            class_counts[cname] = class_counts.get(cname, 0) + 1

            label = f"Pred: {cname} {conf:.2f}"
            _draw_box(vis, x1, y1, x2, y2, label, PRED_COLOR, thickness=2)

    # ── Encode annotated image to base64 ──
    _, buf = cv2.imencode(".jpg", vis, [cv2.IMWRITE_JPEG_QUALITY, 88])
    img_b64 = base64.b64encode(buf.tobytes()).decode()

    return {
        "predictions": predictions,
        "ground_truth": ground_truth,
        "class_counts": class_counts,
        "total_objects": len(predictions),
        "annotated_image_base64": img_b64,
    }


def run_batch(
    image_list: List[Tuple[str, bytes]],
    conf_threshold: float = 0.25,
) -> List[dict]:
    """Run inference on a list of (filename, bytes). No visualization."""
    model = get_model()
    results_out = []

    for filename, image_bytes in image_list:
        nparr = np.frombuffer(image_bytes, np.uint8)
        img = cv2.imdecode(nparr, cv2.IMREAD_COLOR)
        if img is None:
            results_out.append({
                "filename": filename,
                "class_counts": {},
                "total_objects": 0,
                "error": "Could not decode image",
            })
            continue

        preds = model.predict(img, imgsz=832, conf=conf_threshold, iou=0.5,
                              verbose=False, device="cpu")
        class_counts: dict = {}
        if preds and preds[0].boxes is not None:
            for cls_t in preds[0].boxes.cls.cpu().numpy().astype(int):
                cname = CLASS_NAMES.get(int(cls_t), str(cls_t))
                class_counts[cname] = class_counts.get(cname, 0) + 1

        results_out.append({
            "filename": filename,
            "class_counts": class_counts,
            "total_objects": sum(class_counts.values()),
        })

    return results_out
