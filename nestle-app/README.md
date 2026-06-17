# Nestle Product Detector 🏭

YOLO26m-powered detection app for 13 Nestle product classes, built with FastAPI + Streamlit.

## 🚀 Quick Start (Docker Hub)

```bash
# Pull and run — no setup needed
docker compose up
```

Then open **http://localhost:8501** in your browser.

> Requires Docker + Docker Compose installed.

---

## Features

### 🔍 Single Image Mode
- Upload one image (jpg/png)
- Optionally upload a YOLO `.txt` label file for ground truth comparison
- Get an annotated image with:
  - 🟢 **Green boxes** = Ground truth
  - 🔴 **Red boxes** = Predictions + confidence scores
- Per-class product count table
- Full prediction detail table (class, confidence, bbox)

### 📦 Batch Mode
- Upload multiple images at once
- Get a summary table with per-image, per-class object counts
- Download a **CSV report** of all detections

### ⚙️ Settings
- Adjustable **confidence threshold** (0.10 – 0.90) via slider

---

## 13 Detected Classes

| ID | Class | ID | Class |
|---|---|---|---|
| 0 | magi_noodles | 7 | nescafe_coffee_single |
| 1 | mr_noodles | 8 | ama_coffee_single |
| 2 | chopstick_noodles | 9 | diploma_milk_box |
| 3 | nido_milk_packet | 10 | nido_milk_box |
| 4 | dano_milk_packet | 11 | dano_milk_box |
| 5 | diploma_milk_packet | 12 | marks_milk_box |
| 6 | marks_milk_packet | | |

---

## Architecture

```
┌──────────────────────┐      ┌───────────────────────┐
│   Streamlit UI       │─────▶│   FastAPI Backend     │
│   port 8501          │      │   port 8000           │
└──────────────────────┘      │   YOLO26m model       │
                              └───────────────────────┘
```

---

## API Endpoints

| Method | Path | Description |
|---|---|---|
| GET | `/health` | API + model status |
| POST | `/predict/single` | Single image inference |
| POST | `/predict/batch` | Batch inference |
| GET | `/report/{token}` | Download batch CSV |

Interactive docs: **http://localhost:8000/docs**

---

## Build & Push to Docker Hub (for developers)

```bash
cd nestle-app

# Build
docker build -t kazrkb/nestle-api:latest ./api
docker build -t kazrkb/nestle-ui:latest ./ui

# Login and push
docker login
docker push kazrkb/nestle-api:latest
docker push kazrkb/nestle-ui:latest
```

---

## Model

- Architecture: YOLO26m (pretrained on COCO, fine-tuned on Nestle dataset)
- Trained on 9,390 images (70/15/15 split with stratified sampling)
- Augmentations: Mosaic, Copy-Paste, MixUp, HSV jitter
- Val mAP50: **0.663** | mAP50-95: **0.446**
