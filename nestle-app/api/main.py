import csv
import io
import uuid
from typing import Dict, Optional

from fastapi import FastAPI, File, Form, UploadFile
from fastapi.responses import StreamingResponse
from fastapi.middleware.cors import CORSMiddleware

from schemas import (
    BoundingBox,
    BatchPredictionResponse,
    HealthResponse,
    ImageResult,
    SinglePredictionResponse,
)
from inference import CLASS_NAMES, get_model, run_batch, run_single

# ── App init ──────────────────────────────────────────────────────────────────
app = FastAPI(
    title="Nestle Product Detection API",
    description="YOLO26m-based object detection for 13 Nestle product classes.",
    version="1.0.0",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

# In-memory CSV cache (token → csv bytes)
_csv_cache: Dict[str, bytes] = {}


# ── Health ─────────────────────────────────────────────────────────────────────
@app.get("/health", response_model=HealthResponse, tags=["Health"])
async def health():
    model = get_model()
    return HealthResponse(
        status="ok",
        model_loaded=model is not None,
        num_classes=len(CLASS_NAMES),
        class_names=list(CLASS_NAMES.values()),
    )


# ── Single image prediction ────────────────────────────────────────────────────
@app.post("/predict/single", response_model=SinglePredictionResponse, tags=["Inference"])
async def predict_single(
    image: UploadFile = File(..., description="Image file (jpg/png)"),
    label: Optional[UploadFile] = File(default=None, description="YOLO label .txt (optional)"),
    conf: float = Form(default=0.25, ge=0.05, le=0.95, description="Confidence threshold"),
):
    image_bytes = await image.read()
    label_bytes = await label.read() if label else None

    result = run_single(image_bytes, label_bytes, conf_threshold=conf)

    return SinglePredictionResponse(
        predictions=[BoundingBox(**p) for p in result["predictions"]],
        ground_truth=[BoundingBox(**g) for g in result["ground_truth"]],
        class_counts=result["class_counts"],
        total_objects=result["total_objects"],
        annotated_image_base64=result["annotated_image_base64"],
    )


# ── Batch prediction ───────────────────────────────────────────────────────────
@app.post("/predict/batch", response_model=BatchPredictionResponse, tags=["Inference"])
async def predict_batch(
    images: list[UploadFile] = File(..., description="Multiple image files"),
    conf: float = Form(default=0.25, ge=0.05, le=0.95, description="Confidence threshold"),
):
    image_list = []
    for img_file in images:
        data = await img_file.read()
        image_list.append((img_file.filename, data))

    raw_results = run_batch(image_list, conf_threshold=conf)

    # Build summary
    summary: Dict[str, int] = {}
    for r in raw_results:
        for cls, cnt in r.get("class_counts", {}).items():
            summary[cls] = summary.get(cls, 0) + cnt

    # Build CSV
    all_classes = list(CLASS_NAMES.values())
    csv_buf = io.StringIO()
    writer = csv.writer(csv_buf)
    writer.writerow(["filename", "total_objects"] + all_classes)
    for r in raw_results:
        row = [r["filename"], r["total_objects"]]
        row += [r.get("class_counts", {}).get(c, 0) for c in all_classes]
        writer.writerow(row)
    # summary row
    writer.writerow(["TOTAL", sum(summary.values())] + [summary.get(c, 0) for c in all_classes])

    token = str(uuid.uuid4())
    _csv_cache[token] = csv_buf.getvalue().encode()

    return BatchPredictionResponse(
        results=[
            ImageResult(
                filename=r["filename"],
                class_counts=r.get("class_counts", {}),
                total_objects=r.get("total_objects", 0),
            )
            for r in raw_results
        ],
        summary=summary,
        csv_download_token=token,
    )


# ── CSV download ───────────────────────────────────────────────────────────────
@app.get("/report/{token}", tags=["Report"])
async def download_report(token: str):
    csv_bytes = _csv_cache.get(token)
    if csv_bytes is None:
        from fastapi import HTTPException
        raise HTTPException(status_code=404, detail="Report not found or expired.")
    return StreamingResponse(
        io.BytesIO(csv_bytes),
        media_type="text/csv",
        headers={"Content-Disposition": f"attachment; filename=batch_report_{token[:8]}.csv"},
    )
