from pydantic import BaseModel
from typing import List, Dict, Optional


class BoundingBox(BaseModel):
    class_id: int
    class_name: str
    confidence: Optional[float] = None
    bbox: List[float]  # [x1, y1, x2, y2]


class SinglePredictionResponse(BaseModel):
    predictions: List[BoundingBox]
    ground_truth: List[BoundingBox]
    class_counts: Dict[str, int]
    total_objects: int
    annotated_image_base64: str


class ImageResult(BaseModel):
    filename: str
    class_counts: Dict[str, int]
    total_objects: int


class BatchPredictionResponse(BaseModel):
    results: List[ImageResult]
    summary: Dict[str, int]
    csv_download_token: str


class HealthResponse(BaseModel):
    status: str
    model_loaded: bool
    num_classes: int
    class_names: List[str]
