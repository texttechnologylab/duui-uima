from functools import lru_cache
from threading import Lock

import numpy as np
from PIL import Image

from models.download_ultraface import MODEL_PATH, MODEL_SOURCE, MODEL_VERSION
from utils.ultraface_onnx import UltraFaceDetector
from utils.face_masks import redact_regions
from utils.redaction_service import RedactionRequest, create_app


detector_lock = Lock()


@lru_cache(maxsize=1)
def load_detector():
    return UltraFaceDetector(MODEL_PATH)


def redact_image(image: Image.Image, request: RedactionRequest) -> Image.Image:
    frame = np.array(image.convert("RGB"), copy=True)
    with detector_lock:
        boxes = load_detector().detect(frame, request.threshold)
    return redact_regions(frame, boxes, request)


app = create_app(
    redact_image,
    model_name="ultraface",
    model_version=MODEL_VERSION,
    model_source=MODEL_SOURCE,
)
