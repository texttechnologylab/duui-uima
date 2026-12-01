from functools import lru_cache
from threading import Lock

import numpy as np
from PIL import Image

from models.download_yunet import MODEL_PATH, MODEL_SOURCE, MODEL_VERSION
from utils.redaction_service import RedactionRequest, create_app
from utils.face_masks import redact_regions
from utils.yunet_onnx import YuNetDetector


detector_lock = Lock()


@lru_cache(maxsize=1)
def load_detector():
    return YuNetDetector(MODEL_PATH)


def redact_image(image: Image.Image, request: RedactionRequest) -> Image.Image:
    frame = np.array(image.convert("RGB"), copy=True)
    with detector_lock:
        boxes = load_detector().detect(frame, request.threshold)
    return redact_regions(frame, boxes, request)


app = create_app(
    redact_image,
    model_name="yunet",
    model_version=MODEL_VERSION,
    model_source=MODEL_SOURCE,
)
