from functools import lru_cache
from importlib.metadata import version
from threading import Lock

from deface.centerface import CenterFace, default_onnx_path
import onnx
from deface.deface import anonymize_frame
import numpy as np
from PIL import Image

from utils.redaction_service import RedactionRequest, create_app
from utils.device import OnnxSession


detector_lock = Lock()


@lru_cache(maxsize=1)
def load_detector():
    detector = CenterFace(backend="opencv")
    model = CenterFace.dynamicize_shapes(onnx.load(default_onnx_path))
    detector.sess = OnnxSession(model.SerializeToString())
    detector.backend = "onnxrt"
    return detector


def redact_image(image: Image.Image, request: RedactionRequest) -> Image.Image:
    frame = np.array(image.convert("RGB"), copy=True)
    with detector_lock:
        detections, _ = load_detector()(frame, threshold=request.threshold)
    anonymize_frame(
        detections, frame,
        mask_scale=request.mask_scale,
        replacewith={"blur": "blur", "black": "solid", "pixel": "mosaic"}[request.redact_type],
        ellipse=not request.boxes,
        draw_scores=False,
        replaceimg=None,
        mosaicsize=request.pixel,
    )
    return Image.fromarray(frame)


app = create_app(
    redact_image,
    model_name="deface",
    model_version=version("deface"),
    model_source="https://github.com/ORB-HD/deface",
)
