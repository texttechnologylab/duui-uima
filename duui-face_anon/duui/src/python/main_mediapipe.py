from threading import Lock
import logging

import mediapipe as mp
import numpy as np
from PIL import Image

from models.download_mediapipe import MODEL_PATH, MODEL_SOURCE, MODEL_VERSION
from utils.face_masks import redact_regions
from utils.device import graphics_gpu_available
from utils.redaction_service import RedactionRequest, create_app


logger = logging.getLogger(__name__)
detector_lock = Lock()
detector = None
detector_threshold = None
detector_device = None
gpu_failed = False


def load_detector(threshold=0.2):
    global detector, detector_threshold, detector_device, gpu_failed
    if detector is None or detector_threshold != threshold:
        def create(delegate):
            return mp.tasks.vision.FaceDetector.create_from_options(
                mp.tasks.vision.FaceDetectorOptions(
                    base_options=mp.tasks.BaseOptions(model_asset_path=str(MODEL_PATH), delegate=delegate),
                    running_mode=mp.tasks.vision.RunningMode.IMAGE,
                    min_detection_confidence=threshold,
                )
            )

        replacement = None
        if not gpu_failed and graphics_gpu_available():
            try:
                replacement = create(mp.tasks.BaseOptions.Delegate.GPU)
                detector_device = "gpu"
            except Exception:
                gpu_failed = True
                logger.warning("MediaPipe GPU initialization failed; using CPU", exc_info=True)
        if replacement is None:
            replacement = create(mp.tasks.BaseOptions.Delegate.CPU)
            detector_device = "cpu"
        if detector is not None:
            detector.close()
        detector = replacement
        detector_threshold = threshold
        logger.info("MediaPipe inference uses %s", detector_device)
    return detector


def redact_image(image: Image.Image, request: RedactionRequest) -> Image.Image:
    global detector, gpu_failed
    frame = np.array(image.convert("RGB"), copy=True)
    mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=frame)
    # Process video frames independently, as in the other backends.
    with detector_lock:
        try:
            result = load_detector(request.threshold).detect(mp_image)
        except Exception:
            if detector_device != "gpu":
                raise
            logger.warning("MediaPipe GPU inference failed; retrying on CPU", exc_info=True)
            gpu_failed = True
            detector.close()
            detector = None
            result = load_detector(request.threshold).detect(mp_image)
        boxes = [
            (face.bounding_box.origin_x, face.bounding_box.origin_y,
             face.bounding_box.width, face.bounding_box.height)
            for face in result.detections
        ]
    return redact_regions(frame, boxes, request)


app = create_app(
    redact_image,
    model_name="mediapipe",
    model_version=MODEL_VERSION,
    model_source=MODEL_SOURCE,
)
