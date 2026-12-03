import hashlib
from pathlib import Path
import urllib.request


MODEL_VERSION = "blaze_face_short_range-float16-v1"
MODEL_PATH = Path(__file__).resolve().parent / "blaze_face_short_range.tflite"
MODEL_SHA256 = "b4578f35940bf5a1a655214a1cce5cab13eba73c1297cd78e1a04c2380b0152f"
MODEL_SOURCE = (
    "https://storage.googleapis.com/mediapipe-models/face_detector/"
    "blaze_face_short_range/float16/1/blaze_face_short_range.tflite"
)


def download_model():
    if MODEL_PATH.exists():
        data = MODEL_PATH.read_bytes()
    else:
        with urllib.request.urlopen(MODEL_SOURCE, timeout=60) as response:
            data = response.read()
    if hashlib.sha256(data).hexdigest() != MODEL_SHA256:
        raise RuntimeError("MediaPipe model checksum does not match")
    MODEL_PATH.write_bytes(data)


if __name__ == "__main__":
    download_model()
