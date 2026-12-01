import hashlib
from pathlib import Path
import urllib.request


MODEL_VERSION = "2023mar"
MODEL_REVISION = "f12e12798e8314f7c074a6656816c048dcc95b7a"
MODEL_FILE = "face_detection_yunet_2023mar.onnx"
MODEL_PATH = Path(__file__).resolve().parent / MODEL_FILE
MODEL_SHA256 = "8f2383e4dd3cfbb4553ea8718107fc0423210dc964f9f4280604804ed2552fa4"
MODEL_SOURCE = (
    "https://github.com/opencv/opencv_zoo/blob/" + MODEL_REVISION
    + "/models/face_detection_yunet/" + MODEL_FILE
)
MODEL_URL = (
    "https://media.githubusercontent.com/media/opencv/opencv_zoo/" + MODEL_REVISION
    + "/models/face_detection_yunet/" + MODEL_FILE
)


def download_model():
    if MODEL_PATH.exists():
        data = MODEL_PATH.read_bytes()
    else:
        with urllib.request.urlopen(MODEL_URL, timeout=60) as response:
            data = response.read()
    if hashlib.sha256(data).hexdigest() != MODEL_SHA256:
        raise RuntimeError("YuNet model checksum does not match")
    MODEL_PATH.write_bytes(data)


if __name__ == "__main__":
    download_model()
