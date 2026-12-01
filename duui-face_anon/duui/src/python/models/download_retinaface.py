import hashlib
from pathlib import Path
import urllib.request


MODEL_VERSION = "resnet50-onnx-v1.0"
MODEL_PATH = Path(__file__).resolve().parent / "retinaface.onnx"
MODEL_SHA256 = "45d02defc4737b382691a52fc2bb49b984420dcbd26ee6ab9a8343c667d228f7"
MODEL_SOURCE = (
    "https://github.com/serengil/deepface_models/releases/download/v1.0/retinaface.onnx"
)


def download_model():
    if MODEL_PATH.exists():
        data = MODEL_PATH.read_bytes()
    else:
        with urllib.request.urlopen(MODEL_SOURCE, timeout=120) as response:
            data = response.read()
    if hashlib.sha256(data).hexdigest() != MODEL_SHA256:
        raise RuntimeError("RetinaFace model checksum does not match")
    MODEL_PATH.write_bytes(data)


if __name__ == "__main__":
    download_model()
