import hashlib
from pathlib import Path
import urllib.request


MODEL_REVISION = "dffdddda9794a50607cba8f318507a28c1c27cab"
MODEL_VERSION = "rfb-640-" + MODEL_REVISION[:12]
MODEL_FILE = "version-RFB-640.onnx"
MODEL_PATH = Path(__file__).resolve().parent / MODEL_FILE
MODEL_SHA256 = "8f4c659275977e7a3bfbfa339a9c769ad793df50f9c0baa8c14b11baa1646430"
MODEL_SOURCE = (
    "https://github.com/Linzaer/Ultra-Light-Fast-Generic-Face-Detector-1MB/blob/"
    + MODEL_REVISION + "/models/onnx/" + MODEL_FILE
)
MODEL_URL = (
    "https://raw.githubusercontent.com/Linzaer/Ultra-Light-Fast-Generic-Face-Detector-1MB/"
    + MODEL_REVISION + "/models/onnx/" + MODEL_FILE
)


def download_model():
    if MODEL_PATH.exists():
        data = MODEL_PATH.read_bytes()
    else:
        with urllib.request.urlopen(MODEL_URL, timeout=60) as response:
            data = response.read()
    if hashlib.sha256(data).hexdigest() != MODEL_SHA256:
        raise RuntimeError("UltraFace model checksum does not match")
    MODEL_PATH.write_bytes(data)


if __name__ == "__main__":
    download_model()
