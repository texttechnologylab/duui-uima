import hashlib
from pathlib import Path
import tempfile
import urllib.request
import zipfile


MODEL_VERSION = "10g-onnx-v0.7"
MODEL_PATH = Path(__file__).resolve().parent / "scrfd_10g_bnkps.onnx"
MODEL_SHA256 = "5838f7fe053675b1c7a08b633df49e7af5495cee0493c7dcf6697200b85b5b91"
MODEL_SOURCE = "https://github.com/deepinsight/insightface/releases/download/v0.7/antelopev2.zip"
ARCHIVE_SHA256 = "8e182f14fc6e80b3bfa375b33eb6cff7ee05d8ef7633e738d1c89021dcf0c5c5"
MODEL_MEMBER = "antelopev2/scrfd_10g_bnkps.onnx"


def download_model():
    if MODEL_PATH.exists():
        data = MODEL_PATH.read_bytes()
    else:
        with tempfile.TemporaryFile() as archive:
            digest = hashlib.sha256()
            with urllib.request.urlopen(MODEL_SOURCE, timeout=120) as response:
                while chunk := response.read(1024 * 1024):
                    archive.write(chunk)
                    digest.update(chunk)
            if digest.hexdigest() != ARCHIVE_SHA256:
                raise RuntimeError("InsightFace model archive checksum does not match")
            archive.seek(0)
            with zipfile.ZipFile(archive) as models:
                data = models.read(MODEL_MEMBER)
    if hashlib.sha256(data).hexdigest() != MODEL_SHA256:
        raise RuntimeError("SCRFD model checksum does not match")
    MODEL_PATH.write_bytes(data)


if __name__ == "__main__":
    download_model()
