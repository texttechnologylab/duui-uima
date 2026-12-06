"""Pinned source and checkpoint downloads for the voice-conversion images."""

import argparse
import hashlib
from pathlib import Path
import shutil
import tarfile
import tempfile
import urllib.request


KNN_REVISION = "c616845c4e309e24d5927f15adbdf277a3d65358"
FREEVC_REVISION = "60032a7b1b030831ae17a4b6959656d88df6cc9c"
FREEVC_WEIGHTS_REVISION = "f4edb1744332092e8fe6c840cc67d81d3d72a8f9"
OPENVOICE_REVISION = "74a1d147b17a8c3092dd5430504bd83ef6c7eb23"
OPENVOICE_WEIGHTS_REVISION = "f36e7edfe1684461a8343844af60babc2efbb727"
OPENVOICE_RELEASE = "https://huggingface.co/myshell-ai/OpenVoiceV2/resolve/" + OPENVOICE_WEIGHTS_REVISION + "/converter/"
KNN_RELEASE = "https://github.com/bshall/knn-vc/releases/download/v0.1/"
FREEVC_RELEASE = "https://huggingface.co/spaces/OlaWod/FreeVC/resolve/" + FREEVC_WEIGHTS_REVISION + "/"
SOURCES = {
    "openvoice": ("myshell-ai/OpenVoice", OPENVOICE_REVISION, "a0bc7e5b2968ab7f8898d237b2b36f7de46710cbc3901f97dff29781eeae8abd"),
    "knn_vc": ("bshall/knn-vc", KNN_REVISION, "0b71d050020e373c16a56d6f25425d8865777477bfc4aa17ff4f6a443e0a0f99"),
    "freevc": ("OlaWod/FreeVC", FREEVC_REVISION, "9bacfdf9bf5c83eef58808d8e3365c9698d0c50efaf3498ae90524f1d7ddfa6f"),
}
ASSETS = {
    "openvoice": [
        ("openvoice.pth", OPENVOICE_RELEASE + "checkpoint.pth",
         "9652c27e92b6b2a91632590ac9962ef7ae2b712e5c5b7f4c34ec55ee2b37ab9e"),
        ("openvoice-config.json", OPENVOICE_RELEASE + "config.json",
         "9dfff60350b8c63f2c664efd92a61b2516efb22671466960f0e5dfebd881fa47"),
    ],
    "common": [("WavLM-Large.pt", KNN_RELEASE + "WavLM-Large.pt",
                "6fb4b3c3e6aa567f0a997b30855859cb81528ee8078802af439f7b2da0bf100f")],
    "knn_vc": [("prematch_g_02500000.pt", KNN_RELEASE + "prematch_g_02500000.pt",
                "f924c7632c6eaf99004386d62293e124419e33582573552a6ae976eb88ed2dd5")],
    "freevc": [
        ("freevc.pth", FREEVC_RELEASE + "checkpoints/freevc.pth",
         "e2cc2d047f63b80d1d6780e37611cec11a01d597560393b1fe6118158b3bd47f"),
        ("speaker_encoder.pt", FREEVC_RELEASE + "speaker_encoder/ckpt/pretrained_bak_5805000.pt",
         "bc7ff82ef75becd495aab2ede3a8220da393a717f178ae9534df355a6173bbca"),
    ],
}


def download(url, target, expected):
    target.parent.mkdir(parents=True, exist_ok=True)
    if target.exists():
        with target.open("rb") as source:
            digest = hashlib.file_digest(source, "sha256").hexdigest()
        if digest != expected:
            raise RuntimeError(f"Checksum mismatch: {target.name}")
        return
    temporary = target.with_suffix(target.suffix + ".part")
    try:
        digest = hashlib.sha256()
        with urllib.request.urlopen(url, timeout=120) as response, temporary.open("wb") as output:
            while chunk := response.read(1024 * 1024):
                output.write(chunk)
                digest.update(chunk)
        if digest.hexdigest() != expected:
            raise RuntimeError(f"Checksum mismatch: {target.name}")
        temporary.replace(target)
    finally:
        temporary.unlink(missing_ok=True)


def install(backend, destination, source_dir):
    for filename, url, checksum in ASSETS[backend]:
        download(url, destination / filename, checksum)
    if backend != "common":
        repo, revision, checksum = SOURCES[backend]
        with tempfile.TemporaryDirectory() as temporary:
            temporary = Path(temporary)
            archive_path = temporary / "source.tar.gz"
            download(f"https://codeload.github.com/{repo}/tar.gz/{revision}", archive_path, checksum)
            with tarfile.open(archive_path) as archive:
                archive.extractall(temporary / "source", filter="data")
            extracted = next((temporary / "source").iterdir())
            shutil.copytree(extracted, source_dir, dirs_exist_ok=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("backend", choices=ASSETS)
    parser.add_argument("--destination", type=Path, default=Path("/opt/voice-models"))
    parser.add_argument("--source-dir", type=Path, default=Path("/opt/voice-code"))
    args = parser.parse_args()
    install(args.backend, args.destination, args.source_dir)
