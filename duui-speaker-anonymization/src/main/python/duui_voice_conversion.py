import base64
import binascii
import gc
import hashlib
import io
import logging
import math
import os
from pathlib import Path
from threading import Lock

from fastapi import FastAPI, HTTPException, Response
from fastapi.responses import PlainTextResponse
import numpy as np
from pydantic import BaseModel, ConfigDict, Field, ValidationError
from pydub import AudioSegment
from pydub.exceptions import CouldntDecodeError
from scipy.signal import resample_poly
import soundfile as sf
import torch

from voice_runtime import BACKEND, MODELS, SAMPLE_RATE, load_model


logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)
ROOT = Path(__file__).resolve().parent
VERSIONS = {"knn_vc": "v0.1-c616845c4e30", "freevc": "16k-60032a7b1b03", "openvoice": "v2-74a1d147b17a"}
SOURCES = {"knn_vc": "https://github.com/bshall/knn-vc", "freevc": "https://github.com/OlaWod/FreeVC",
           "openvoice": "https://github.com/myshell-ai/OpenVoice"}
MAX_AUDIO_BYTES = int(os.environ.get("DUUI_SPEAKER_ANONYMIZATION_MAX_AUDIO_BYTES", 100 * 1024 * 1024))
lock = Lock()
model = None
gpu_failed = False


class DUUIRequest(BaseModel):
    audio: str
    options: dict = Field(default_factory=dict)


class VoiceOptions(BaseModel):
    reference_audio: str | None = None
    seed: int = Field(default=0, ge=0, le=2**32 - 1)
    knn_topk: int = Field(default=4, ge=1, le=16)


class DUUIResponse(BaseModel):
    model_config = ConfigDict(protected_namespaces=())
    original_text: str = ""
    anonymized_audio: str
    warning: str | None = None
    model_name: str = BACKEND
    model_version: str = VERSIONS[BACKEND]
    model_source: str = SOURCES[BACKEND]


app = FastAPI(title="DUUI Speaker Anonymization - " + BACKEND, version="1.0", docs_url="/api")


@app.get("/v1/health")
def health():
    return {"status": "ok", "backend": BACKEND, "device": model.device if model else "unloaded"}


@app.get("/v1/details/input_output")
def input_output():
    return {"inputs": [], "outputs": ["org.texttechnologylab.annotation.model.MetaData"]}


@app.get("/v1/typesystem")
def typesystem():
    return Response(ROOT.joinpath("typesystem.xml").read_bytes(), media_type="application/xml")


@app.get("/v1/communication_layer", response_class=PlainTextResponse)
def communication_layer():
    return ROOT.joinpath("communication.lua").read_text()


@app.get("/v1/documentation")
def documentation():
    return {"annotator_name": "DUUI Speaker Anonymization - " + BACKEND,
            "version": "1.0", "implementation_lang": "Python"}


def decode(audio):
    if len(audio) > MAX_AUDIO_BYTES * 4 // 3 + 4:
        raise HTTPException(400, "Audio exceeds the configured byte limit")
    try:
        raw = base64.b64decode(audio, validate=True)
    except (binascii.Error, ValueError) as exc:
        raise HTTPException(400, "audio must be valid base64") from exc
    if len(raw) > MAX_AUDIO_BYTES:
        raise HTTPException(400, "Audio exceeds the configured byte limit")
    try:
        segment = AudioSegment.from_file(io.BytesIO(raw))
        buffer = io.BytesIO()
        segment.export(buffer, format="wav")
        buffer.seek(0)
        samples, rate = sf.read(buffer, dtype="float32", always_2d=True)
    except (CouldntDecodeError, OSError, ValueError, RuntimeError) as exc:
        raise HTTPException(400, "audio must contain a supported audio file") from exc
    if not np.all(np.isfinite(samples)):
        raise HTTPException(400, "Audio samples must be finite")
    return samples, rate


def resample(samples, source, target):
    if source == target:
        return samples
    divisor = math.gcd(source, target)
    return resample_poly(samples, target // divisor, source // divisor, axis=0).astype(np.float32)


def convert(samples, rate, reference, reference_id, options):
    global model, gpu_failed
    if model is None:
        device = "cpu"
        if not gpu_failed and torch.cuda.is_available():
            device = "cuda"
        try:
            model = load_model(device)
        except RuntimeError:
            if device != "cuda":
                raise
            logger.warning("GPU initialization failed; using CPU", exc_info=True)
            gpu_failed = True
            gc.collect()
            torch.cuda.empty_cache()
            model = load_model("cpu")
        logger.info("%s inference uses %s", BACKEND, model.device)
    torch.manual_seed(options.seed)
    try:
        model.prepare_reference(reference, reference_id)
        internal = resample(samples, rate, SAMPLE_RATE)
        output = np.zeros_like(internal)
        # Bound encoder and nearest-neighbour memory for long recordings.
        chunk_size, overlap = 8 * SAMPLE_RATE, SAMPLE_RATE // 10
        for channel in range(internal.shape[1]):
            weights = np.zeros(len(internal), dtype=np.float32)
            for start in range(0, len(internal), chunk_size - overlap):
                end = min(start + chunk_size, len(internal))
                chunk = internal[start:end, channel]
                if np.max(np.abs(chunk), initial=0) < 1e-8:
                    continue
                padded = np.pad(chunk, (0, max(0, SAMPLE_RATE // 5 - len(chunk))))
                converted = model.convert(padded, options.knn_topk)
                converted = np.pad(converted, (0, max(0, len(chunk) - len(converted))))[:len(chunk)]
                window = np.ones(len(chunk), dtype=np.float32)
                fade = min(overlap, len(chunk))
                if start:
                    window[:fade] *= np.linspace(0, 1, fade)
                if end < len(internal):
                    window[-fade:] *= np.linspace(1, 0, fade)
                output[start:end, channel] += converted * window
                weights[start:end] += window
            output[:, channel] /= np.maximum(weights, 1e-8)
        output = resample(output, SAMPLE_RATE, rate)
        output = np.pad(output, ((0, max(0, len(samples) - len(output))), (0, 0)))[:len(samples)]
        if not np.all(np.isfinite(output)):
            raise RuntimeError("Voice conversion produced non-finite audio")
        output /= max(1.0, float(np.max(np.abs(output), initial=0)))
        return output
    except RuntimeError:
        if model.device != "cuda":
            raise
        logger.warning("GPU inference failed; retrying on CPU", exc_info=True)
        model = None
        gpu_failed = True
        gc.collect()
        torch.cuda.empty_cache()
        return convert(samples, rate, reference, reference_id, options)


@app.post("/v1/process")
def process(request: DUUIRequest) -> DUUIResponse:
    try:
        options = VoiceOptions.model_validate(request.options)
    except ValidationError as exc:
        raise HTTPException(400, "Invalid reference_audio, seed or knn_topk") from exc
    if not request.audio:
        return DUUIResponse(anonymized_audio="")
    samples, rate = decode(request.audio)
    if options.reference_audio:
        reference, reference_rate = decode(options.reference_audio)
    else:
        reference, reference_rate = sf.read(MODELS / "reference.wav", dtype="float32", always_2d=True)
    if not 0.25 <= len(reference) / reference_rate <= 60 or np.max(np.abs(reference), initial=0) < 1e-5:
        raise HTTPException(400, "Reference audio must contain 0.25 to 60 seconds of non-silent audio")
    reference = resample(reference.mean(axis=1), reference_rate, SAMPLE_RATE)
    reference_id = hashlib.sha256(reference.tobytes()).hexdigest()
    with lock:
        if len(samples) and np.any(samples):
            output = convert(samples, rate, reference, reference_id, options)
        else:
            output = samples
    buffer = io.BytesIO()
    sf.write(buffer, output, rate, format="WAV", subtype="PCM_16")
    return DUUIResponse(anonymized_audio=base64.b64encode(buffer.getvalue()).decode("ascii"))
