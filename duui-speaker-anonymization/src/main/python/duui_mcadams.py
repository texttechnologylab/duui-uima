import base64
import binascii
import io
import logging
import os
from pathlib import Path

from fastapi import FastAPI, HTTPException, Response
from fastapi.responses import PlainTextResponse
from pydantic import BaseModel, ConfigDict, Field, ValidationError
from pydub import AudioSegment
from pydub.exceptions import CouldntDecodeError
import soundfile as sf

from anonymization.modules.mcadams import anonymize


logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)
ROOT = Path(__file__).resolve().parent
MODEL_SOURCE = (
    "https://github.com/Voice-Privacy-Challenge/Voice-Privacy-Challenge-2024/blob/"
    "0ef5506911ca6dd142b6f713adf328051879336d/anonymization/modules/mcadams/"
    "anonymise_dir_mcadams_rand_seed.py"
)
MAX_AUDIO_BYTES = int(os.environ.get("DUUI_SPEAKER_ANONYMIZATION_MAX_AUDIO_BYTES", 100 * 1024 * 1024))


class DUUIRequest(BaseModel):
    audio: str
    options: dict = Field(default_factory=dict)


class McAdamsOptions(BaseModel):
    mcadams_coefficient: float = Field(default=0.8, ge=0.5, le=0.9)


class DUUIResponse(BaseModel):
    model_config = ConfigDict(protected_namespaces=())
    original_text: str = ""
    anonymized_audio: str
    warning: str | None = None
    model_name: str = "mcadams"
    model_version: str = "1.0"
    model_source: str = MODEL_SOURCE


app = FastAPI(title="DUUI Speaker Anonymization - McAdams", version="1.0", docs_url="/api")


@app.get("/v1/health")
def health():
    return {"status": "ok", "backend": "mcadams", "device": "cpu"}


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
    return {"annotator_name": "DUUI Speaker Anonymization - McAdams", "version": "1.0",
            "implementation_lang": "Python"}


@app.post("/v1/process")
def process(request: DUUIRequest) -> DUUIResponse:
    try:
        options = McAdamsOptions.model_validate(request.options)
    except ValidationError as exc:
        raise HTTPException(400, "mcadams_coefficient must be a number between 0.5 and 0.9") from exc
    if not request.audio:
        return DUUIResponse(anonymized_audio="")
    if len(request.audio) > MAX_AUDIO_BYTES * 4 // 3 + 4:
        raise HTTPException(400, "Audio exceeds the configured byte limit")
    try:
        raw = base64.b64decode(request.audio, validate=True)
    except (binascii.Error, ValueError) as exc:
        raise HTTPException(400, "audio must be valid base64") from exc
    if len(raw) > MAX_AUDIO_BYTES:
        raise HTTPException(400, "Audio exceeds the configured byte limit")
    try:
        segment = AudioSegment.from_file(io.BytesIO(raw))
        wav = io.BytesIO()
        segment.export(wav, format="wav")
        wav.seek(0)
        samples, sample_rate = sf.read(wav, dtype="float64", always_2d=True)
    except (CouldntDecodeError, OSError, ValueError, RuntimeError) as exc:
        raise HTTPException(400, "audio must contain a supported audio file") from exc
    logger.info("McAdams: coefficient=%s sample_rate=%s channels=%s samples=%s",
                options.mcadams_coefficient, sample_rate, samples.shape[1], len(samples))
    try:
        output = anonymize(samples, sample_rate, options.mcadams_coefficient)
    except ValueError as exc:
        raise HTTPException(400, str(exc)) from exc
    buffer = io.BytesIO()
    sf.write(buffer, output, sample_rate, format="WAV", subtype="PCM_16")
    return DUUIResponse(anonymized_audio=base64.b64encode(buffer.getvalue()).decode("ascii"))
