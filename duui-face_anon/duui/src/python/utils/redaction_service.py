from __future__ import annotations

import base64
from io import BytesIO
import logging
from pathlib import Path
from typing import List, Literal, Optional

from fastapi import FastAPI, Response
from fastapi.responses import PlainTextResponse
from PIL import Image
from pydantic import BaseModel, Field

from utils.types import DUUIResponse, ImageType, VideoType
from utils.video import process_video


logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)
resources = Path(__file__).resolve().parent.parent / "resources"
typesystem = (resources / "typesystem_face_anon.xml").read_bytes()
communication = (resources / "communication.lua").read_text(encoding="utf-8")
# Redaction backends use the same Lua script with a different default mode.
communication = communication.replace('anon_type = "single_align"', 'anon_type = "redact"')


class RedactionRequest(BaseModel):
    images: List[ImageType] = Field(default_factory=list)
    videos: List[VideoType] = Field(default_factory=list)
    anon_type: Literal["redact"] = "redact"
    redact_type: Literal["blur", "black", "pixel"] = "blur"
    face_type: Literal["full_face"] = "full_face"
    pixel: int = Field(default=16, ge=1)
    threshold: float = Field(default=0.2, ge=0, le=1)
    mask_scale: float = Field(default=1.3, ge=1)
    boxes: bool = False
    vis_input: bool = False
    height: Optional[int] = Field(default=None, gt=0)
    width: Optional[int] = Field(default=None, gt=0)
    sampling_mode: Literal["uniform", "adaptive"] = "uniform"
    frame_interval: int = Field(default=1, ge=1)
    segment_duration: float = Field(default=10.0, gt=0)
    representative_frames: int = Field(default=5, ge=1)


def create_app(redact_image, model_name: str, model_version: str, model_source: str) -> FastAPI:
    app = FastAPI(
        title="duui-face_anon (" + model_name + ")",
        version="0.2",
        docs_url="/api",
        redoc_url=None,
    )

    @app.get("/v1/typesystem")
    def get_typesystem() -> Response:
        return Response(content=typesystem, media_type="application/xml")

    @app.get("/v1/communication_layer", response_class=PlainTextResponse)
    def get_communication_layer() -> str:
        return communication

    @app.get("/v1/details/input_output")
    def get_input_output():
        annotations = [
            "org.texttechnologylab.annotation.type.Image",
            "org.texttechnologylab.annotation.type.Video",
        ]
        return {"inputs": annotations, "outputs": annotations}

    @app.post("/v1/process", response_model=DUUIResponse)
    def post_process(request: RedactionRequest) -> DUUIResponse:
        try:
            if not request.images and not request.videos:
                raise ValueError("No images or videos provided")

            output_images = []
            output_videos = []
            for image in request.images:
                with Image.open(BytesIO(base64.b64decode(image.src, validate=True))) as source:
                    source = source.convert("RGB")
                    size = (request.width or source.width, request.height or source.height)
                    if source.size != size:
                        source = source.resize(size, Image.Resampling.LANCZOS)
                    output = redact_image(source, request)
                    if request.vis_input:
                        comparison = Image.new("RGB", (source.width + output.width, output.height))
                        comparison.paste(output, (0, 0))
                        comparison.paste(source, (output.width, 0))
                        output = comparison
                    buffer = BytesIO()
                    output.save(buffer, format="PNG")
                output_images.append(ImageType(
                    src=base64.b64encode(buffer.getvalue()).decode("ascii"),
                    height=output.height, width=output.width,
                    begin=image.begin, end=image.end,
                ))

            for video in request.videos:
                result = process_video(
                    video_base64=video.src,
                    frame_interval=request.frame_interval,
                    process_frame=lambda frame: redact_image(frame, request),
                    sampling_mode=request.sampling_mode,
                    segment_duration=request.segment_duration,
                    representative_frames=request.representative_frames,
                )
                output_videos.append(VideoType(
                    src=result["src"], length=result["length"], fps=result["fps"],
                    begin=video.begin, end=video.end,
                ))

            errors = ["vis_input is ignored for video output."] if request.videos and request.vis_input else []
            return DUUIResponse(
                output_images=output_images, output_videos=output_videos, out_errors=errors,
                model_name=model_name,
                model_version=model_version,
                model_source=model_source,
            )
        except Exception as exc:
            logger.exception("Face redaction failed")
            return DUUIResponse(output_images=[], output_videos=[], out_errors=[str(exc)])

    return app
