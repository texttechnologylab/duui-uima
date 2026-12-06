from __future__ import annotations

import base64
from collections import OrderedDict
from io import BytesIO
import logging
import threading
import time
from typing import Optional, Dict, List

from pydantic import BaseModel
import face_alignment
import torch
import gc


from fastapi.encoders import jsonable_encoder
from PIL import Image
from transformers import CLIPImageProcessor, CLIPVisionModel
from fastapi import FastAPI, Response
from fastapi.responses import JSONResponse
from fastapi.exceptions import RequestValidationError
from starlette.responses import JSONResponse, PlainTextResponse
from diffusers import AutoencoderKL, DDPMScheduler
from custom_referencenet.referencenet.referencenet_unet_2d_condition import (
    ReferenceNetModel,
)
from custom_referencenet.referencenet.unet_2d_condition import UNet2DConditionModel
from custom_referencenet.referencenet.pipeline_referencenet import (
    StableDiffusionReferenceNetPipeline,
)
from utils.anonymize_faces_in_image import anonymize_faces_in_image
from utils.redact_faces import redact_faces_in_image
from utils.types import ImageType, VideoType, DUUIResponse, DUUIRequest
from utils.video import process_video
from utils.device import torch_device




# --- duui communication classes
logger: Optional[logging.Logger] = None
device: Optional[torch.device] = None

# -- static typesystem --
typesystem_filename = 'resources/typesystem_face_anon.xml'
with open(typesystem_filename, 'rb') as f:
    typesystem = f.read()



# ===== All the different run options =====
def single_aligned_face(source_image,
                        inference_steps,
                        guidance_scale,
                        anonymization_degree,
                        height,
                        width, vis_input, generator, pipe)-> Image:
    """

    :param source_image: image to be anonymized
    :param inference_steps: number of inference steps
    :param guidance_scale: the guidance scale
    :param anonymization_degree: degree of anonymization
    :param height: output image height
    :param width: input image height
    :param vis_input: weather to visualize input-output next to another


    :return: anonymized image
    """
    # generate an image that anonymizes faces

    with torch.no_grad():
        anon_image = pipe(
            source_image=source_image,
            conditioning_image=source_image,
            num_inference_steps=inference_steps,
            guidance_scale=guidance_scale,
            generator=generator,
            anonymization_degree=anonymization_degree,
            width=width,
            height=height,
        ).images[0]
        if vis_input:
            return combine_images([anon_image, source_image])

    return anon_image

def multiple_aligned_face(
        source_image,
        image_size,
        inference_steps,
        guidance_scale,
        anonymization_degree,
        generator,
        pipe,
        fa
)->Image:
    """

    :param source_image: image to be anonymized
    :param image_size: image resize
    :param inference_steps: number of inference steps
    :param guidance_scale:
    :param anonymization_degree:
    :return:
    """


    # generate an image that anonymizes faces
    anon_image = anonymize_faces_in_image(
        image=source_image,
        face_alignment=fa,
        pipe=pipe,
        generator=generator,
        face_image_size=image_size,
        num_inference_steps=inference_steps,
        guidance_scale=guidance_scale,
        anonymization_degree=anonymization_degree,
    )

    return anon_image

def swap_faces(
        source_image,
        conditioning_image,
        inference_steps,
        guidance_scale,
        anonymization_degree,
        width,
        height,
        vis_input,
        generator,
        pipe
):
    """

    :param source_image: image to be anonymized
    :param conditioning_image: face to swap with
    :param inference_steps: number of infrence steps
    :param guidance_scale: guidance scale
    :param anonymization_degree: degree of anonymization
    :param width: output image width (if not vis True)
    :param height: output image height (if not vis True)
    :param vis_input: weather to visualize input-output next to another
    :return:
    """""
    # generate an image that swaps faces
    with torch.no_grad():
        swap_image = pipe(
            source_image=source_image,
            conditioning_image=conditioning_image,
            num_inference_steps=inference_steps,
            guidance_scale=guidance_scale,
            generator=generator,
            anonymization_degree=anonymization_degree,
            width=width,
            height=height,
        ).images[0]
        if vis_input:
            return combine_images([swap_image, source_image])
    return swap_image


def redact_faces(
        source_image,
        image_size,
        redaction_method,
        blur_strength,
        pixel_size,
        vis_input,
        face_type
)->Image:
    """

    :param source_image: image to be redacted
    :param image_size: image size for resizing
    :param redaction_method: which method to choose
    :param blur_strength: blur strength for blurring
    :param pixel_size: pixel size for pixelation
    :param vis_input: weather to visualize input-output next to another

    :return:
    """
    redact_image = redact_faces_in_image(
        source_image=source_image,
        face_image_size=image_size,
        redaction_method=redaction_method,
        blur_strength=blur_strength,
        pixel_size=pixel_size,
        face_type=face_type
    )
    if vis_input:
        return combine_images([redact_image, source_image])
    return redact_image




# ===== Helper

def combine_images(images):
    """
    Combines images for comparison of input-output.

    :param images:
    :return: One larger image with both original images placed next to another.
    """
    # Get the total width and maximum height of all images

    total_width = sum(img.width for img in images)
    max_height = max(img.height for img in images)

    # Create a new image with the combined width and maximum height
    new_image = Image.new("RGB", (total_width, max_height))

    # Paste each image onto the new image horizontally
    x_offset = 0
    for img in images:
        new_image.paste(img, (x_offset, 0))
        x_offset += img.width

    return new_image


def pil_to_b64(image):
    buffer = BytesIO()
    image.save(buffer, format="PNG")
    return base64.b64encode(buffer.getvalue()).decode("utf-8")

def b64_to_pil(b64_str):
    img_bytes = base64.b64decode(b64_str)
    return Image.open(BytesIO(img_bytes)).convert("RGB")



def init():
    global logger, device

    logging.basicConfig(level=logging.DEBUG)
    logger = logging.getLogger(__name__)
    device = torch.device(torch_device())
    logger.info("Simple inference uses %s", device)




class _PipelineCache:
    """LRU cache of loaded pipelines that also unloads entries idle longer than their ``ttl`` seconds.

    ``ttl`` and ``maxsize`` come from the request (DUUI parameters ``model_ttl_seconds`` and
    ``model_cache_size``); the values of the latest request using a model apply to it.
    """

    def __init__(self) -> None:
        self._entries: OrderedDict[tuple, list] = OrderedDict()  # key -> [pipeline, last_used, ttl]
        self._lock = threading.RLock()
        self._sweeper: Optional[threading.Thread] = None

    def get(self, key: tuple, loader, ttl: int, maxsize: int):
        with self._lock:
            entry = self._entries.get(key)
            if entry is None:
                entry = [loader(), 0.0, ttl]
                self._entries[key] = entry
            while len(self._entries) > max(1, maxsize):
                old_key, _ = self._entries.popitem(last=False)
                logger.info("Unloading pipeline (cache full): %s", old_key)
                self._release()
            entry[1] = time.monotonic()
            entry[2] = ttl
            self._entries.move_to_end(key)
            self._start_sweeper()
            return entry[0]

    def evict_expired(self) -> None:
        now = time.monotonic()
        with self._lock:
            expired = [k for k, (_, last_used, ttl) in self._entries.items() if 0 < ttl < now - last_used]
            for key in expired:
                logger.info("Unloading pipeline (idle > %ds): %s", self._entries[key][2], key)
                del self._entries[key]
            if expired:
                self._release()

    def _next_interval(self) -> int:
        with self._lock:
            ttls = [ttl for _, _, ttl in self._entries.values() if ttl > 0]
        return min(60, max(1, min(ttls) // 2)) if ttls else 60

    def _start_sweeper(self) -> None:
        if self._sweeper is not None:
            return

        def run() -> None:
            while True:
                time.sleep(self._next_interval())
                try:
                    self.evict_expired()
                except Exception:
                    logger.exception("Pipeline TTL sweep failed")

        self._sweeper = threading.Thread(target=run, name="pipeline-ttl-sweeper", daemon=True)
        self._sweeper.start()

    @staticmethod
    def _release() -> None:
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()


_pipelines = _PipelineCache()


def load_pipeline(clip_model, diffusion_model, token, ttl, maxsize):
    """Return a cached ``(pipe, fa)`` tuple for the given models, loading it if needed."""
    def build(target_device):
        dtype = torch.float16 if target_device == "cuda" else torch.float32
        logger.info("Loading pipeline: clip_model=%s diffusion_model=%s", clip_model, diffusion_model)
        # SFD (likely best results, but slower)
        fa = face_alignment.FaceAlignment(
            face_alignment.LandmarksType.TWO_D, face_detector="sfd", device=target_device
        )
        face_model_id = "hkung/face-anon-simple"
        unet = UNet2DConditionModel.from_pretrained(
            face_model_id, subfolder="unet", use_safetensors=True, token=token, torch_dtype=dtype
        )
        referencenet = ReferenceNetModel.from_pretrained(
            face_model_id, subfolder="referencenet", use_safetensors=True, token=token, torch_dtype=dtype
        )
        conditioning_referencenet = ReferenceNetModel.from_pretrained(
            face_model_id, subfolder="conditioning_referencenet", use_safetensors=True, token=token, torch_dtype=dtype
        )
        vae = AutoencoderKL.from_pretrained(
            diffusion_model, subfolder="vae", use_safetensors=True,token=token, torch_dtype=dtype
        )
        scheduler = DDPMScheduler.from_pretrained(
            diffusion_model, subfolder="scheduler", use_safetensors=True, token=token)

        feature_extractor = CLIPImageProcessor.from_pretrained(
            clip_model, use_safetensors=True, token=token, torch_dtype=dtype
        )
        image_encoder = CLIPVisionModel.from_pretrained(
            clip_model, use_safetensors=True, token=token, torch_dtype=dtype
        )


        pipe = StableDiffusionReferenceNetPipeline(
            unet=unet,
            referencenet=referencenet,
            conditioning_referencenet=conditioning_referencenet,
            vae=vae,
            feature_extractor=feature_extractor,
            image_encoder=image_encoder,
            scheduler=scheduler,
        )
        pipe = pipe.to(target_device)
        return pipe, fa

    def load():
        target_device = torch_device()
        try:
            return build(target_device)
        except RuntimeError:
            if target_device == "cpu":
                raise
            logger.warning("Simple GPU initialization failed; retrying on CPU", exc_info=True)
            torch.cuda.empty_cache()
            return build("cpu")

    return _pipelines.get((clip_model, diffusion_model), load, ttl=ttl, maxsize=maxsize)


# === the container
init()

app = FastAPI(
    openapi_url="/openapi.json",
    docs_url="/api",
    redoc_url=None,
    terms_of_service="https://www.texttechnologylab.org/legal_notice/",
    title="duui-face_anon",
    description="Implementation of [WACV 2025] 'Face Anonymization Made Simple' for DUUI.",
    version="0.2",
    contact={
        "name": "Coco Sittardt, TTLab Team",
        "url": "https://texttechnologylab.org",
        "email": "sittardt@em.uni-frankfurt.de",
    },
    license_info={
        "name": "AGPL",
        "url": "http://www.gnu.org/licenses/agpl-3.0.en.html",
    },
)

@app.exception_handler(RequestValidationError)
async def validation_exception_handler(request, exc):
    errors = [
        f"{'.'.join(str(part) for part in error['loc'])}: "
        f"{error['msg']} ({error['type']})"
        for error in exc.errors()
    ]
    logger.error("Validation error on %s: %s", request.url, errors)
    return JSONResponse(
        status_code=422,
        content=jsonable_encoder(DUUIResponse(
            output_images=[],
            out_errors=errors,
        )),
    )
@app.get("/v1/details/input_output")
def get_input_output()-> JSONResponse:
    json_item = {
        "inputs" : [
            "org.texttechnologylab.annotation.type.Image",
            "org.texttechnologylab.annotation.type.Video",
        ],
        "outputs" : [
            "org.texttechnologylab.annotation.type.Image",
            "org.texttechnologylab.annotation.type.Video",
        ]
    }
    json_compatible_item_data = jsonable_encoder(json_item)
    return JSONResponse(content=json_compatible_item_data)


# Get typesystem of this annotator
@app.get("/v1/typesystem")
def get_typesystem() -> Response:
    return Response(
        content=typesystem,
        media_type="application/xml"
    )


# Load the Lua communication script
communication = "resources/communication.lua"
with open(communication, 'rb') as f:
    communication = f.read().decode("utf-8")

# Return Lua communication script
@app.get("/v1/communication_layer", response_class=PlainTextResponse)
def get_communication_layer() -> str:
    return communication

@app.post("/v1/process")
def post_process(request:DUUIRequest)-> DUUIResponse:
    """


    """
    logger.info(
        "Processing request: anon_type=%s, redact_type=%s, sampling_mode=%s, images=%d, videos=%d",
        request.anon_type,
        request.redact_type,
        request.sampling_mode,
        len(request.images),
        len(request.videos),
    )
    # the base selection between which anonymization is run
    anon_type = request.anon_type
    # the amount of anonymization
    anon_degree = request.anon_degree
    # input images
    images = request.images
    videos = request.videos
    # set if the anon_type is redaction, then can choose again between blur, black or pixel
    redact_type = request.redact_type
    face_type = request.face_type
    blur = request.blur
    pixel = request.pixel
    diffusion_model = request.diffusion_model
    clip_model = request.clip_model
    seed = request.seed
    guidance = request.guidance
    inference_steps = request.inference_steps
    vis_input = request.vis_input


    # swap needs default settings
    if anon_type == "swap":
        inference_steps = 200
        anon_degree = 0


    hf_token = request.hf_token


    output_images = []
    output_videos = []
    errors_out =[]
    try:
        if len(images) == 0 and len(videos) == 0:
            raise ValueError("No images or videos provided")
        if videos and anon_type == "swap":
            raise ValueError("Video input does not support anon_type=swap")
        if (images or videos) and anon_type != "redact" and hf_token == "None":
            raise ValueError("Please provide a hugging face token, to access the models.")
        if anon_type == "swap" and len(images) != 2:
            errors_out.append("To swap two faces an input of exactly two images is required.")
            raise ValueError(
                f"You have passed a total number of {len(images)} images. To swap you need to pass exactly 2.")
        requires_pipeline = anon_type != "redact" and (images or videos)
        pipe = fa = generator = None
        if requires_pipeline:
            pipe, fa = load_pipeline(
                clip_model, diffusion_model, hf_token,
                ttl=request.model_ttl_seconds, maxsize=request.model_cache_size,
            )
            generator = torch.Generator(device=pipe._execution_device).manual_seed(seed)
        # selection between the different anon types:
        # options: single_align, multiple_align, swap, redact

        for img in images:
            # these can be "None" and will then be set later in the loop, UNLESS predefined height / width is passed
            height = request.height
            width = request.width

            source_image = b64_to_pil(img.src)
            if height is None:
                height = source_image.height
            if width is None:
                width = source_image.width

            # forced resizing
            MAX_DIM = 768
            if height > MAX_DIM or width > MAX_DIM:
                errors_out.append(
                    f"Image with {height} x {width} was forcefully resized to be less than {MAX_DIM} x {MAX_DIM}.")
                scale = MAX_DIM / max(height, width)
                height = (int(height * scale)//8)*8
                width = (int(width * scale)//8)*8
                source_image = source_image.resize((width, height), Image.LANCZOS)

            # only one image
            if anon_type == "single_align":

                output = single_aligned_face(source_image, inference_steps=inference_steps,
                                             guidance_scale=guidance, anonymization_degree=anon_degree, height=height,
                                             width=width, vis_input=vis_input, generator=generator, pipe=pipe)

            elif anon_type == "multiple_align":
                if height != width:

                    errors_out.append("width != height")

                output = multiple_aligned_face(
                    source_image=source_image,
                    image_size=height,
                    inference_steps=inference_steps,
                    guidance_scale=guidance,
                    anonymization_degree=anon_degree,
                    generator=generator,
                    pipe=pipe,
                    fa=fa
                )


            elif anon_type == "swap":

                output = swap_faces(
                    source_image=b64_to_pil(images[0].src),
                    conditioning_image=b64_to_pil(images[1].src),
                    inference_steps=inference_steps,
                    guidance_scale=guidance,
                    anonymization_degree=anon_degree,
                    width=width,
                    height=height,
                    vis_input=vis_input,
                    generator=generator,
                    pipe=pipe
                )


            elif anon_type == "redact":
                if redact_type == "None":
                    errors_out.append("Redaction Type has not been set - using default (blur)")
                    redact_type="blur"
                if redact_type == "blur" and blur%2==0:
                    errors_out.append(f"The passed blur parameter ({blur}) was even. Setting to default 51.")
                    blur = 51

                output = redact_faces(
                    source_image=source_image,
                    image_size=height,
                    redaction_method=redact_type,
                    blur_strength=blur,
                    pixel_size=pixel,
                    vis_input=vis_input,
                    face_type=face_type,
                )

            else:
                raise ValueError(f"Unknown anon_type: {anon_type}")

            output_images.append(ImageType(
                src=pil_to_b64(output),
                height=height, width=width,
                begin=img.begin, end=img.end,
            ))
            # only works if two images are in it and thus skips out after one inter
            if anon_type == "swap":
                break

        video_face_alignment = None
        if videos and vis_input:
            errors_out.append("vis_input is ignored for video output.")
        if videos and anon_type == "redact":
            if redact_type == "blur" and blur % 2 == 0:
                errors_out.append(
                    f"The passed blur parameter ({blur}) was even. Setting to default 51."
                )
                blur = 51
            video_face_alignment = face_alignment.FaceAlignment(
                face_alignment.LandmarksType.TWO_D,
                face_detector="sfd", device=torch_device(),
            )

        def process_video_frame(frame: Image.Image) -> Image.Image:
            if anon_type == "redact":
                return redact_faces_in_image(
                    source_image=frame,
                    face_image_size=frame.height,
                    redaction_method=redact_type,
                    blur_strength=blur,
                    pixel_size=pixel,
                    face_type=face_type,
                    face_alignment_model=video_face_alignment,
                )

            max_dim = 768
            scale = min(1.0, max_dim / max(frame.width, frame.height))
            width = max(8, (int(frame.width * scale) // 8) * 8)
            height = max(8, (int(frame.height * scale) // 8) * 8)
            if frame.size != (width, height):
                frame = frame.resize((width, height), Image.LANCZOS)

            if anon_type == "single_align":
                return single_aligned_face(
                    source_image=frame,
                    inference_steps=inference_steps,
                    guidance_scale=guidance,
                    anonymization_degree=anon_degree,
                    height=height,
                    width=width,
                    vis_input=False,
                    generator=generator,
                    pipe=pipe,
                )
            if anon_type == "multiple_align":
                return multiple_aligned_face(
                    source_image=frame,
                    image_size=height,
                    inference_steps=inference_steps,
                    guidance_scale=guidance,
                    anonymization_degree=anon_degree,
                    generator=generator,
                    pipe=pipe,
                    fa=fa,
                )
            raise ValueError(f"Unsupported video anon_type: {anon_type}")

        for video in videos:
            processed_video = process_video(
                video_base64=video.src,
                frame_interval=request.frame_interval,
                process_frame=process_video_frame,
                sampling_mode=request.sampling_mode,
                segment_duration=request.segment_duration,
                representative_frames=request.representative_frames,
            )
            output_videos.append(VideoType(
                src=processed_video["src"],
                length=processed_video["length"],
                fps=processed_video["fps"],
                begin=video.begin,
                end=video.end,
            ))

        return DUUIResponse(
            output_images=output_images,
            output_videos=output_videos,
            out_errors = errors_out,
            model_name="face-anon-simple",
            model_version="unversioned",
            model_source="https://huggingface.co/hkung/face-anon-simple",
        )
    except Exception as ex:
        logger.exception(ex)
        return DUUIResponse(
            output_images=[],
            out_errors=[str(ex)],
        )
    finally:
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
            gc.collect()
