"""DUUI layer of Coh-Metrix (duui-coh-metrix).

The indices are computed by the library ttlab-coh-metrix (PyPI): the computation, the index catalog with its labels, the
selection (`include_indices` / `exclude_indices`), the fallbacks (`all_records`), the Text Easability components and the token
vectors (README, "Index labels", "Selecting indices", "Fallbacks", "Vectors"). This file owns the DUUI side: the routes of a
DUUI component, the Lua communication layer and the type system, the response with its meta data, and the error hints that
name the container's environment variables and volumes. The library reads its settings from the DUUI_COH_METRIX_* variables
of the container (Dockerfile).
"""
import logging
import os
import stat
from platform import python_version
from sys import version as sys_version
from time import time
from typing import Any, Dict, List, Optional

import duui_logging
from cassis import load_typesystem
from fastapi import FastAPI, HTTPException, Response
from fastapi.responses import PlainTextResponse
from pydantic import BaseModel
from pydantic_settings import BaseSettings


class Settings(BaseSettings):
    annotator_name: str
    annotator_version: str
    log_level: str = "INFO"

    class Config:
        env_prefix = 'duui_coh_metrix_'


settings = Settings()

_configured_log_level = getattr(logging, (settings.log_level or "INFO").strip().upper(), logging.INFO)
logger = logging.getLogger(__name__)
logger.setLevel(_configured_log_level)
logger.propagate = True
logger.handlers.clear()
duui_logging.install(level=_configured_log_level, capture_warnings=True, keep_stderr=True)

logger.info("TTLab TextImager DUUI Coh-Metrix")
logger.info("Name: %s", settings.annotator_name)
logger.info("Version: %s", settings.annotator_version)

# the library loads its resources here, once (paths from the DUUI_COH_METRIX_* variables; a missing file leaves its indices
# None or uses their fallback)
from ttlab_coh_metrix import CohMetrix, InvalidParameter, ResourceHints, UnsupportedInput  # noqa: E402

cohmetrix = CohMetrix()
# after CohMetrix(): importing the records loads the computation with the settings activated above
from ttlab_coh_metrix.records import Index, TextImagerRequest  # noqa: E402
logger.info("ttlab-coh-metrix %s", __import__("ttlab_coh_metrix").__version__)
# a record without its resource names the container's variable (DUUI_COH_METRIX_*) and the GermaNet volume
RESOURCE_HINTS = ResourceHints("DUUI_COH_METRIX_", "volume src/main/resources/germanet")


def nltk_data_problem(path: Optional[str]) -> Optional[str]:
    """why NLTK will refuse the NLTK data of the external volume, or None. NLTK reads a data folder only if it and every
    folder above it belong to the user of the process or to root and are not writable by group or others: a folder
    downloaded on the host belongs to the host user, the container runs as root (README, "Resources supplied by the user")"""
    if not path or not os.path.isdir(path):
        return None
    me = os.geteuid()
    current = os.path.realpath(path)
    while True:
        st = os.stat(current)
        if st.st_uid not in (me, 0):
            return (f"{current} belongs to uid {st.st_uid}, the service runs as uid {me}: start the container with "
                    f"--user {st.st_uid}:{st.st_gid} (docker run --user)")
        if st.st_mode & 0o022:
            return f"{current} is writable by group or others (mode {stat.S_IMODE(st.st_mode):04o}): chmod go-w"
        parent = os.path.dirname(current)
        if parent == current:
            return None
        current = parent


from ttlab_coh_metrix.core import settings as resolved_settings  # noqa: E402  (the paths CohMetrix() resolved)

NLTK_DATA_PROBLEM = nltk_data_problem(resolved_settings.nltk_data_path)
if NLTK_DATA_PROBLEM:
    logger.warning("NLTK will not read the NLTK data of the external volume, so WordNet and the CMU Pronouncing Dictionary "
                   "are not available (English WordNet indices None; textstat downloads the CMU dictionary itself if it "
                   "can, else the English syllable counts fail): %s", NLTK_DATA_PROBLEM)


TEXTIMAGER_ANNOTATOR_OUTPUT_TYPES = []

TEXTIMAGER_ANNOTATOR_INPUT_TYPES = [
    "de.tudarmstadt.ukp.dkpro.core.api.segmentation.type.Paragraph",
    "de.tudarmstadt.ukp.dkpro.core.api.segmentation.type.Sentence",
    "de.tudarmstadt.ukp.dkpro.core.api.segmentation.type.Token",
    "de.tudarmstadt.ukp.dkpro.core.api.lexmorph.type.pos.POS",
    "de.tudarmstadt.ukp.dkpro.core.api.segmentation.type.Lemma",
    "de.tudarmstadt.ukp.dkpro.core.api.lexmorph.type.morph.MorphologicalFeatures",
    "de.tudarmstadt.ukp.dkpro.core.api.syntax.type.dependency.Dependency",
    "org.texttechnologylab.uima.type.WordEmbedding",
]

SUPPORTED_LANGS = cohmetrix.supported_languages


# ------------------------------------------------------------------ response
# The request (TextImagerRequest) and the records (Index) are the library's: the JSON of communication.lua and the record of one
# index (index, type_name, label_v3, label_ttlab, label_v2, description, value, error, version).
class AnnotationMeta(BaseModel):
    name: str
    version: str
    modelName: str
    modelVersion: str


class DocumentModification(BaseModel):
    user: str
    timestamp: int
    comment: str


class TextImagerResponse(BaseModel):
    indices: List[Index]
    meta: Optional[AnnotationMeta]
    modification_meta: Optional[DocumentModification]


class TextImagerCapability(BaseModel):
    supported_languages: List[str]
    reproducible: bool


class TextImagerDocumentation(BaseModel):
    annotator_name: str
    version: str
    implementation_lang: Optional[str]
    meta: Optional[dict]
    docker_container_id: Optional[str]
    parameters: Optional[dict]
    capability: TextImagerCapability
    implementation_specific: Optional[str]


class TextImagerInputOutput(BaseModel):
    inputs: List[str]
    outputs: List[str]


# ------------------------------------------------------------------ app
typesystem_filename = 'src/main/resources/TypeSystem.xml'
logger.debug("Loading typesystem from \"%s\"", typesystem_filename)
with open(typesystem_filename, 'rb') as f:
    typesystem = load_typesystem(f)
    typesystem_xml_content = typesystem.to_xml().encode("utf-8")

lua_communication_script_filename = "src/main/lua/communication.lua"
logger.debug("Loading Lua communication script from \"%s\"", lua_communication_script_filename)
with open(lua_communication_script_filename, 'rb') as f:
    lua_communication_script = f.read().decode("utf-8")

app = FastAPI(
    title=settings.annotator_name,
    description="TTLab TextImager DUUI Coh-Metrix",
    version=settings.annotator_version,
    terms_of_service="https://www.texttechnologylab.org/legal_notice/",
    contact={
        "name": "TTLab Team - Daniel Baumartz",
        "url": "https://texttechnologylab.org",
        "email": "baumartz@em.uni-frankfurt.de",
    },
    license_info={
        "name": "AGPL",
        "url": "http://www.gnu.org/licenses/agpl-3.0.en.html",
    },
)

duui_logging.add_logging(app, default_logger=__name__)


@app.get("/v1/communication_layer", response_class=PlainTextResponse)
def get_communication_layer() -> str:
    return lua_communication_script


@app.get("/v1/documentation")
def get_documentation() -> TextImagerDocumentation:
    return TextImagerDocumentation(
        annotator_name=settings.annotator_name,
        version=settings.annotator_version,
        implementation_lang="Python",
        meta={
            "python_version": python_version(),
            "python_version_full": sys_version,
            "versions": {lang: cohmetrix.versions(lang) for lang in SUPPORTED_LANGS},
            "nltk_data_problem": NLTK_DATA_PROBLEM,
        },
        docker_container_id="[TODO]",
        parameters={
            "include_indices": "comma-separated index groups, label_v3 or label_ttlab names, label_ttlab prefixes "
                               "ending in *, or *; default all",
            "exclude_indices": "comma-separated index groups, label_v3 or label_ttlab names, label_ttlab prefixes "
                               "ending in *; default none",
            "all_records": "true: every record of the selected indices, the fallbacks also next to their main record "
                           "(they are otherwise computed only if a resource of the main record is missing, and then instead "
                           "of it); default false",
            "vectors": "token vectors for the LSA indices and SMCAUSlsa: the shortName of the WordEmbedding "
                       "annotations (default: the only one in the CAS), e.g. SPACYlg; it becomes part of the label. "
                       "Without WordEmbeddings: the SpacyToken vectors, SPACY (default; the model size is read from "
                       "the CAS)",
        },
        capability=TextImagerCapability(supported_languages=SUPPORTED_LANGS, reproducible=True),
        implementation_specific=None,
    )


@app.get("/v1/typesystem")
def get_typesystem() -> Response:
    return Response(content=typesystem_xml_content, media_type="application/xml")


@app.get("/v1/details/input_output")
def get_input_output() -> TextImagerInputOutput:
    return TextImagerInputOutput(inputs=TEXTIMAGER_ANNOTATOR_INPUT_TYPES, outputs=TEXTIMAGER_ANNOTATOR_OUTPUT_TYPES)


@app.get("/v1/indices")
def get_indices() -> List[Dict[str, Any]]:
    # every record (indices, their fallbacks and variants): the names accepted by include_indices / exclude_indices, and how
    # each relates to Coh-Metrix 3.0
    return cohmetrix.catalog()


@app.post("/v1/process")
def post_process(request: TextImagerRequest) -> TextImagerResponse:
    modification_timestamp_seconds = int(time())

    # other languages and UD version 1 input are refused (422), an invalid parameter value too (400), with the reason
    try:
        indices = cohmetrix.analyze(request, hints=RESOURCE_HINTS)
    except UnsupportedInput as e:
        raise HTTPException(status_code=422, detail=str(e))
    except InvalidParameter as e:
        raise HTTPException(status_code=400, detail=str(e))

    meta = AnnotationMeta(name=settings.annotator_name, version=settings.annotator_version,
                          modelName=settings.annotator_name, modelVersion=settings.annotator_version)
    modification_meta = DocumentModification(user=settings.annotator_name, timestamp=modification_timestamp_seconds,
                                             comment=f"{settings.annotator_name} ({settings.annotator_version})")
    logger.info("Processed in %d seconds", int(time()) - modification_timestamp_seconds)
    return TextImagerResponse(indices=indices, meta=meta, modification_meta=modification_meta)
