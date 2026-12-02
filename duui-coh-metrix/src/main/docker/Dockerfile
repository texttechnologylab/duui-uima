FROM python:3.14.6

WORKDIR /usr/src/app

EXPOSE 9714

RUN pip install setuptools wheel

# the indices are computed by the library ttlab-coh-metrix (PyPI), which ships its own resources (word frequencies, German MRC
# norms, GUM weights, Text Easability models, DepEdit additions; licences: LICENSES.md of the library)
COPY ./requirements.txt ./requirements.txt
RUN pip install --no-deps -r requirements.txt

ARG DUUI_COH_METRIX_LOG_LEVEL="DEBUG"
ENV DUUI_COH_METRIX_LOG_LEVEL=$DUUI_COH_METRIX_LOG_LEVEL

ARG DUUI_COH_METRIX_ANNOTATOR_NAME="duui-coh-metrix"
ENV DUUI_COH_METRIX_ANNOTATOR_NAME=$DUUI_COH_METRIX_ANNOTATOR_NAME
ARG DUUI_COH_METRIX_ANNOTATOR_VERSION="unset"
ENV DUUI_COH_METRIX_ANNOTATOR_VERSION=$DUUI_COH_METRIX_ANNOTATOR_VERSION

# Resources the image does not contain (README, "Resources supplied by the user"). GermaNet in its own volume. All other
# resources in one volume: the folder written by `ttlab-coh-metrix download <folder>` (NLTK data with WordNet and the CMU
# Pronouncing Dictionary, the English MRC database, DepEdit's stan2uni.ini, DiMLex, norms and frequency lists), read through
# DUUI_COH_METRIX_DATA_DIR. A missing file leaves its indices None (and, through the Text Easability inputs, the PC*
# components); single files can be set with DUUI_COH_METRIX_<NAME>_PATH. Run the container as the owner of the external
# folder (docker run --user): NLTK refuses data folders of other users.
VOLUME ["/usr/src/app/src/main/resources/germanet"]
ENV DUUI_COH_METRIX_GERMANET_PATH="/usr/src/app/src/main/resources/germanet"
VOLUME ["/usr/src/app/src/main/resources/external"]
ENV DUUI_COH_METRIX_DATA_DIR="/usr/src/app/src/main/resources/external"

ENV DUUI_COH_METRIX_LSA_USE_TRUNCATED_SVD=false
ENV DUUI_COH_METRIX_LSA_SVD_COMPONENTS=100

COPY ./src/main/resources/TypeSystem.xml ./src/main/resources/TypeSystem.xml
COPY ./src/main/python/duui.py ./src/main/python/duui.py
COPY ./src/main/lua/communication.lua ./src/main/lua/communication.lua

ENTRYPOINT ["uvicorn", "src.main.python.duui:app", "--host", "0.0.0.0", "--port" ,"9714"]
CMD ["--workers", "1"]
