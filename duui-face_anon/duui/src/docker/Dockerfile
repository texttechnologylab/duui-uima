ARG PYTHON_VERSION=3.12
ARG FACE_ANON_BACKEND=simple

FROM python:${PYTHON_VERSION} AS common

ENV NVIDIA_DRIVER_CAPABILITIES=compute,utility,graphics
WORKDIR /duui/python

RUN apt-get update \
    && apt-get install -y --no-install-recommends ffmpeg libgl1 libglib2.0-0 \
    && rm -rf /var/lib/apt/lists/*
RUN pip install --no-cache-dir --upgrade pip

FROM common AS onnx-runtime
COPY python/requirements-onnx.txt ./
RUN pip install --no-cache-dir -r requirements-onnx.txt

FROM onnx-runtime AS deface-runtime
FROM onnx-runtime AS yunet-runtime
FROM onnx-runtime AS retinaface-runtime
FROM onnx-runtime AS scrfd-runtime
FROM onnx-runtime AS ultraface-runtime
FROM common AS simple-runtime
FROM common AS mediapipe-runtime

FROM ${FACE_ANON_BACKEND}-runtime AS app
ARG FACE_ANON_BACKEND

COPY python/requirements*.txt ./
RUN if [ "$FACE_ANON_BACKEND" = "deface" ]; then \
        pip install --no-cache-dir -r requirements-deface.txt; \
    elif [ "$FACE_ANON_BACKEND" = "yunet" ]; then \
        pip install --no-cache-dir -r requirements-yunet.txt; \
    elif [ "$FACE_ANON_BACKEND" = "mediapipe" ]; then \
        apt-get update \
        && apt-get install -y --no-install-recommends libportaudio2 libegl1 libgles2 \
        && rm -rf /var/lib/apt/lists/* \
        && pip install --no-cache-dir -r requirements-mediapipe.txt; \
    elif [ "$FACE_ANON_BACKEND" = "retinaface" ]; then \
        pip install --no-cache-dir -r requirements-retinaface.txt; \
    elif [ "$FACE_ANON_BACKEND" = "scrfd" ]; then \
        pip install --no-cache-dir -r requirements-scrfd.txt; \
    elif [ "$FACE_ANON_BACKEND" = "ultraface" ]; then \
        pip install --no-cache-dir -r requirements-ultraface.txt; \
    elif [ "$FACE_ANON_BACKEND" = "simple" ]; then \
        pip install --no-cache-dir -r requirements-simple.txt; \
    else \
        echo "Unknown backend: $FACE_ANON_BACKEND" >&2; exit 1; \
    fi

COPY ./python .
RUN if [ "$FACE_ANON_BACKEND" = "deface" ]; then \
        cp main_deface.py main.py \
        && python -c "from main import load_detector; load_detector()"; \
    elif [ "$FACE_ANON_BACKEND" = "yunet" ]; then \
        python models/download_yunet.py \
        && cp main_yunet.py main.py \
        && python -c "from main import load_detector; load_detector()"; \
    elif [ "$FACE_ANON_BACKEND" = "mediapipe" ]; then \
        python models/download_mediapipe.py \
        && cp main_mediapipe.py main.py \
        && python -c "from main import load_detector; load_detector().close()"; \
    elif [ "$FACE_ANON_BACKEND" = "retinaface" ]; then \
        python models/download_retinaface.py \
        && cp main_retinaface.py main.py \
        && python -c "from main import load_detector; load_detector()"; \
    elif [ "$FACE_ANON_BACKEND" = "scrfd" ]; then \
        python models/download_scrfd.py \
        && cp main_scrfd.py main.py \
        && python -c "from main import load_detector; load_detector()"; \
    elif [ "$FACE_ANON_BACKEND" = "ultraface" ]; then \
        python models/download_ultraface.py \
        && cp main_ultraface.py main.py \
        && python -c "from main import load_detector; load_detector()"; \
    elif [ "$FACE_ANON_BACKEND" = "simple" ]; then \
        python -c "import main"; \
    fi

EXPOSE 9714
ENTRYPOINT ["uvicorn", "main:app", "--host", "0.0.0.0", "--port", "9714"]
CMD ["--workers", "1"]
