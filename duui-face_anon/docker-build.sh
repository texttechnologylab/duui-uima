#!/usr/bin/env bash
set -euo pipefail

cd -- "$(dirname -- "${BASH_SOURCE[0]}")"

#export MODEL_NAME=simple
#export MODEL_NAME=deface
#export MODEL_NAME=yunet
#export MODEL_NAME=mediapipe
#export MODEL_NAME=retinaface
#export MODEL_NAME=scrfd
export MODEL_NAME=ultraface
export ANNOTATOR_NAME="duui-face-anon-${MODEL_NAME}"
export ANNOTATOR_VERSION=0.2.0
export DOCKER_REGISTRY="docker.texttechnologylab.org/"

if [[ "${MODEL_NAME}" == "simple" || "${MODEL_NAME}" == "deface" || "${MODEL_NAME}" == "yunet" || "${MODEL_NAME}" == "mediapipe" || "${MODEL_NAME}" == "retinaface" || "${MODEL_NAME}" == "scrfd" || "${MODEL_NAME}" == "ultraface" ]]; then
  export PYTHON_VERSION=3.12
else
  echo "Unknown model: ${MODEL_NAME}" >&2
  exit 1
fi

docker build \
  --build-arg "FACE_ANON_BACKEND=${MODEL_NAME}" \
  --build-arg "PYTHON_VERSION=${PYTHON_VERSION}" \
  -t "${DOCKER_REGISTRY}${ANNOTATOR_NAME}:${ANNOTATOR_VERSION}" \
  -f duui/src/docker/Dockerfile \
  --progress=plain \
  "$@" \
  duui/src

docker tag \
  "${DOCKER_REGISTRY}${ANNOTATOR_NAME}:${ANNOTATOR_VERSION}" \
  "${DOCKER_REGISTRY}${ANNOTATOR_NAME}:latest"
