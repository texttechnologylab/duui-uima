#!/usr/bin/env bash
set -euo pipefail

cd -- "$(dirname -- "${BASH_SOURCE[0]}")"

#export MODEL_NAME=ims
#export MODEL_NAME=mcadams
#export MODEL_NAME=knn_vc
export MODEL_NAME=freevc
#export MODEL_NAME=openvoice
export ANNOTATOR_NAME="duui-speaker-anonymization-${MODEL_NAME}"
export ANNOTATOR_VERSION=1.0
export DOCKER_REGISTRY="docker.texttechnologylab.org/"

if [[ "${MODEL_NAME}" != "ims" && "${MODEL_NAME}" != "mcadams" && "${MODEL_NAME}" != "knn_vc" && "${MODEL_NAME}" != "freevc" && "${MODEL_NAME}" != "openvoice" ]]; then
  echo "Unknown model: ${MODEL_NAME}" >&2
  exit 1
fi

docker build \
  --build-arg "SPEAKER_ANON_BACKEND=${MODEL_NAME}" \
  -t "${DOCKER_REGISTRY}${ANNOTATOR_NAME}:${ANNOTATOR_VERSION}" \
  -f src/main/docker/Dockerfile \
  --progress=plain \
  "$@" \
  .

docker tag \
  "${DOCKER_REGISTRY}${ANNOTATOR_NAME}:${ANNOTATOR_VERSION}" \
  "${DOCKER_REGISTRY}${ANNOTATOR_NAME}:latest"
