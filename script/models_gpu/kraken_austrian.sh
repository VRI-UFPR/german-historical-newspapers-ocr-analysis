#!/usr/bin/env bash
set -euo pipefail

docker run --rm \
  --name "${CONTAINER_NAME:-ocrd_gpu_kraken_austrian_$$}" \
  --gpus all \
  -u "$(id -u)" \
  -e HOME=/tmp \
  --shm-size 4g \
  -v "$PWD:/data" \
  -v ocrd-models:/models \
  -w /data \
  ocrd/all:maximum-cuda \
  ocrd-kraken-recognize \
    -I OCR-D-BIN \
    -O OCR-D-OCR-KRAKEN-AUSTRIAN-GPU \
    -P model austriannewspapers.mlmodel \
    -P device cuda:0
