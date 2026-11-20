#!/usr/bin/env bash
set -euo pipefail

docker run --rm \
  --name "${CONTAINER_NAME:-ocrd_gpu_cala_deep3_fraktur_hist_$$}" \
  --gpus all \
  -u "$(id -u)" \
  -e HOME=/tmp \
  --shm-size 4g \
  -v "$PWD:/data" \
  -v ocrd-models:/models \
  -w /data \
  ocrd/all:maximum-cuda \
  ocrd-calamari-recognize \
    -I OCR-D-BIN \
    -O OCR-D-OCR-CALA-DEEP3-FRAKTUR-HIST-GPU \
    -P checkpoint_dir deep3_fraktur-hist \
    -P textequiv_level line \
    -P device 0
