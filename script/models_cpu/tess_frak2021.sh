#!/usr/bin/env bash
set -euo pipefail

docker run --rm \
  --name "${CONTAINER_NAME:-ocrd_cpu_tess_frak2021_$$}" \
  -u "$(id -u)" \
  -e HOME=/tmp \
  --shm-size 4g \
  -v "$PWD:/data" \
  -v ocrd-models:/models \
  -w /data \
  ocrd/all:maximum \
  ocrd-tesserocr-recognize \
    -I OCR-D-PAGE \
    -O OCR-D-OCR-TESS-FRAK2021-CPU \
    -P segmentation_level none \
    -P textequiv_level line \
    -P model frak2021
