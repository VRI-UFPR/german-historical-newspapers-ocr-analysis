#!/usr/bin/env bash
set -euo pipefail

docker run --rm \
  --name "${CONTAINER_NAME:-ocrd_cpu_tess_deu_latf_$$}" \
  -u "$(id -u)" \
  -e HOME=/tmp \
  --shm-size 4g \
  -v "$PWD:/data" \
  -v ocrd-models:/models \
  -w /data \
  ocrd/all:maximum \
  ocrd-tesserocr-recognize \
    -I OCR-D-PAGE \
    -O OCR-D-OCR-TESS-DEU-LATF-CPU \
    -P segmentation_level none \
    -P textequiv_level line \
    -P model deu_latf
