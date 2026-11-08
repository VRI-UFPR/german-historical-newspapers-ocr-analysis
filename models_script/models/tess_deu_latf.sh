#!/usr/bin/env bash
set -euo pipefail

docker run --rm \
  -u "$(id -u)" \
  -e HOME=/tmp \
  --shm-size 4g \
  -v "$PWD:/data" \
  -v ocrd-models:/models \
  -w /data \
  ocrd/all:maximum \
  ocrd-tesserocr-recognize \
    -I OCR-D-PAGE \
    -O OCR-D-OCR-TESS-DEU-LATF \
    -P segmentation_level none \
    -P textequiv_level line \
    -P model deu_latf
