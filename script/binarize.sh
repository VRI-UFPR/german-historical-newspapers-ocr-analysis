#!/usr/bin/env bash
set -euo pipefail

docker run --rm \
  -u "$(id -u)" \
  -e HOME=/tmp \
  -v "$PWD:/data" \
  -v ocrd-models:/models \
  -w /data \
  ocrd/all:maximum \
  ocrd-kraken-binarize \
    -I OCR-D-PAGE \
    -O OCR-D-BIN
