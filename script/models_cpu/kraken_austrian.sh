#!/usr/bin/env bash
set -euo pipefail

docker run --rm \
  --name "${CONTAINER_NAME:-ocrd_cpu_kraken_austrian_$$}" \
  -u "$(id -u)" \
  -e HOME=/tmp \
  --shm-size 4g \
  -v "$PWD:/data" \
  -v ocrd-models:/models \
  -w /data \
  ocrd/all:maximum \
  ocrd-kraken-recognize \
    -I OCR-D-BIN \
    -O OCR-D-OCR-KRAKEN-AUSTRIAN-CPU \
    -P model austriannewspapers.mlmodel \
    -P device cpu
