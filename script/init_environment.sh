#!/usr/bin/env bash
set -euo pipefail

rm -rf OCR-* mets.xml output/ *.log

docker run --rm -u "$(id -u)" -v "$PWD:/data" -w /data ocrd/all:maximum ocrd-import --nonnum-ids --ignore /data
