#!/bin/bash

set -u
set -o pipefail

TIMESTAMP=$(date +"%Y%m%d_%H%M%S")
RESULTS_DIR="results_${TIMESTAMP}"

mkdir -p "$RESULTS_DIR/logs"
mkdir -p "$RESULTS_DIR/output"

CSV="$RESULTS_DIR/results.csv"
RESOURCE_CSV="$RESULTS_DIR/resource_usage.csv"

# Results CSV
echo "script,start_time,end_time,wall_time_seconds,exit_code" > "$CSV"

# Resource monitoring CSV
echo "timestamp,container,cpu_percent,memory_usage,memory_percent" > "$RESOURCE_CSV"


# ENVIRONMENT INFORMATION
{
    echo "Experiment timestamp: $TIMESTAMP"

    echo ""
    echo "=== SYSTEM ==="
    uname -a
    lscpu
    free -h

    echo ""
    echo "=== DOCKER ==="
    docker version
    docker info

    echo ""
    echo "=== DOCKER IMAGE ==="
    docker image inspect ocrd/all:maximum \
        --format 'ID: {{.Id}}{{println}}RepoDigests: {{json .RepoDigests}}'

} > "$RESULTS_DIR/environment.txt" 2>&1


# INITIALIZE ENVIRONMENT
echo "Initializing environment..."

bash models_script/init_environment.sh

if [ $? -ne 0 ]; then
    echo "Reset failed. Aborting."
    exit 1
fi


# BINARIZATION
echo "Starting binarization..."

BIN_START=$(date +%s)

bash models_script/binarize.sh

BIN_EXIT=$?

BIN_END=$(date +%s)

echo "Binarization exit code: $BIN_EXIT"
echo "Binarization time: $((BIN_END - BIN_START)) seconds"

if [ "$BIN_EXIT" -ne 0 ]; then
    echo "Binarization failed. Aborting."
    exit 1
fi


# RESOURCE MONITOR
monitor_resources() {

    while true; do

        TIMESTAMP_NOW=$(date -Is)

        docker stats --no-stream \
            --format "{{.Name}},{{.CPUPerc}},{{.MemUsage}},{{.MemPerc}}" \
        2>/dev/null | while IFS= read -r LINE; do

            echo "$TIMESTAMP_NOW,$LINE" >> "$RESOURCE_CSV"

        done

        sleep 5

    done
}

monitor_resources &
MONITOR_PID=$!

# Ensure monitor is stopped if the script exits unexpectedly.
cleanup() {
    kill "$MONITOR_PID" 2>/dev/null || true
}

trap cleanup EXIT


# EXPERIMENTS
echo "Starting experiments..."
echo "Results directory: $RESULTS_DIR"

shopt -s nullglob

SCRIPTS=(models_script/models/*.sh)

if [ ${#SCRIPTS[@]} -eq 0 ]; then
    echo "No model scripts found."
    exit 1
fi

for SCRIPT in "${SCRIPTS[@]}"; do

    NAME=$(basename "$SCRIPT" .sh)
    LOG="$RESULTS_DIR/logs/${NAME}.log"

    echo ""
    echo "======================================"
    echo "Running: $NAME"
    echo "======================================"

    START_TIME=$(date -Is)
    START_NS=$(date +%s%N)

    bash "$SCRIPT" 2>&1 | tee "$LOG"

    EXIT_CODE=${PIPESTATUS[0]}

    END_NS=$(date +%s%N)
    END_TIME=$(date -Is)

    WALL_TIME=$(awk -v start="$START_NS" -v end="$END_NS" \
        'BEGIN { printf "%.2f", (end-start)/1000000000 }')

    echo "$NAME,$START_TIME,$END_TIME,$WALL_TIME,$EXIT_CODE" >> "$CSV"

    echo ""
    echo "Finished: $NAME"
    echo "Wall time: ${WALL_TIME}s"
    echo "Exit code: $EXIT_CODE"

done


# STOP RESOURCE MONITOR
kill "$MONITOR_PID" 2>/dev/null || true
wait "$MONITOR_PID" 2>/dev/null || true

trap - EXIT


# SAVE OUTPUTS
OUTPUT_GROUPS=(OCR-D-OCR-*)

if [ ${#OUTPUT_GROUPS[@]} -gt 0 ]; then
    mv "${OUTPUT_GROUPS[@]}" "$RESULTS_DIR/output/"
fi


# FINAL SUMMARY
echo ""
echo "======================================"
echo "All experiments finished."
echo "Results saved in: $RESULTS_DIR"
echo "======================================"

echo ""
echo "Summary:"
cat "$CSV"

echo ""
echo "Resource usage:"
echo "$RESOURCE_CSV"
