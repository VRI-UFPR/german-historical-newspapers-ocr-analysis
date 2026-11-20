#!/usr/bin/env bash

set -u
set -o pipefail
shopt -s nullglob

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_DIR="$(cd "$SCRIPT_DIR/.." && pwd)"
cd "$PROJECT_DIR"

MODE="${1:-all}"

case "$MODE" in
    all)
        PHASES=(gpu cpu)
        ;;
    gpu)
        PHASES=(gpu)
        ;;
    cpu)
        PHASES=(cpu)
        ;;
    *)
        echo "Usage: $0 [all|gpu|cpu]"
        echo "  all (default): run GPU experiments first, then CPU experiments"
        echo "  gpu:           run only GPU experiments"
        echo "  cpu:           run only CPU experiments"
        exit 1
        ;;
esac

# Verify model scripts exist for every requested phase before starting
for PHASE in "${PHASES[@]}"; do
    PHASE_DIR="$SCRIPT_DIR/models_${PHASE}"
    PHASE_SCRIPTS=("$PHASE_DIR"/*.sh)
    if [ ${#PHASE_SCRIPTS[@]} -eq 0 ]; then
        echo "No model scripts found in $PHASE_DIR. Aborting."
        exit 1
    fi
done

TIMESTAMP=$(date +"%Y%m%d_%H%M%S")
RESULTS_DIR="results_${TIMESTAMP}"

mkdir -p "$RESULTS_DIR/logs"
mkdir -p "$RESULTS_DIR/output"

for PHASE in "${PHASES[@]}"; do
    mkdir -p "$RESULTS_DIR/logs/$PHASE"
    mkdir -p "$RESULTS_DIR/output/$PHASE"
done

CSV="$RESULTS_DIR/results.csv"
RESOURCE_CSV="$RESULTS_DIR/resource_usage.csv"
GPU_RESOURCE_CSV="$RESULTS_DIR/gpu_resource_usage.csv"

HAS_NVIDIA_SMI=0
if command -v nvidia-smi >/dev/null 2>&1; then
    HAS_NVIDIA_SMI=1
fi

# Results CSV
echo "device,script,start_time,end_time,wall_time_seconds,exit_code" > "$CSV"

# Resource monitoring CSVs
echo "timestamp,container,cpu_percent,memory_usage,memory_percent" > "$RESOURCE_CSV"

if [ "$HAS_NVIDIA_SMI" -eq 1 ]; then
    echo "timestamp,gpu_index,gpu_name,gpu_util_percent,memory_used_mib,memory_total_mib,memory_util_percent,power_draw_w,temperature_c" > "$GPU_RESOURCE_CSV"
fi


# ENVIRONMENT INFORMATION
{
    echo "Experiment timestamp: $TIMESTAMP"
    echo "Execution mode: $MODE (${PHASES[*]})"

    echo ""
    echo "=== SYSTEM ==="
    uname -a
    lscpu
    free -h

    echo ""
    echo "=== GPU ==="
    if [ "$HAS_NVIDIA_SMI" -eq 1 ]; then
        nvidia-smi
    else
        echo "nvidia-smi not available"
    fi

    echo ""
    echo "=== DOCKER ==="
    docker version
    docker info

    echo ""
    echo "=== DOCKER IMAGES ==="
    echo "--- ocrd/all:maximum ---"
    docker image inspect ocrd/all:maximum \
        --format 'ID: {{.Id}}{{println}}RepoDigests: {{json .RepoDigests}}' \
        || echo "ocrd/all:maximum not found locally"
    echo "--- ocrd/all:maximum-cuda ---"
    docker image inspect ocrd/all:maximum-cuda \
        --format 'ID: {{.Id}}{{println}}RepoDigests: {{json .RepoDigests}}' \
        || echo "ocrd/all:maximum-cuda not found locally"

} > "$RESULTS_DIR/environment.txt" 2>&1


# INITIALIZE ENVIRONMENT
echo "Initializing environment..."

bash "$SCRIPT_DIR/init_environment.sh" 2>&1 | tee "$RESULTS_DIR/logs/init_environment.log"
INIT_EXIT=${PIPESTATUS[0]}

if [ "$INIT_EXIT" -ne 0 ]; then
    echo "Environment initialization failed. Aborting."
    exit 1
fi


# BINARIZATION
echo "Starting binarization..."

BIN_START=$(date +%s)

bash "$SCRIPT_DIR/binarize.sh" 2>&1 | tee "$RESULTS_DIR/logs/binarize.log"
BIN_EXIT=${PIPESTATUS[0]}

BIN_END=$(date +%s)

echo "Binarization exit code: $BIN_EXIT"
echo "Binarization time: $((BIN_END - BIN_START)) seconds"

if [ "$BIN_EXIT" -ne 0 ]; then
    echo "Binarization failed. Aborting."
    exit 1
fi

# Save a clean post-binarization snapshot of mets.xml so GPU and CPU phases
# start from the exact same METS state without OCR-D output group collisions.
METS_SNAPSHOT=$(mktemp)
cp mets.xml "$METS_SNAPSHOT"

MONITOR_PID=""

# Ensure monitor and temporary files are cleaned up if the script exits unexpectedly.
cleanup() {
    if [ -n "$MONITOR_PID" ]; then
        kill "$MONITOR_PID" 2>/dev/null || true
        wait "$MONITOR_PID" 2>/dev/null || true
    fi
    if [ -n "$METS_SNAPSHOT" ] && [ -f "$METS_SNAPSHOT" ]; then
        rm -f "$METS_SNAPSHOT"
    fi
}

trap cleanup EXIT


# RESOURCE MONITOR
monitor_resources() {

    while true; do

        TIMESTAMP_NOW=$(date -Is)

        mapfile -t CONTAINER_IDS < <(
            docker ps -q --filter "name=ocrd_${TIMESTAMP}_" 2>/dev/null || true
        )

        if [ ${#CONTAINER_IDS[@]} -gt 0 ]; then
            docker stats --no-stream \
                --format "{{.Name}},{{.CPUPerc}},{{.MemUsage}},{{.MemPerc}}" \
                "${CONTAINER_IDS[@]}" \
            2>/dev/null | while IFS= read -r LINE; do

                echo "$TIMESTAMP_NOW,$LINE" >> "$RESOURCE_CSV"

            done

            if [ "$HAS_NVIDIA_SMI" -eq 1 ]; then
                nvidia-smi \
                    --query-gpu=index,name,utilization.gpu,memory.used,memory.total,utilization.memory,power.draw,temperature.gpu \
                    --format=csv,noheader,nounits \
                2>/dev/null | while IFS= read -r GPU_LINE; do

                    GPU_LINE=$(echo "$GPU_LINE" | sed 's/, */,/g')
                    echo "$TIMESTAMP_NOW,$GPU_LINE" >> "$GPU_RESOURCE_CSV"

                done
            fi
        fi

        sleep 5

    done
}

monitor_resources &
MONITOR_PID=$!


# EXPERIMENTS
echo "Starting experiments (phases: ${PHASES[*]})..."
echo "Results directory: $RESULTS_DIR"

for PHASE in "${PHASES[@]}"; do

    PHASE_UPPER=$(echo "$PHASE" | tr '[:lower:]' '[:upper:]')
    PHASE_DIR="$SCRIPT_DIR/models_${PHASE}"
    SCRIPTS=("$PHASE_DIR"/*.sh)

    echo ""
    echo "######################################"
    echo "Starting ${PHASE_UPPER} experiments (${#SCRIPTS[@]} models)"
    echo "######################################"

    # Restore clean post-binarization mets.xml before each phase
    cp "$METS_SNAPSHOT" mets.xml

    for SCRIPT in "${SCRIPTS[@]}"; do

        NAME=$(basename "$SCRIPT" .sh)
        LOG="$RESULTS_DIR/logs/${PHASE}/${NAME}.log"
        CONTAINER_NAME="ocrd_${TIMESTAMP}_${PHASE}_${NAME}"

        echo ""
        echo "======================================"
        echo "Running [${PHASE_UPPER}]: $NAME"
        echo "======================================"

        START_TIME=$(date -Is)
        START_NS=$(date +%s%N)

        CONTAINER_NAME="$CONTAINER_NAME" bash "$SCRIPT" 2>&1 | tee "$LOG"

        EXIT_CODE=${PIPESTATUS[0]}

        END_NS=$(date +%s%N)
        END_TIME=$(date -Is)

        WALL_TIME=$(awk -v start="$START_NS" -v end="$END_NS" \
            'BEGIN { printf "%.2f", (end-start)/1000000000 }')

        echo "$PHASE,$NAME,$START_TIME,$END_TIME,$WALL_TIME,$EXIT_CODE" >> "$CSV"

        echo ""
        echo "Finished [${PHASE_UPPER}]: $NAME"
        echo "Wall time: ${WALL_TIME}s"
        echo "Exit code: $EXIT_CODE"

    done

    # SAVE PHASE OUTPUTS
    OUTPUT_GROUPS=(OCR-D-OCR-*)

    if [ ${#OUTPUT_GROUPS[@]} -gt 0 ]; then
        mv "${OUTPUT_GROUPS[@]}" "$RESULTS_DIR/output/${PHASE}/"
    fi

    echo ""
    echo "Finished ${PHASE_UPPER} phase. Outputs saved in: $RESULTS_DIR/output/${PHASE}/"

done


# STOP RESOURCE MONITOR AND CLEAN UP SNAPSHOT
cleanup
MONITOR_PID=""
METS_SNAPSHOT=""
trap - EXIT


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
if [ "$HAS_NVIDIA_SMI" -eq 1 ]; then
    echo "$GPU_RESOURCE_CSV"
fi
