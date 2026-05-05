#!/bin/bash
# ═══════════════════════════════════════════════════════════
# IoT Honeypot — Data Collection Pipeline v3
# ═══════════════════════════════════════════════════════════
#
# Runs multiple collection rounds with DIFFERENT simulated hours
# to ensure temporal diversity in the dataset.
#
# Key improvements over v2:
#   1. Each round uses a different --fake-hour (0-23) for temporal diversity
#   2. Ground-truth labels from attack_simulator (not Cowrie features)
#   3. Targets 200+ samples per class via 24+ rounds
#   4. Randomized hour assignment across day/night cycles
#
# Usage:
#   chmod +x run_collection.sh
#   ./run_collection.sh                  # Default: 24 rounds
#   ./run_collection.sh 30               # 30 rounds
#
# After completion:
#   dataset/honeypot_dataset.csv     — Main dataset
#   dataset/ground_truth.jsonl       — Attack timestamps + labels
# ═══════════════════════════════════════════════════════════

set -e

ROUNDS=${1:-24}
PROJECT_DIR="$(cd "$(dirname "$0")" && pwd)"
cd "$PROJECT_DIR"

# Duration: 0 means unlimited — we kill the collector after simulator finishes + buffer
# This ensures ALL attack sessions are captured regardless of how long attacks take
ROUND_DURATION=0
POST_ATTACK_BUFFER=60   # seconds to keep collecting after attacks finish
INTERVAL=1.0

echo "═══════════════════════════════════════════════════════"
echo "  IoT Honeypot — Data Collection Pipeline v3"
echo "  Date     : $(date)"
echo "  Rounds   : $ROUNDS"
echo "  Per-round: ${ROUND_DURATION}s collection"
echo "  Project  : $PROJECT_DIR"
echo "═══════════════════════════════════════════════════════"

# ─── Pre-checks ───────────────────────────────
echo ""
echo "[CHECK] Verifying environment..."

if docker ps --format '{{.Names}}' | grep -q cowrie; then
    echo "  ✓ Cowrie container is running"
else
    echo "  ✗ Cowrie container not running! Starting..."
    docker start cowrie || { echo "ERROR: Cannot start Cowrie"; exit 1; }
    sleep 3
    echo "  ✓ Cowrie started"
fi

if timeout 2 bash -c 'echo > /dev/tcp/127.0.0.1/22' 2>/dev/null; then
    echo "  ✓ SSH port 22 reachable (Cowrie)"
else
    echo "  ✗ SSH port 22 not reachable"
    exit 1
fi

# Sync Cowrie log
echo ""
echo "[SYNC] Copying Cowrie log..."
DOCKER_VOL="/var/lib/docker/volumes/eebbab8a3564f920f0ee4f482d4acbee7d3f989c3c6cfc58c0c561dbd5a2730c/_data/log/cowrie/cowrie.json"
LOCAL_LOG="$PROJECT_DIR/cowrie_logs/cowrie_live.json"
mkdir -p "$PROJECT_DIR/cowrie_logs"
sudo cp "$DOCKER_VOL" "$LOCAL_LOG" && sudo chown $(id -u):$(id -g) "$LOCAL_LOG"
echo "  ✓ Synced → $LOCAL_LOG"

# Check sensors
echo ""
echo "[CHECK] Sensors..."
python3 -c "
from deployment.sensor_reader import read_all_temperatures, read_power, read_cpu_temperature
cpu_temp = read_cpu_temperature()
power = read_power()
if cpu_temp is not None:
    print(f'  ✓ CPU temp: {cpu_temp}°C')
if power:
    print(f'  ✓ INA219: V={power[\"voltage_V\"]}V, mA={power[\"current_mA\"]}')
"

# ─── Clean previous run data ─────────────────
echo ""
echo "[CLEAN] Removing old dataset and ground-truth log..."
rm -f "$PROJECT_DIR/dataset/honeypot_dataset.csv"
rm -f "$PROJECT_DIR/dataset/ground_truth.jsonl"
echo "  ✓ Clean"

# ─── Generate hour schedule ──────────────────
# Create a randomized list of hours (0-23) for temporal diversity
# Repeat enough times to cover all rounds, shuffle for randomness
HOURS=()
for i in $(seq 0 23); do
    HOURS+=($i)
done
# Repeat the 0-23 cycle and shuffle
ALL_HOURS=()
for cycle in $(seq 1 $(( (ROUNDS / 24) + 1 ))); do
    for h in $(shuf -e "${HOURS[@]}"); do
        ALL_HOURS+=($h)
    done
done

echo ""
echo "═══════════════════════════════════════════════════════"
echo "  Starting $ROUNDS rounds with varied hours..."
echo "  Hours: ${ALL_HOURS[@]:0:$ROUNDS}"
echo "═══════════════════════════════════════════════════════"

TOTAL_START=$(date +%s)

for ROUND in $(seq 1 $ROUNDS); do
    FAKE_HOUR=${ALL_HOURS[$((ROUND - 1))]}
    IS_NIGHT=0
    if [ "$FAKE_HOUR" -ge 22 ] || [ "$FAKE_HOUR" -lt 6 ]; then
        IS_NIGHT=1
    fi

    echo ""
    echo "━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━"
    echo "  Round $ROUND/$ROUNDS — fake_hour=$FAKE_HOUR (night=$IS_NIGHT)"
    echo "  Time: $(date '+%H:%M:%S')"
    echo "━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━"

    # Re-sync Cowrie log before each round
    sudo cp "$DOCKER_VOL" "$LOCAL_LOG" 2>/dev/null && sudo chown $(id -u):$(id -g) "$LOCAL_LOG" 2>/dev/null

    # Start collector in background with fake hour
    python3 collect_data.py \
        --duration "$ROUND_DURATION" \
        --interval "$INTERVAL" \
        --fake-hour "$FAKE_HOUR" &
    COLLECTOR_PID=$!

    # Wait for collector to initialize
    sleep 2

    # Run ONE round of attacks
    python3 attack_simulator.py \
        --rounds 1 \
        --target 127.0.0.1 \
        --port 22 \
        --delay 5

    # Attacks done — let collector run POST_ATTACK_BUFFER more seconds
    # to capture any remaining Cowrie session.closed events
    echo "  Attacks done. Collecting ${POST_ATTACK_BUFFER}s more for stragglers..."
    sleep "$POST_ATTACK_BUFFER"

    # Kill the collector (it was running with duration=0)
    if kill -0 "$COLLECTOR_PID" 2>/dev/null; then
        kill "$COLLECTOR_PID" 2>/dev/null
        wait "$COLLECTOR_PID" 2>/dev/null || true
    fi

    # Re-sync one final time to capture any remaining events
    sudo cp "$DOCKER_VOL" "$LOCAL_LOG" 2>/dev/null && sudo chown $(id -u):$(id -g) "$LOCAL_LOG" 2>/dev/null

    # Relabel: fix any rows where GT entry wasn't written yet during live collection
    python3 relabel_dataset.py

    # Brief cooldown between rounds
    if [ "$ROUND" -lt "$ROUNDS" ]; then
        echo "  Round $ROUND done. Cooling down 5s..."
        sleep 5
    fi

    # Progress report
    if [ -f "$PROJECT_DIR/dataset/honeypot_dataset.csv" ]; then
        ROW_COUNT=$(( $(wc -l < "$PROJECT_DIR/dataset/honeypot_dataset.csv") - 1 ))
        echo "  Dataset so far: $ROW_COUNT rows"
    fi
done

TOTAL_END=$(date +%s)
TOTAL_TIME=$(( TOTAL_END - TOTAL_START ))

# ─── Final Summary ────────────────────────────
echo ""
echo "═══════════════════════════════════════════════════════"
echo "  Collection Complete!"
echo "  Total time : ${TOTAL_TIME}s ($(( TOTAL_TIME / 60 ))m $(( TOTAL_TIME % 60 ))s)"
echo "═══════════════════════════════════════════════════════"

DATASET="$PROJECT_DIR/dataset/honeypot_dataset.csv"
if [ -f "$DATASET" ]; then
    TOTAL=$(( $(wc -l < "$DATASET") - 1 ))
    echo ""
    echo "  Dataset: $DATASET"
    echo "  Total rows: $TOTAL"
    echo ""
    echo "  Label distribution:"
    tail -n +2 "$DATASET" | awk -F, '{print $NF}' | sort | uniq -c | sort -rn | while read count label; do
        printf "    %-20s %s\n" "$label" "$count"
    done
    echo ""
    echo "  Hour distribution:"
    tail -n +2 "$DATASET" | awk -F, '{print $(NF-2)}' | sort -n | uniq -c | while read count hour; do
        printf "    hour=%2s : %s rows\n" "$hour" "$count"
    done
    echo ""
    echo "  Sensor ranges:"
    python3 -c "
import csv
with open('$DATASET') as f:
    reader = csv.DictReader(f)
    temps, volts = [], []
    for row in reader:
        temps.append(float(row['temperature_C']))
        volts.append(float(row['voltage_V']))
    print(f'    temperature: {min(temps):.1f} — {max(temps):.1f}°C')
    print(f'    voltage:     {min(volts):.3f} — {max(volts):.3f}V')
"
    echo ""
    echo "  Ground-truth entries: $(wc -l < "$PROJECT_DIR/dataset/ground_truth.jsonl")"
else
    echo "  ERROR: Dataset not found!"
    exit 1
fi

echo ""
echo "  Next: python3 train_models.py"
echo "═══════════════════════════════════════════════════════"
