#!/usr/bin/env bash
set -euo pipefail

# -----------------------------
# Config
# -----------------------------
CONFIG="config.yaml"
DEVICE="cpu"
MERGE_GAP_SEC="900"
LATE_TOL_SEC="300"

OUTDIR="outputs"
DATADIR="data"
mkdir -p "$OUTDIR" "$DATADIR"

REGEN_DATA=0
if [[ "${1:-}" == "--regen_data" ]]; then
  REGEN_DATA=1
fi

# -----------------------------
# Step 0: Generate data (if needed)
# -----------------------------
echo "========================================"
echo "[0/5] Prepare dataset"
echo "========================================"

METRIC_FILE="$DATADIR/metrics.csv"
LABEL_FILE="$DATADIR/labels.csv"

if [[ $REGEN_DATA -eq 1 ]] || [[ ! -f "$METRIC_FILE" ]] || [[ ! -f "$LABEL_FILE" ]]; then
  echo "[INFO] Generating synthetic service chain dataset..."
  python src/generate_data.py --config "$CONFIG" --outdir "$DATADIR"
else
  echo "[INFO] Dataset already exists. Skip generation."
  echo "       ($METRIC_FILE, $LABEL_FILE)"
fi

# -----------------------------
# Step 1: Train TCN-AE
# -----------------------------
echo
echo "========================================"
echo "[1/5] Train TCN-AE"
echo "========================================"
python src/train_tcn_ae.py --config "$CONFIG" --device "$DEVICE"

# -----------------------------
# Step 2: Detect (TCN-AE)
# -----------------------------
echo
echo "========================================"
echo "[2/5] Detect (TCN-AE)"
echo "========================================"
python src/detect.py --config "$CONFIG" --device "$DEVICE"

if [[ ! -f "$OUTDIR/alarms.csv" ]]; then
  echo "[ERROR] outputs/alarms.csv not found after detect.py"
  exit 1
fi
cp "$OUTDIR/alarms.csv" "$OUTDIR/alarms_tcn_ae.csv"

# -----------------------------
# Step 3: Detect (Baselines)
# -----------------------------
echo
echo "========================================"
echo "[3/5] Detect (Baselines)"
echo "========================================"
python src/detect_baselines.py --config "$CONFIG" --device "$DEVICE" \
  || python src/detect_baselines.py --config "$CONFIG"

# -----------------------------
# Step 4: Evaluate (same protocol)
# -----------------------------
echo
echo "========================================"
echo "[4/5] Evaluate all alarms with same protocol"
echo "  merge_gap_sec=$MERGE_GAP_SEC, late_tol_sec=$LATE_TOL_SEC"
echo "========================================"

ALARM_FILES=()
while IFS= read -r -d '' f; do ALARM_FILES+=("$f"); done < <(
  find "$OUTDIR" -maxdepth 1 -type f -name "alarms*.csv" -print0
)

if [[ ${#ALARM_FILES[@]} -eq 0 ]]; then
  echo "[ERROR] No alarms*.csv found under outputs/"
  exit 1
fi

echo "[INFO] Found alarm files:"
printf '  - %s\n' "${ALARM_FILES[@]}"

for F in "${ALARM_FILES[@]}"; do
  base="$(basename "$F" .csv)"
  tag="${base#alarms_}"

  echo
  echo "----------------------------------------"
  echo "[EVAL] $base.csv"
  echo "----------------------------------------"

  cp "$F" "$OUTDIR/alarms.csv"

  python src/evaluate_window_level.py --config "$CONFIG"
  [[ -f "$OUTDIR/eval_window_level.json" ]] \
    && mv "$OUTDIR/eval_window_level.json" "$OUTDIR/eval_window_level_${tag}.json"

  python src/evaluate_event_based.py \
    --config "$CONFIG" \
    --merge_gap_sec "$MERGE_GAP_SEC" \
    --late_tol_sec "$LATE_TOL_SEC"
  [[ -f "$OUTDIR/eval_event_based.json" ]] \
    && mv "$OUTDIR/eval_event_based.json" "$OUTDIR/eval_event_based_${tag}.json"
done

echo
echo "[DONE] All methods evaluated."
echo "Check outputs/:"
echo "  - alarms_*.csv"
echo "  - eval_window_level_*.json"
echo "  - eval_event_based_*.json"
