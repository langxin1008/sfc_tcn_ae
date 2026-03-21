#!/usr/bin/env bash
set -euo pipefail

CONFIG="config_smd.yaml"
METRICS_CSV="data/smd/processed/metrics_smd.csv"
EVENTS_CSV="data/smd/processed/events_smd.csv"
CHAIN_EVENTS_CSV="data/smd/processed/events_smd_chain.csv"

OUT_DIR="outputs_smd"
MODELS_DIR="${OUT_DIR}/models"
DEVICE="cpu"

# For chain-level event evaluation
CHAIN_MIN_VNFS=2
CHAIN_SYNC_TOL_SEC=60
CHAIN_MERGE_GAP_SEC=60
CHAIN_LATE_TOL_SEC=60

echo "========================================"
echo "Step 1: Prepare SMD multi-VNF dataset"
echo "========================================"
python3 scripts/prepare_smd_multi_vnf.py

echo "========================================"
echo "Step 2: Build chain-level GT events"
echo "========================================"
python3 scripts/build_chain_events_smd.py

echo "========================================"
echo "Step 3: Train TCN-AE on SMD"
echo "========================================"
python3 src/train_tcn_ae.py \
  --config "${CONFIG}" \
  --metrics_csv "${METRICS_CSV}" \
  --out_dir "${MODELS_DIR}" \
  --device "${DEVICE}"

echo "========================================"
echo "Step 4: Run TCN-AE detection"
echo "========================================"
python3 src/detect.py \
  --config "${CONFIG}" \
  --metrics_csv "${METRICS_CSV}" \
  --models_dir "${MODELS_DIR}" \
  --out_dir "${OUT_DIR}" \
  --device "${DEVICE}"

echo "========================================"
echo "Step 5: Run baselines"
echo "========================================"
python3 src/detect_baselines.py \
  --config "${CONFIG}" \
  --metrics_csv "${METRICS_CSV}" \
  --out_dir "${OUT_DIR}" \
  --run all

echo "========================================"
echo "Step 6: Window-level evaluation (VNF-level, supplementary)"
echo "========================================"

python3 src/evaluate_window_level.py \
  --config "${CONFIG}" \
  --alarms_csv "${OUT_DIR}/alarms_3sigma.csv" \
  --events_csv "${EVENTS_CSV}" \
  --out_json "${OUT_DIR}/window_3sigma.json"

python3 src/evaluate_window_level.py \
  --config "${CONFIG}" \
  --alarms_csv "${OUT_DIR}/alarms_iforest.csv" \
  --events_csv "${EVENTS_CSV}" \
  --out_json "${OUT_DIR}/window_iforest.json"

python3 src/evaluate_window_level.py \
  --config "${CONFIG}" \
  --alarms_csv "${OUT_DIR}/alarms_lstm_ae.csv" \
  --events_csv "${EVENTS_CSV}" \
  --out_json "${OUT_DIR}/window_lstm_ae.json"

python3 src/evaluate_window_level.py \
  --config "${CONFIG}" \
  --alarms_csv "${OUT_DIR}/alarms_tranad.csv" \
  --events_csv "${EVENTS_CSV}" \
  --out_json "${OUT_DIR}/window_tranad.json"

python3 src/evaluate_window_level.py \
  --config "${CONFIG}" \
  --alarms_csv "${OUT_DIR}/alarms.csv" \
  --events_csv "${EVENTS_CSV}" \
  --out_json "${OUT_DIR}/window_tcn_ae.json"

echo "========================================"
echo "Step 7: Build chain-level predicted alarms"
echo "========================================"

python3 scripts/build_chain_alarms_smd.py \
  --in_csv "${OUT_DIR}/alarms_3sigma.csv" \
  --out_csv "${OUT_DIR}/alarms_3sigma_chain.csv" \
  --min_vnfs "${CHAIN_MIN_VNFS}" \
  --sync_tol_sec "${CHAIN_SYNC_TOL_SEC}"

python3 scripts/build_chain_alarms_smd.py \
  --in_csv "${OUT_DIR}/alarms_iforest.csv" \
  --out_csv "${OUT_DIR}/alarms_iforest_chain.csv" \
  --min_vnfs "${CHAIN_MIN_VNFS}" \
  --sync_tol_sec "${CHAIN_SYNC_TOL_SEC}"

python3 scripts/build_chain_alarms_smd.py \
  --in_csv "${OUT_DIR}/alarms_lstm_ae.csv" \
  --out_csv "${OUT_DIR}/alarms_lstm_ae_chain.csv" \
  --min_vnfs "${CHAIN_MIN_VNFS}" \
  --sync_tol_sec "${CHAIN_SYNC_TOL_SEC}"

python3 scripts/build_chain_alarms_smd.py \
  --in_csv "${OUT_DIR}/alarms_tranad.csv" \
  --out_csv "${OUT_DIR}/alarms_tranad_chain.csv" \
  --min_vnfs "${CHAIN_MIN_VNFS}" \
  --sync_tol_sec "${CHAIN_SYNC_TOL_SEC}"

python3 scripts/build_chain_alarms_smd.py \
  --in_csv "${OUT_DIR}/alarms.csv" \
  --out_csv "${OUT_DIR}/alarms_tcn_ae_chain.csv" \
  --min_vnfs "${CHAIN_MIN_VNFS}" \
  --sync_tol_sec "${CHAIN_SYNC_TOL_SEC}"

echo "========================================"
echo "Step 8: Chain-level event evaluation"
echo "========================================"

python3 src/evaluate_event_based.py \
  --config "${CONFIG}" \
  --alarms_csv "${OUT_DIR}/alarms_3sigma_chain.csv" \
  --events_csv "${CHAIN_EVENTS_CSV}" \
  --merge_gap_sec "${CHAIN_MERGE_GAP_SEC}" \
  --late_tol_sec "${CHAIN_LATE_TOL_SEC}" \
  --out_json "${OUT_DIR}/event_3sigma_chain.json"

python3 src/evaluate_event_based.py \
  --config "${CONFIG}" \
  --alarms_csv "${OUT_DIR}/alarms_iforest_chain.csv" \
  --events_csv "${CHAIN_EVENTS_CSV}" \
  --merge_gap_sec "${CHAIN_MERGE_GAP_SEC}" \
  --late_tol_sec "${CHAIN_LATE_TOL_SEC}" \
  --out_json "${OUT_DIR}/event_iforest_chain.json"

python3 src/evaluate_event_based.py \
  --config "${CONFIG}" \
  --alarms_csv "${OUT_DIR}/alarms_lstm_ae_chain.csv" \
  --events_csv "${CHAIN_EVENTS_CSV}" \
  --merge_gap_sec "${CHAIN_MERGE_GAP_SEC}" \
  --late_tol_sec "${CHAIN_LATE_TOL_SEC}" \
  --out_json "${OUT_DIR}/event_lstm_ae_chain.json"

python3 src/evaluate_event_based.py \
  --config "${CONFIG}" \
  --alarms_csv "${OUT_DIR}/alarms_tranad_chain.csv" \
  --events_csv "${CHAIN_EVENTS_CSV}" \
  --merge_gap_sec "${CHAIN_MERGE_GAP_SEC}" \
  --late_tol_sec "${CHAIN_LATE_TOL_SEC}" \
  --out_json "${OUT_DIR}/event_tranad_chain.json"

python3 src/evaluate_event_based.py \
  --config "${CONFIG}" \
  --alarms_csv "${OUT_DIR}/alarms_tcn_ae_chain.csv" \
  --events_csv "${CHAIN_EVENTS_CSV}" \
  --merge_gap_sec "${CHAIN_MERGE_GAP_SEC}" \
  --late_tol_sec "${CHAIN_LATE_TOL_SEC}" \
  --out_json "${OUT_DIR}/event_tcn_ae_chain.json"

echo "========================================"
echo "SMD multi-VNF chain-level experiment finished."
echo "Results saved under: ${OUT_DIR}"
echo "========================================"