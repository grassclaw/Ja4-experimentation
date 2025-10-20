#!/usr/bin/env bash
# Usage:
# ./run_poc.sh /path/to/encrypted_traffic.csv device_label "mean_packet_size,std_packet_size,avg_inter_arrival,jitter,flow_duration,total_bytes,ja4_distinct" ja4_distinct outdir
#
# All arguments are mandatory. The script simply calls the python steps in order.

set -euo pipefail

CSV_PATH="$1"
LABEL_COL="$2"
FEATURES="$3"        # comma separated list of feature column names
JA4_COLS="$4"        # comma separated list of ja4-like columns for masking (can be same as ja4_distinct)
OUT_DIR="$5"         # output directory root

# Optional: enable ECH simulation by setting SIMULATE_ECH=1
SIMULATE_ECH=${SIMULATE_ECH:-0}

mkdir -p "${OUT_DIR}"

echo "Step 1: data prep"
python3 data_prep.py \
  --input-csv "${CSV_PATH}" \
  --label-col "${LABEL_COL}" \
  --feature-cols "${FEATURES}" \
  --ja4-cols "${JA4_COLS}" \
  $( [ "${SIMULATE_ECH}" -eq 1 ] && echo "--simulate-ech" || echo "" ) \
  --out-dir "${OUT_DIR}/splits"

echo "Step 2: train models"
python3 train.py \
  --splits-path "${OUT_DIR}/splits/dataset_splits.joblib" \
  --out-dir "${OUT_DIR}/models"

echo "Step 3: evaluate RF"
python3 evaluate.py \
  --model-path "${OUT_DIR}/models/rf_model.joblib" \
  --splits-path "${OUT_DIR}/splits/dataset_splits.joblib" \
  --out-dir "${OUT_DIR}/results_rf"

echo "Step 4: evaluate SVM"
python3 evaluate.py \
  --model-path "${OUT_DIR}/models/svm_model.joblib" \
  --splits-path "${OUT_DIR}/splits/dataset_splits.joblib" \
  --out-dir "${OUT_DIR}/results_svm"

echo "Complete. Artifacts under ${OUT_DIR}"
