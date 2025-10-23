#!/usr/bin/env bash
set -euo pipefail

# Inputs:
#  $1 = path to extracted dir (Task 1 output, contains <pdf_name>/main.md)
#  $2 = path to question.csv (from training_input)
#  $3 = output answer.md path

EXTRACTED="${1:-task1_result_training_gd2}"
QCSV="${2:-work_training_input_gd2/training_input/question.csv}"
OUT_MD="${3:-task1_result_training_gd2/answer.md}"
GPU_ID="${4:-${CUDA_VISIBLE_DEVICES:-1}}"

# Optional: choose GPU if available
CUDA_VISIBLE_DEVICES="$GPU_ID" \
python3 task2_qa.py \
  --extracted_dir "$EXTRACTED" \
  --question_csv "$QCSV" \
  --answer_md "$OUT_MD" \
  --emit_extract_section \
  --bm25_topk 8 \
  --dense_topk 8 \
  --emb_model "BAAI/bge-base-en-v1.5" \
  --nli_model "MoritzLaurer/xlm-v-base-mnli-xnli"
