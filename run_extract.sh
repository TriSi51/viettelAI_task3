 
#!/usr/bin/env bash
set -euo pipefail

# -------------------- Config (edit or override via env) --------------------
IN_ZIP="${IN_ZIP:-/raid/ltnghia02/working/project/Public_test_input.zip}"
WORK="${WORK:-training_input_gd3}"
OUT_ROOT="${OUT_ROOT:-result_training_input_gd3}"

# Positional overrides are allowed:
#   bash run_extract_range.sh <START> <END> <GPU_ID>
START="${1:-${START:-30}}"     # 1-based inclusive start
END="${2:-${END:-65}}"         # 1-based inclusive end; 0 = to the end
GPU_ID="${3:-${CUDA_VISIBLE_DEVICES:-1}}"

# Optional: keep Torch thread usage low for better multi-proc stability
export OMP_NUM_THREADS="${OMP_NUM_THREADS:-1}"
export MKL_NUM_THREADS="${MKL_NUM_THREADS:-1}"
# ---------------------------------------------------------------------------

mkdir -p "$WORK" "$OUT_ROOT"

# Unzip only if needed (idempotent)
if [[ -f "$IN_ZIP" ]]; then
  if [[ -d "$WORK/training_input" && -n "$(ls -A "$WORK/training_input" 2>/dev/null || true)" ]]; then
    echo "[INFO] Reusing $WORK/training_input"
  else
    echo "[INFO] Unzipping $IN_ZIP -> $WORK"
    unzip -qn "$IN_ZIP" -d "$WORK"
  fi
  IN_DIR="$WORK/training_input"
else
  IN_DIR="$IN_ZIP"
fi

echo "[INFO] START=$START END=$END GPU_ID=$GPU_ID"
echo "[INFO] IN_DIR=$IN_DIR"
echo "[INFO] OUT_ROOT=$OUT_ROOT"

# Sanity on indices
if [[ "$START" -lt 1 ]]; then
  echo "[ERROR] START must be >= 1" >&2
  exit 1
fi

# Run one Python process for this slice (GPU-friendly, sequential inside)
CUDA_VISIBLE_DEVICES="$GPU_ID" \
python3 task1_extract.py \
  --input_dir "$IN_DIR" \
  --output_dir "$OUT_ROOT" \
  --start "$START" \
  --end "$END" \
  --only_missing \
  --require_gpu

echo "[OK] Done slice: START=$START END=$END → $OUT_ROOT/"
