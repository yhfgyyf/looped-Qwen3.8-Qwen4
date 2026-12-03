#!/usr/bin/env bash
# One-click LoopUS V2.5-SFT training script (single 96 GB GPU: 4k B=4 -> 8k B=2, ~70 GB peak VRAM).
#
# Quickstart:
#   MODEL_DIR=/path/to/Qwen3.8-27B-FP8 \
#   INPUT_JSONL="/path/to/train1.jsonl /path/to/train2.jsonl" \
#   bash scripts/train_v25_sft.sh
#
# Or if packed tensors (train_4k.pt, val_4k.pt, train_8k.pt, val_8k.pt) already exist:
#   MODEL_DIR=/path/to/Qwen3.8-27B-FP8 \
#   DATA_DIR=/path/to/packed_data \
#   bash scripts/train_v25_sft.sh
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "$SCRIPT_DIR/.." && pwd)"

PYTHON_BIN="${PYTHON_BIN:-python3}"
MODEL_DIR="${MODEL_DIR:?Please set MODEL_DIR=/path/to/Qwen3.8-27B-FP8}"
DATA_DIR="${DATA_DIR:-$REPO_ROOT/work/packed_data}"
INPUT_JSONL="${INPUT_JSONL:-}"
OUTPUT_DIR="${OUTPUT_DIR:-$REPO_ROOT/outputs/loopus_v25_sft}"

# Default 96 GB GPU high-throughput config (~70 GB peak VRAM, ~580 tok/s)
# For 48-80 GB GPUs, override e.g.: BS_4K=2 ACCUM_4K=4 BS_8K=1 ACCUM_8K=4
STEPS_4K="${STEPS_4K:-55}"
BS_4K="${BS_4K:-4}"
ACCUM_4K="${ACCUM_4K:-2}"
STEPS_8K="${STEPS_8K:-25}"
BS_8K="${BS_8K:-2}"
ACCUM_8K="${ACCUM_8K:-2}"

KL_COEF="${KL_COEF:-0.08}"
MARGIN_COEF="${MARGIN_COEF:-0.40}"
LORA_R="${LORA_R:-16}"
LORA_ALPHA="${LORA_ALPHA:-32.0}"
LOOP_START="${LOOP_START:-24}"
LOOP_END="${LOOP_END:-39}"

export PYTORCH_CUDA_ALLOC_CONF="${PYTORCH_CUDA_ALLOC_CONF:-expandable_segments:True}"

# Step 1 (Optional): Pack JSONL inputs into clean 4k & 8k tensors if not already packed
if [ -n "$INPUT_JSONL" ]; then
    echo "=== [Step 1/2] Packing JSONL datasets into $DATA_DIR ==="
    # shellcheck disable=SC2086
    "$PYTHON_BIN" "$REPO_ROOT/loopus/prepare_data.py" \
        --model_dir "$MODEL_DIR" \
        --input_jsonl $INPUT_JSONL \
        --output_dir "$DATA_DIR"
fi

if [ ! -f "$DATA_DIR/train_4k.pt" ] && [ ! -f "$DATA_DIR/v25_train_4k.pt" ]; then
    echo "Error: Neither $DATA_DIR/train_4k.pt nor v25_train_4k.pt found."
    echo "Set INPUT_JSONL='/path/to/data.jsonl' to pack automatically, or point DATA_DIR to packed tensors."
    exit 1
fi

echo "=== [Step 2/2] Launching LoopUS V2.5-SFT Training ==="
echo "  MODEL_DIR  : $MODEL_DIR"
echo "  DATA_DIR   : $DATA_DIR"
echo "  OUTPUT_DIR : $OUTPUT_DIR"
echo "  4k Phase   : ${STEPS_4K} steps x (B=${BS_4K} x accum=${ACCUM_4K})"
echo "  8k Phase   : ${STEPS_8K} steps x (B=${BS_8K} x accum=${ACCUM_8K})"
echo "  Loop Core  : L${LOOP_START}..L${LOOP_END} | LoRA r=${LORA_R} | KL=${KL_COEF} | Margin=${MARGIN_COEF}"

"$PYTHON_BIN" -u "$REPO_ROOT/loopus/train_v25_sft.py" \
    --model_dir "$MODEL_DIR" \
    --data_dir "$DATA_DIR" \
    --output_dir "$OUTPUT_DIR" \
    --loop_start "$LOOP_START" \
    --loop_end "$LOOP_END" \
    --lora_r "$LORA_R" \
    --lora_alpha "$LORA_ALPHA" \
    --steps_4k "$STEPS_4K" \
    --bs_4k "$BS_4K" \
    --accum_4k "$ACCUM_4K" \
    --steps_8k "$STEPS_8K" \
    --bs_8k "$BS_8K" \
    --accum_8k "$ACCUM_8K" \
    --kl_coef "$KL_COEF" \
    --margin_coef "$MARGIN_COEF"

echo "=== Training complete! Best checkpoint: $OUTPUT_DIR/v25_sft_best.pt ==="
