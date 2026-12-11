#!/usr/bin/env bash
# One-click LoopUS-v3 Decoupled Latent-CoT Stage 2A Training for Qwen4-35B-A3B-FP8 (1x 96 GB GPU).
#
# Automatically downloads & packs `yhfgyyf/loop-Qwen4-35B-A3B-LatentCoT-v3` from HuggingFace or ModelScope:
#   - HuggingFace: https://huggingface.co/datasets/yhfgyyf/loop-Qwen4-35B-A3B-LatentCoT-v3
#   - ModelScope : https://modelscope.cn/datasets/yhfgyyf/loop-Qwen4-35B-A3B-LatentCoT-v3
#
# Usage:
#   MODEL_DIR=/path/to/Qwen4-35B-A3B-FP8 bash scripts/train_qwen4_v3.sh
#   MODEL_DIR=/path/to/Qwen4-35B-A3B-FP8 DATASET_HUB=modelscope bash scripts/train_qwen4_v3.sh
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "$SCRIPT_DIR/.." && pwd)"

PYTHON_BIN="${PYTHON_BIN:-python3}"
MODEL_DIR="${MODEL_DIR:?Please set MODEL_DIR=/path/to/Qwen4-35B-A3B-FP8}"
DATASET_REPO="${DATASET_REPO:-yhfgyyf/loop-Qwen4-35B-A3B-LatentCoT-v3}"
DATASET_HUB="${DATASET_HUB:-huggingface}"   # huggingface | modelscope
DATA_DIR="${DATA_DIR:-$REPO_ROOT/work/packed_qwen4_v3}"
OUTPUT_DIR="${OUTPUT_DIR:-$REPO_ROOT/outputs/qwen4_35b_loopus_v3_stage2a}"
TOTAL_STEPS="${TOTAL_STEPS:-420}"

cd "$REPO_ROOT"

if [ ! -f "$DATA_DIR/train_16k.pt" ]; then
    echo "=== [1/2] Downloading & packing $DATASET_REPO ($DATASET_HUB) -> $DATA_DIR ==="
    "$PYTHON_BIN" -m loopus_qwen4.prepare_v3_data \
        --model_dir "$MODEL_DIR" \
        --dataset_repo "$DATASET_REPO" \
        --hub "$DATASET_HUB" \
        --output_dir "$DATA_DIR"
else
    echo "=== [1/2] Using existing packed v3 tensors in $DATA_DIR ==="
fi

echo "=== [2/2] Training Qwen4-35B-A3B LoopUS-v3 Stage 2A (share_lora_k1=False, 4k/8k/16k + Cross-Length Distill) ==="
exec "$PYTHON_BIN" -m loopus_qwen4.train_v3_latent \
    --model_dir "$MODEL_DIR" \
    --data_dir "$DATA_DIR" \
    --output_dir "$OUTPUT_DIR" \
    --total_steps "$TOTAL_STEPS"
