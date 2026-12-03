#!/usr/bin/env bash
# One-click Analytical STEM RLVR (Rao-Blackwellized GRPO) training script for LoopUS.
#
# Usage:
#   MODEL_DIR=/path/to/Qwen3.8-27B-FP8 \
#   INIT_CKPT=./outputs/loopus_sft/loopus_adapter.pt \
#   RLVR_JSONL=/path/to/mc_train.jsonl \
#   REPLAY_4K_PT=./work/packed_data/train_4k.pt \
#   bash scripts/train_rlvr.sh
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "$SCRIPT_DIR/.." && pwd)"

PYTHON_BIN="${PYTHON_BIN:-python3}"
MODEL_DIR="${MODEL_DIR:?Please set MODEL_DIR=/path/to/Qwen3.8-27B-FP8}"
INIT_CKPT="${INIT_CKPT:?Please set INIT_CKPT=/path/to/loopus_adapter.pt}"
RLVR_JSONL="${RLVR_JSONL:?Please set RLVR_JSONL=/path/to/mc_train.jsonl}"
REPLAY_4K_PT="${REPLAY_4K_PT:-}"
OUTPUT_DIR="${OUTPUT_DIR:-$REPO_ROOT/outputs/loopus_rlvr}"
STEPS="${STEPS:-200}"
BATCH_SIZE="${BATCH_SIZE:-8}"

export PYTORCH_CUDA_ALLOC_CONF="${PYTORCH_CUDA_ALLOC_CONF:-expandable_segments:True}"

"$PYTHON_BIN" -u "$REPO_ROOT/loopus/train_rlvr.py" \
    --model_dir "$MODEL_DIR" \
    --init_ckpt "$INIT_CKPT" \
    --rlvr_jsonl "$RLVR_JSONL" \
    --replay_4k_pt "$REPLAY_4K_PT" \
    --output_dir "$OUTPUT_DIR" \
    --steps "$STEPS" \
    --batch_size "$BATCH_SIZE"
