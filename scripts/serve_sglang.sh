#!/usr/bin/env bash
# One-click SGLang Native LoopUS K-Loop OpenAI API Server.
#
# Automatically creates the 0-MB virtual K-loop model directory (symlinks + rewritten config.json)
# and launches SGLang with native FP8 kernels, Radix Prefix Caching, independent per-pass KV/GDN
# states, and CUDA Graphs.
#
# Usage:
#   MODEL_DIR=/path/to/Qwen3.8-27B-FP8 \
#   CKPT_PATH=./outputs/loopus_v25_sft/v25_sft_best.pt \
#   LOOP_K=3 PORT=30028 \
#   bash scripts/serve_sglang.sh
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "$SCRIPT_DIR/.." && pwd)"

PYTHON_BIN="${PYTHON_BIN:-python3}"
MODEL_DIR="${MODEL_DIR:?Please set MODEL_DIR=/path/to/Qwen3.8-27B-FP8}"
CKPT_PATH="${CKPT_PATH:?Please set CKPT_PATH=/path/to/v25_sft_best.pt}"
LOOP_K="${LOOP_K:-3}"
HOST="${HOST:-127.0.0.1}"
PORT="${PORT:-30028}"
CONTEXT_LENGTH="${CONTEXT_LENGTH:-16384}"
MEM_FRACTION="${MEM_FRACTION:-0.85}"
VIRTUAL_MODEL_DIR="${VIRTUAL_MODEL_DIR:-$REPO_ROOT/work/sglang_virtual_k${LOOP_K}}"

# Unset proxy vars for clean localhost serving
unset http_proxy https_proxy HTTP_PROXY HTTPS_PROXY all_proxy ALL_PROXY

if [ ! -f "$CKPT_PATH" ]; then
    echo "Error: Checkpoint not found at $CKPT_PATH"
    exit 1
fi

if [ "$LOOP_K" -gt 1 ]; then
    echo "=== [1/2] Preparing 0-MB virtual K=${LOOP_K} model dir at $VIRTUAL_MODEL_DIR ==="
    "$PYTHON_BIN" "$REPO_ROOT/scripts/prepare_virtual_model.py" \
        --base_model_dir "$MODEL_DIR" \
        --out_dir "$VIRTUAL_MODEL_DIR" \
        --ckpt "$CKPT_PATH" \
        --num_loops "$LOOP_K"
    SERVE_MODEL_PATH="$VIRTUAL_MODEL_DIR"
else
    SERVE_MODEL_PATH="$MODEL_DIR"
fi

echo "=== [2/2] Starting SGLang Native LoopUS K=${LOOP_K} Server on http://${HOST}:${PORT} ==="
export SGLANG_LOOPUS_CKPT="$(realpath "$CKPT_PATH")"
export SGLANG_LOOPUS_K="$LOOP_K"

exec "$PYTHON_BIN" -m sglang.launch_server \
    --model-path "$SERVE_MODEL_PATH" \
    --host "$HOST" \
    --port "$PORT" \
    --context-length "$CONTEXT_LENGTH" \
    --mem-fraction-static "$MEM_FRACTION"
