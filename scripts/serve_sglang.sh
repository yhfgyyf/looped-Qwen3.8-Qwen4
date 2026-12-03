#!/usr/bin/env bash
# One-click SGLang Native LoopUS K-Loop OpenAI API Server.
#
# Supports:
#   1) Auto-downloading the official adapter from HuggingFace or ModelScope:
#      - HuggingFace: https://huggingface.co/yhfgyyf/loop-Qwen3.8-27B-FP8
#      - ModelScope : https://modelscope.cn/models/yhfgyyf/loop-Qwen3.8-27B-FP8
#   2) Using a local adapter checkpoint via CKPT_PATH=/path/to/loopus_adapter.pt
#
# Usage (auto-download from HuggingFace):
#   MODEL_DIR=/path/to/Qwen3.8-27B-FP8 \
#   ADAPTER_REPO=yhfgyyf/loop-Qwen3.8-27B-FP8 \
#   LOOP_K=3 PORT=30028 \
#   bash scripts/serve_sglang.sh
#
# Usage (auto-download from ModelScope):
#   MODEL_DIR=/path/to/Qwen3.8-27B-FP8 \
#   ADAPTER_REPO=yhfgyyf/loop-Qwen3.8-27B-FP8 ADAPTER_HUB=modelscope \
#   LOOP_K=3 PORT=30028 \
#   bash scripts/serve_sglang.sh
#
# Usage (local checkpoint):
#   MODEL_DIR=/path/to/Qwen3.8-27B-FP8 \
#   CKPT_PATH=./checkpoints/loopus_adapter.pt \
#   LOOP_K=3 PORT=30028 \
#   bash scripts/serve_sglang.sh
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "$SCRIPT_DIR/.." && pwd)"

PYTHON_BIN="${PYTHON_BIN:-python3}"
MODEL_DIR="${MODEL_DIR:?Please set MODEL_DIR=/path/to/Qwen3.8-27B-FP8}"
CKPT_PATH="${CKPT_PATH:-}"
ADAPTER_REPO="${ADAPTER_REPO:-yhfgyyf/loop-Qwen3.8-27B-FP8}"
ADAPTER_FILE="${ADAPTER_FILE:-loopus_adapter.pt}"
ADAPTER_HUB="${ADAPTER_HUB:-huggingface}"   # huggingface | modelscope
CACHE_DIR="${CACHE_DIR:-$REPO_ROOT/work/adapters}"

LOOP_K="${LOOP_K:-3}"
HOST="${HOST:-127.0.0.1}"
PORT="${PORT:-30028}"
CONTEXT_LENGTH="${CONTEXT_LENGTH:-16384}"
MEM_FRACTION="${MEM_FRACTION:-0.85}"
VIRTUAL_MODEL_DIR="${VIRTUAL_MODEL_DIR:-$REPO_ROOT/work/sglang_virtual_k${LOOP_K}}"

# Auto-download adapter if CKPT_PATH is not provided
if [ -z "$CKPT_PATH" ]; then
    mkdir -p "$CACHE_DIR"
    CKPT_PATH="$CACHE_DIR/$ADAPTER_FILE"
    if [ ! -f "$CKPT_PATH" ]; then
        echo "=== [0/2] Downloading $ADAPTER_FILE from $ADAPTER_HUB ($ADAPTER_REPO) ==="
        if [ "$ADAPTER_HUB" = "modelscope" ]; then
            "$PYTHON_BIN" -c "
from modelscope.hub.file_download import model_file_download
p = model_file_download(model_id='$ADAPTER_REPO', file_path='$ADAPTER_FILE', local_dir='$CACHE_DIR')
print('Downloaded:', p)
"
        else
            "$PYTHON_BIN" -c "
from huggingface_hub import hf_hub_download
p = hf_hub_download(repo_id='$ADAPTER_REPO', filename='$ADAPTER_FILE', local_dir='$CACHE_DIR')
print('Downloaded:', p)
"
        fi
    else
        echo "=== [0/2] Using cached adapter at $CKPT_PATH ==="
    fi
fi

# Unset proxy vars for clean localhost serving
unset http_proxy https_proxy HTTP_PROXY HTTPS_PROXY all_proxy ALL_PROXY

if [ ! -f "$CKPT_PATH" ]; then
    echo "Error: Adapter checkpoint not found at $CKPT_PATH"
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
