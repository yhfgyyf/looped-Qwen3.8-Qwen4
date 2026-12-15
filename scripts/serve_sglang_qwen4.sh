#!/usr/bin/env bash
# One-click SGLang Native LoopUS K-Loop OpenAI API Server for Qwen4-35B-A3B-FP8 (CPU N-gram + Native MTP NEXTN).
#
# Supports:
#   1) Auto-downloading the official adapter from HuggingFace or ModelScope:
#      - HuggingFace: https://huggingface.co/yhfgyyf/loop-Qwen4-35B-A3B-FP8
#      - ModelScope : https://modelscope.cn/models/yhfgyyf/loop-Qwen4-35B-A3B-FP8
#   2) Using a local adapter checkpoint via CKPT_PATH=/path/to/loopus_adapter.pt
#   3) Zero-quant lossless native MTP speculative decoding (ENABLE_MTP=1 default -> ~1,668 tok/s G=8x8, ~200 tok/s bs=1)
#
# Usage (auto-download from HuggingFace):
#   MODEL_DIR=/path/to/Qwen4-35B-A3B-FP8 \
#   ADAPTER_REPO=yhfgyyf/loop-Qwen4-35B-A3B-FP8 \
#   LOOP_K=3 PORT=30029 \
#   bash scripts/serve_sglang_qwen4.sh
#
# Usage (local checkpoint, disable MTP if needed):
#   MODEL_DIR=/path/to/Qwen4-35B-A3B-FP8 \
#   CKPT_PATH=./checkpoints/loopus_adapter.pt \
#   LOOP_K=3 ENABLE_MTP=1 PORT=30029 \
#   bash scripts/serve_sglang_qwen4.sh
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "$SCRIPT_DIR/.." && pwd)"

PYTHON_BIN="${PYTHON_BIN:-python3}"
MODEL_DIR="${MODEL_DIR:?Please set MODEL_DIR=/path/to/Qwen4-35B-A3B-FP8}"
CKPT_PATH="${CKPT_PATH:-}"
ADAPTER_REPO="${ADAPTER_REPO:-yhfgyyf/loop-Qwen4-35B-A3B-FP8}"
ADAPTER_FILE="${ADAPTER_FILE:-loopus_adapter.pt}"
ADAPTER_HUB="${ADAPTER_HUB:-huggingface}"   # huggingface | modelscope
CACHE_DIR="${CACHE_DIR:-$REPO_ROOT/work/adapters_qwen4}"

LOOP_K="${LOOP_K:-3}"
HOST="${HOST:-127.0.0.1}"
PORT="${PORT:-30029}"
CONTEXT_LENGTH="${CONTEXT_LENGTH:-20480}"
MEM_FRACTION="${MEM_FRACTION:-0.90}"
MAMBA_FULL_MEMORY_RATIO="${MAMBA_FULL_MEMORY_RATIO:-0.85}"
ENABLE_MTP="${ENABLE_MTP:-1}"
VIRTUAL_MODEL_DIR="${VIRTUAL_MODEL_DIR:-$REPO_ROOT/work/sglang_qwen4_virtual_k${LOOP_K}}"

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

unset http_proxy https_proxy HTTP_PROXY HTTPS_PROXY all_proxy ALL_PROXY

if [ ! -f "$CKPT_PATH" ]; then
    echo "Error: Adapter checkpoint not found at $CKPT_PATH"
    exit 1
fi

echo "=== [1/2] Preparing 0-MB Qwen4 virtual K=${LOOP_K} model dir (CPU N-gram pinned) ==="
"$PYTHON_BIN" "$REPO_ROOT/scripts/prepare_qwen4_virtual_model.py" \
    --base_model_dir "$MODEL_DIR" \
    --out_dir "$VIRTUAL_MODEL_DIR" \
    --ckpt "$CKPT_PATH" \
    --num_loops "$LOOP_K"

MTP_ARGS=()
if [ "$ENABLE_MTP" != "0" ]; then
    MTP_ARGS+=(
        --speculative-algorithm NEXTN
        --speculative-num-steps 3
        --speculative-eagle-topk 1
        --speculative-num-draft-tokens 4
    )
    echo "=== [2/2] Starting SGLang Native Qwen4 LoopUS K=${LOOP_K} + Lossless MTP NEXTN(3/4) on http://${HOST}:${PORT} ==="
else
    echo "=== [2/2] Starting SGLang Native Qwen4 LoopUS K=${LOOP_K} on http://${HOST}:${PORT} ==="
fi

export SGLANG_QWEN4_LOOPUS_CKPT="$(realpath "$CKPT_PATH")"

exec "$PYTHON_BIN" -m sglang.launch_server \
    --model-path "$VIRTUAL_MODEL_DIR" \
    --trust-remote-code \
    --reasoning-parser qwen3 \
    --host "$HOST" \
    --port "$PORT" \
    --context-length "$CONTEXT_LENGTH" \
    --mem-fraction-static "$MEM_FRACTION" \
    --mamba-full-memory-ratio "$MAMBA_FULL_MEMORY_RATIO" \
    "${MTP_ARGS[@]}"
