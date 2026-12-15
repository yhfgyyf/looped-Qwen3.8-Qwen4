#!/usr/bin/env bash
# One-click Stage 2B Online Length-Aware RLTT-GRPO v2 for Qwen4-35B-A3B-FP8 (1x 96 GB GPU).
#
# Lossless P0-P6 accelerated pipeline (3.1x-3.7x end-to-end speedup):
#   - Sampling: Zero-Quant Lossless SGLang K=3 + Native MTP NEXTN(3/4) + LPT Longest-First + Async Verify
#   - Training: Fused W8A16 Triton Grouped MoE + Tiered Flash/Flex QSA + Triton GDN/RMSNorm
#               + 1-Pass Fused LMHead + Merged RefLogP + CPU Pinned (h0,h1) Cache + QSA-First SelCkpt
#   - 100% resumable across iterations and mid-rollout!
#
# Usage:
#   MODEL_DIR=/path/to/Qwen4-35B-A3B-FP8 \
#   S2A_CKPT=/path/to/stage2a/loopus_adapter.pt \
#   PROMPTS_JSONL=/path/to/verifiable_prompts.jsonl \
#   PACK_DIR=./work/packed_qwen4_v3 \
#   NUM_ITERS=2 EPOCHS=1 \
#   bash scripts/train_qwen4_v3_rltt.sh
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "$SCRIPT_DIR/.." && pwd)"

PYTHON_BIN="${PYTHON_BIN:-python3}"
SGLANG_PYTHON="${SGLANG_PYTHON:-$PYTHON_BIN}"
MODEL_DIR="${MODEL_DIR:?Please set MODEL_DIR=/path/to/Qwen4-35B-A3B-FP8}"
S2A_CKPT="${S2A_CKPT:?Please set S2A_CKPT=/path/to/stage2a/loopus_adapter.pt}"
PROMPTS_JSONL="${PROMPTS_JSONL:?Please set PROMPTS_JSONL=/path/to/verifiable_prompts.jsonl}"
PACK_DIR="${PACK_DIR:-$REPO_ROOT/work/packed_qwen4_v3}"
OUT_DIR="${OUT_DIR:-$REPO_ROOT/outputs/qwen4_35b_loopus_v3_stage2b_rltt}"
VIRTUAL_K3_DIR="${VIRTUAL_K3_DIR:-$REPO_ROOT/work/sglang_qwen4_virtual_k3}"

NUM_ITERS="${NUM_ITERS:-2}"
EPOCHS="${EPOCHS:-1}"
GROUP_SIZE="${GROUP_SIZE:-8}"
PORT="${PORT:-30033}"
GEN_WORKERS="${GEN_WORKERS:-10}"
VER_WORKERS="${VER_WORKERS:-20}"
MAX_CACHE_H01_GB="${MAX_CACHE_H01_GB:-64.0}"
ENABLE_MTP="${ENABLE_MTP:-1}"

cd "$REPO_ROOT"
mkdir -p "$OUT_DIR"

echo "=== [0] Preparing 0-MB Qwen4 virtual K=3 model dir ==="
"$PYTHON_BIN" "$REPO_ROOT/scripts/prepare_qwen4_virtual_model.py" \
    --base_model_dir "$MODEL_DIR" \
    --out_dir "$VIRTUAL_K3_DIR" \
    --ckpt "$S2A_CKPT" \
    --num_loops 3

compute_lrs() {
    "$PYTHON_BIN" - "$1" "$NUM_ITERS" <<'PY'
import math, sys
it, n = int(sys.argv[1]), max(1, int(sys.argv[2]))
mult = 1.0 if n <= 1 else (0.25 + 0.75 * 0.5 * (1.0 + math.cos(math.pi * (it - 1) / (n - 1))))
print(f"{1.0e-4 * mult:.6e} {2.0e-5 * mult:.6e} {4.0e-5 * mult:.6e}")
PY
}

MTP_ARGS=()
if [ "$ENABLE_MTP" = "0" ]; then
    MTP_ARGS+=(--disable_mtp)
fi

CUR_CKPT="$S2A_CKPT"
for IT in $(seq 1 "$NUM_ITERS"); do
    NEXT_CKPT="$OUT_DIR/iter${IT}_adapter.pt"
    if [ -f "$NEXT_CKPT" ]; then
        echo -e "\n=== [Iter ${IT}/${NUM_ITERS}] Already completed ($NEXT_CKPT) — skipping ==="
        CUR_CKPT="$NEXT_CKPT"
        continue
    fi

    read -r LR_GATE LR_LORA LR_ROUTER <<< "$(compute_lrs "$IT")"
    echo -e "\n=== [Iter ${IT}/${NUM_ITERS}] Step 1+2: Zero-Quant SGLang K=3 G=${GROUP_SIZE} Online Rollouts + Async Verify ==="
    "$PYTHON_BIN" -m loopus_qwen4.rltt_rollout \
        --model_dir "$MODEL_DIR" \
        --virtual_k3_dir "$VIRTUAL_K3_DIR" \
        --prompts "$PROMPTS_JSONL" \
        --ckpt "$CUR_CKPT" \
        --out "$OUT_DIR/iter${IT}_rollouts.jsonl" \
        --sglang_python "$SGLANG_PYTHON" \
        --rl_iter "$IT" \
        --group_size "$GROUP_SIZE" \
        --port "$PORT" \
        --gen_workers "$GEN_WORKERS" \
        --ver_workers "$VER_WORKERS" \
        "${MTP_ARGS[@]}"

    echo -e "\n=== [Iter ${IT}/${NUM_ITERS}] Step 3: Optimized Balanced Dr.GRPO RLTT Update (lr=${LR_GATE}/${LR_LORA}/${LR_ROUTER}) ==="
    "$PYTHON_BIN" -m loopus_qwen4.train_v3_rltt_grpo \
        --model_dir "$MODEL_DIR" \
        --rollouts "$OUT_DIR/iter${IT}_rollouts.jsonl" \
        --init_ckpt "$CUR_CKPT" \
        --s2a_ref_ckpt "$S2A_CKPT" \
        --out_ckpt "$NEXT_CKPT" \
        --latest_ckpt "$OUT_DIR/loopus_adapter.pt" \
        --log_path "$OUT_DIR/rltt_train_log.jsonl" \
        --pack_dir "$PACK_DIR" \
        --rl_iter "$IT" \
        --epochs "$EPOCHS" \
        --lr_gate "$LR_GATE" \
        --lr_lora "$LR_LORA" \
        --lr_router "$LR_ROUTER" \
        --max_cache_h01_gb "$MAX_CACHE_H01_GB"
    CUR_CKPT="$NEXT_CKPT"
done

echo -e "\n=== Stage 2B RLTT-GRPO Complete! Final adapter: $OUT_DIR/loopus_adapter.pt ==="
