#!/usr/bin/env bash
# One-click Stage 2B Online Length-Aware RLTT-GRPO v2 for Qwen4-35B-A3B-FP8 (1x 96 GB GPU).
#
# Runs iterative online SGLang K=3 G=8 rollouts + parallel sandbox verification + balanced Dr.GRPO updates
# anchored to your Stage 2A decoupled checkpoint (`share_lora_k1=False`).
#
# Usage:
#   MODEL_DIR=/path/to/Qwen4-35B-A3B-FP8 \
#   S2A_CKPT=/path/to/stage2a/loopus_adapter.pt \
#   PROMPTS_JSONL=/path/to/verifiable_prompts.jsonl \
#   PACK_DIR=./work/packed_qwen4_v3 \
#   NUM_ITERS=2 \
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
GROUP_SIZE="${GROUP_SIZE:-8}"
PORT="${PORT:-30033}"

cd "$REPO_ROOT"
mkdir -p "$OUT_DIR"

echo "=== [0] Preparing 0-MB Qwen4 virtual K=3 model dir ==="
"$PYTHON_BIN" "$REPO_ROOT/scripts/prepare_qwen4_virtual_model.py" \
    --base_model_dir "$MODEL_DIR" \
    --out_dir "$VIRTUAL_K3_DIR" \
    --ckpt "$S2A_CKPT" \
    --num_loops 3

CUR_CKPT="$S2A_CKPT"
for IT in $(seq 1 "$NUM_ITERS"); do
    echo -e "\n=== [Iter ${IT}/${NUM_ITERS}] Step 1+2: SGLang K=3 G=${GROUP_SIZE} Online Rollouts + Verification ==="
    "$PYTHON_BIN" -m loopus_qwen4.rltt_rollout \
        --model_dir "$MODEL_DIR" \
        --virtual_k3_dir "$VIRTUAL_K3_DIR" \
        --prompts "$PROMPTS_JSONL" \
        --ckpt "$CUR_CKPT" \
        --out "$OUT_DIR/iter${IT}_rollouts.jsonl" \
        --sglang_python "$SGLANG_PYTHON" \
        --rl_iter "$IT" \
        --group_size "$GROUP_SIZE" \
        --port "$PORT"

    echo -e "\n=== [Iter ${IT}/${NUM_ITERS}] Step 3: Balanced Dr.GRPO RLTT Update (Stage 2A Ref KL) ==="
    NEXT_CKPT="$OUT_DIR/iter${IT}_adapter.pt"
    "$PYTHON_BIN" -m loopus_qwen4.train_v3_rltt_grpo \
        --model_dir "$MODEL_DIR" \
        --rollouts "$OUT_DIR/iter${IT}_rollouts.jsonl" \
        --init_ckpt "$CUR_CKPT" \
        --s2a_ref_ckpt "$S2A_CKPT" \
        --out_ckpt "$NEXT_CKPT" \
        --latest_ckpt "$OUT_DIR/loopus_adapter.pt" \
        --log_path "$OUT_DIR/rltt_train_log.jsonl" \
        --pack_dir "$PACK_DIR" \
        --rl_iter "$IT"
    CUR_CKPT="$NEXT_CKPT"
done

echo -e "\n=== Stage 2B RLTT-GRPO Complete! Final adapter: $OUT_DIR/loopus_adapter.pt ==="
