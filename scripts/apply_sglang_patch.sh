#!/usr/bin/env bash
# One-click installer: patch a local SGLang repository with native LoopUS K-loop runtimes
# for BOTH Qwen3.5 / Qwen3.8-27B-FP8 AND Qwen4-35B-A3B-FP8 (CPU N-gram + BF16 Core LoRA merge).
#
# Usage:
#   SGLANG_DIR=/path/to/sglang bash scripts/apply_sglang_patch.sh
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "$SCRIPT_DIR/.." && pwd)"
SGLANG_DIR="${SGLANG_DIR:-${1:-}}"
PYTHON_BIN="${PYTHON_BIN:-python3}"

if [ -z "$SGLANG_DIR" ] || [ ! -d "$SGLANG_DIR/python/sglang/srt/models" ]; then
    echo "Usage: SGLANG_DIR=/path/to/sglang bash scripts/apply_sglang_patch.sh"
    echo "Error: '$SGLANG_DIR/python/sglang/srt/models' not found."
    exit 1
fi

echo "[1/3] Installing Qwen3.5 / Qwen3.8 LoopUS runtime -> $SGLANG_DIR/python/sglang/srt/models/"
cp "$REPO_ROOT/sglang_loopus/qwen3_5_loopus.py" "$SGLANG_DIR/python/sglang/srt/models/qwen3_5_loopus.py"

echo "[2/3] Applying qwen3_5_loopus.patch to python/sglang/srt/models/qwen3_5.py"
if grep -q "install_loopus_from_env" "$SGLANG_DIR/python/sglang/srt/models/qwen3_5.py"; then
    echo "  -> Patch already applied (install_loopus_from_env detected). Skipping."
else
    git -C "$SGLANG_DIR" apply --check "$REPO_ROOT/sglang_loopus/qwen3_5_loopus.patch"
    git -C "$SGLANG_DIR" apply "$REPO_ROOT/sglang_loopus/qwen3_5_loopus.patch"
    echo "  -> Patch applied cleanly!"
fi

echo "[3/3] Installing Qwen4-Exp LoopUS runtime & patches (if qwen4_exp.py is present)"
"$PYTHON_BIN" "$REPO_ROOT/sglang_loopus/apply_qwen4_sglang_patch.py" --sglang_dir "$SGLANG_DIR"

echo "Done! SGLang LoopUS runtimes are ready:"
echo "  - Qwen3.5/3.8 activates ONLY when SGLANG_LOOPUS_CKPT is set."
echo "  - Qwen4-Exp   activates ONLY when SGLANG_QWEN4_LOOPUS_CKPT is set."
