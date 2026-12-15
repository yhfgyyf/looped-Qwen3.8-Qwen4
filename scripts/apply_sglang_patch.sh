#!/usr/bin/env bash
# One-click installer: patch a local SGLang repository with native LoopUS K-loop runtimes
# for Qwen4-35B-A3B-FP8 (v1 shared + v3 decoupled + native MTP NEXTN) AND Qwen3.5/Qwen3.8-27B-FP8.
#
# Usage:
#   SGLANG_DIR=/path/to/sglang bash scripts/apply_sglang_patch.sh
#   SGLANG_DIR=/path/to/sglang TARGET=qwen4 bash scripts/apply_sglang_patch.sh
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "$SCRIPT_DIR/.." && pwd)"
SGLANG_DIR="${SGLANG_DIR:-${1:-}}"
PYTHON_BIN="${PYTHON_BIN:-python3}"
TARGET="${TARGET:-all}"   # all | qwen4 | qwen38

if [ -z "$SGLANG_DIR" ] || [ ! -d "$SGLANG_DIR/python/sglang/srt/models" ]; then
    echo "Usage: SGLANG_DIR=/path/to/sglang [TARGET=all|qwen4|qwen38] bash scripts/apply_sglang_patch.sh"
    echo "Error: '$SGLANG_DIR/python/sglang/srt/models' not found."
    exit 1
fi

if [ "$TARGET" = "all" ] || [ "$TARGET" = "qwen38" ]; then
    echo "[1/3] Installing Qwen3.5 / Qwen3.8 LoopUS runtime -> $SGLANG_DIR/python/sglang/srt/models/"
    cp "$REPO_ROOT/sglang_loopus/qwen3_5_loopus.py" "$SGLANG_DIR/python/sglang/srt/models/qwen3_5_loopus.py"

    echo "[2/3] Applying qwen3_5_loopus.patch to python/sglang/srt/models/qwen3_5.py"
    if grep -q "install_loopus_from_env" "$SGLANG_DIR/python/sglang/srt/models/qwen3_5.py"; then
        echo "  -> Patch already applied (install_loopus_from_env detected). Skipping."
    elif git -C "$SGLANG_DIR" apply --check "$REPO_ROOT/sglang_loopus/qwen3_5_loopus.patch" 2>/dev/null; then
        git -C "$SGLANG_DIR" apply "$REPO_ROOT/sglang_loopus/qwen3_5_loopus.patch"
        echo "  -> Patch applied cleanly!"
    else
        echo "  -> Warning: qwen3_5_loopus.patch did not match this SGLang commit (see sglang_loopus/SGLANG_BASE_COMMIT.txt)."
        if [ "$TARGET" = "qwen38" ]; then
            exit 1
        fi
        echo "  -> Continuing to install Qwen4-Exp LoopUS patch..."
    fi
fi

if [ "$TARGET" = "all" ] || [ "$TARGET" = "qwen4" ]; then
    echo "[3/3] Installing Qwen4-Exp LoopUS runtime & patches (v1+v3 + MTP NEXTN + </think>)"
    "$PYTHON_BIN" "$REPO_ROOT/sglang_loopus/apply_qwen4_sglang_patch.py" --sglang_dir "$SGLANG_DIR"
fi

echo "Done! SGLang LoopUS runtimes are ready:"
echo "  - Qwen3.5/3.8 activates ONLY when SGLANG_LOOPUS_CKPT is set."
echo "  - Qwen4-Exp   activates ONLY when SGLANG_QWEN4_LOOPUS_CKPT is set."
