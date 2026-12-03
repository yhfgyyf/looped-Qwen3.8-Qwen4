#!/usr/bin/env bash
# One-click installer: patch a local SGLang repository with native LoopUS K-loop runtime.
# Usage:
#   SGLANG_DIR=/path/to/sglang bash scripts/apply_sglang_patch.sh
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "$SCRIPT_DIR/.." && pwd)"
SGLANG_DIR="${SGLANG_DIR:-${1:-}}"

if [ -z "$SGLANG_DIR" ] || [ ! -d "$SGLANG_DIR/python/sglang/srt/models" ]; then
    echo "Usage: SGLANG_DIR=/path/to/sglang bash scripts/apply_sglang_patch.sh"
    echo "Error: '$SGLANG_DIR/python/sglang/srt/models' not found."
    exit 1
fi

echo "[1/2] Installing qwen3_5_loopus.py -> $SGLANG_DIR/python/sglang/srt/models/"
cp "$REPO_ROOT/sglang_loopus/qwen3_5_loopus.py" "$SGLANG_DIR/python/sglang/srt/models/qwen3_5_loopus.py"

echo "[2/2] Applying qwen3_5_loopus.patch to python/sglang/srt/models/qwen3_5.py"
if grep -q "install_loopus_from_env" "$SGLANG_DIR/python/sglang/srt/models/qwen3_5.py"; then
    echo "  -> Patch already applied (install_loopus_from_env detected). Skipping."
else
    git -C "$SGLANG_DIR" apply --check "$REPO_ROOT/sglang_loopus/qwen3_5_loopus.patch"
    git -C "$SGLANG_DIR" apply "$REPO_ROOT/sglang_loopus/qwen3_5_loopus.patch"
    echo "  -> Patch applied cleanly!"
fi

echo "Done! SGLang LoopUS runtime is ready (activates ONLY when SGLANG_LOOPUS_CKPT is set)."
