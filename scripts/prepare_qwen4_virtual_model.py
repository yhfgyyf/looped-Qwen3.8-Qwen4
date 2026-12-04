"""Create a 0-MB symlinked SGLang virtual model directory for Qwen4-35B-A3B-FP8 LoopUS.

Configures:
  - `architectures`: `["Qwen4ExpForConditionalGeneration"]`, `model_type`: `"qwen4_exp"`
  - Host CPU pinned-RAM N-gram offload (`ple_offload_embedding=True`, `ple_offload_backend="pinned"`,
    `ple_embedding_dtype="float8_e4m3fn"`) so the 20.48 GB N-gram table uses 0 MB GPU VRAM.
  - Native weight-sharing loop schedule (`loop_config`) when `num_loops >= 2`.
"""
import argparse
import json
import os

import torch


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--base_model_dir", type=str, required=True)
    ap.add_argument("--out_dir", type=str, required=True)
    ap.add_argument("--ckpt", type=str, default="", help="Optional LoopUS adapter .pt to auto-read loop_start/loop_end")
    ap.add_argument("--num_loops", type=int, default=3)
    ap.add_argument("--loop_start", type=int, default=12)
    ap.add_argument("--loop_end", type=int, default=27)
    ap.add_argument("--cpu_ngram", action="store_true", default=True, help="Keep 20 GB PLE N-gram table in pinned CPU RAM")
    args = ap.parse_args()

    loop_start, loop_end = args.loop_start, args.loop_end
    if args.ckpt and os.path.isfile(args.ckpt):
        ck = torch.load(args.ckpt, map_location="cpu", weights_only=True)
        cfg_ck = ck.get("config", {})
        loop_start = int(cfg_ck.get("loop_start", loop_start))
        loop_end = int(cfg_ck.get("loop_end", loop_end))

    os.makedirs(args.out_dir, exist_ok=True)
    for fn in os.listdir(args.base_model_dir):
        if fn == "config.json":
            continue
        src = os.path.abspath(os.path.join(args.base_model_dir, fn))
        dst = os.path.join(args.out_dir, fn)
        if os.path.lexists(dst):
            os.unlink(dst)
        os.symlink(src, dst)

    cfg = json.load(open(os.path.join(args.base_model_dir, "config.json"), "r", encoding="utf-8"))
    cfg["architectures"] = ["Qwen4ExpForConditionalGeneration"]
    cfg["model_type"] = "qwen4_exp"
    tc = cfg.get("text_config", cfg)
    tc["model_type"] = "qwen4_exp_text"
    if args.cpu_ngram:
        tc["ple_offload_embedding"] = True
        tc["ple_offload_backend"] = "pinned"
        tc["ple_embedding_dtype"] = "float8_e4m3fn"

    if args.num_loops >= 2:
        tc["loop_config"] = {
            "start": loop_start,
            "end": loop_end,
            "k": args.num_loops,
            "mode": "block",
            "beta": 0.0,
            "pin_routing": False,
            "decode_mode": "full",
        }
    else:
        tc.pop("loop_config", None)

    json.dump(cfg, open(os.path.join(args.out_dir, "config.json"), "w", encoding="utf-8"), indent=2)
    print(
        f"Prepared Qwen4 SGLang virtual model dir at {args.out_dir} "
        f"(K={args.num_loops}, core=L{loop_start}..L{loop_end}, cpu_ngram={args.cpu_ngram})"
    )


if __name__ == "__main__":
    main()
