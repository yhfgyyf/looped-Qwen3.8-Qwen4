"""Create a 0-MB extra-disk virtual K-loop model directory for SGLang native LoopUS serving.

Symlinks all safetensors/tokenizer files from `--base_model_dir` and rewrites `config.json`
so the core layers `[loop_start .. loop_end]` are unrolled K times, giving each loop pass
its own independent RadixAttention KV cache and GatedDeltaNet recurrent/conv1d state slots.
"""
import argparse
import json
import os
import re
from pathlib import Path

import torch

_LAYER_RE = re.compile(r"((?:model\.)?layers\.)(\d+)(\..*)")


def remap_layer_name(name: str, loop_start: int, core_len: int, num_loops: int) -> list[str]:
    if num_loops <= 1:
        return [name]
    m = _LAYER_RE.match(name)
    if not m:
        return [name]
    prefix, lid_s, suffix = m.groups()
    lid = int(lid_s)
    loop_end = loop_start + core_len - 1
    if lid < loop_start:
        return [name]
    if lid <= loop_end:
        off = lid - loop_start
        return [f"{prefix}{loop_start + p * core_len + off}{suffix}" for p in range(num_loops)]
    return [f"{prefix}{lid + (num_loops - 1) * core_len}{suffix}"]


def prepare_virtual_model(
    base_model_dir: str,
    out_dir: str,
    num_loops: int = 3,
    loop_start: int = 24,
    loop_end: int = 39,
):
    base = Path(base_model_dir).resolve()
    out = Path(out_dir).resolve()
    out.mkdir(parents=True, exist_ok=True)

    # 1. Symlink all model files except config.json
    for item in base.iterdir():
        if item.name == "config.json":
            continue
        dst = out / item.name
        if dst.exists() or dst.is_symlink():
            dst.unlink()
        dst.symlink_to(item)

    # 2. Rewrite config.json with K-unrolled layer_types, num_hidden_layers, and quantization ignores
    cfg = json.loads((base / "config.json").read_text(encoding="utf-8"))
    tcfg = cfg.get("text_config", cfg)

    orig_layers = int(tcfg["num_hidden_layers"])
    core_len = loop_end - loop_start + 1
    assert 0 <= loop_start <= loop_end < orig_layers, f"Invalid loop range [{loop_start}, {loop_end}] for {orig_layers} layers"

    new_layers = orig_layers + (num_loops - 1) * core_len
    tcfg["num_hidden_layers"] = new_layers

    if "layer_types" in tcfg and isinstance(tcfg["layer_types"], list):
        lt = tcfg["layer_types"]
        enc = lt[:loop_start]
        core = lt[loop_start : loop_end + 1]
        dec = lt[loop_end + 1 :]
        tcfg["layer_types"] = enc + core * num_loops + dec
        assert len(tcfg["layer_types"]) == new_layers

    # Remap quantization_config.modules_to_not_convert (and ignore if present)
    qcfg = cfg.get("quantization_config")
    if isinstance(qcfg, dict):
        for key in ("modules_to_not_convert", "ignore"):
            if key in qcfg and isinstance(qcfg[key], list):
                remapped = []
                for entry in qcfg[key]:
                    remapped.extend(remap_layer_name(entry, loop_start, core_len, num_loops))
                qcfg[key] = remapped

    (out / "config.json").write_text(json.dumps(cfg, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(
        f"[prepare_virtual_model] Created virtual K={num_loops} model dir at {out} "
        f"({orig_layers} -> {new_layers} layers, core={loop_start}..{loop_end}, 0 MB extra weights)"
    )


def main():
    ap = argparse.ArgumentParser(description="Generate 0-MB virtual K-loop model dir for SGLang")
    ap.add_argument("--base_model_dir", type=str, required=True)
    ap.add_argument("--out_dir", type=str, required=True)
    ap.add_argument("--ckpt", type=str, default="", help="Optional LoopUS .pt checkpoint to auto-read loop_start/loop_end")
    ap.add_argument("--num_loops", type=int, default=3)
    ap.add_argument("--loop_start", type=int, default=24)
    ap.add_argument("--loop_end", type=int, default=39)
    a = ap.parse_args()

    ls, le = a.loop_start, a.loop_end
    if a.ckpt and os.path.exists(a.ckpt):
        c = torch.load(a.ckpt, map_location="cpu", weights_only=True)["config"]
        ls, le = int(c["loop_start"]), int(c["loop_end"])

    prepare_virtual_model(a.base_model_dir, a.out_dir, a.num_loops, ls, le)


if __name__ == "__main__":
    main()
