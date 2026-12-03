"""Plan B: Memory-efficient 128x128 block-wise FP8 linear with on-the-fly BF16 dequant
autograd and pass-gated LoRA for Qwen3.8-27B-FP8 (Qwen3_5ForCausalLM).

Resident weights stay in float8_e4m3fn (~27 GiB total for 27B text backbone),
leaving ~68 GiB free VRAM on a 96 GB GPU for LoopUS post-training at 4k-8k+ seq len.
"""
import json
import math
import os
from typing import Optional

import torch
import torch.nn as nn
import torch.nn.functional as F
from safetensors import safe_open
from transformers import AutoConfig, Qwen3_5ForCausalLM


@torch.compile(dynamic=False)
def dequant_fp8_block128(w_fp8: torch.Tensor, scale_inv: torch.Tensor) -> torch.Tensor:
    """Dequantize [M, N] float8_e4m3fn with [M//128, N//128] bf16 block scale_inv."""
    m, n = w_fp8.shape
    return (
        w_fp8.to(torch.bfloat16).view(m // 128, 128, n // 128, 128)
        * scale_inv[:, None, :, None]
    ).reshape(m, n)


class _FP8BlockLinearFn(torch.autograd.Function):
    @staticmethod
    def forward(
        ctx,
        x: torch.Tensor,
        w_fp8: torch.Tensor,
        scale_inv: torch.Tensor,
        lora_A: Optional[torch.Tensor],
        lora_B: Optional[torch.Tensor],
        lora_scaling: float,
    ) -> torch.Tensor:
        w_bf16 = dequant_fp8_block128(w_fp8, scale_inv)
        y = F.linear(x, w_bf16)
        del w_bf16
        if lora_A is not None and lora_B is not None:
            # x: [..., N], lora_A: [r, N], lora_B: [M, r]
            h = F.linear(x, lora_A)
            y = y + F.linear(h, lora_B) * lora_scaling
            ctx.save_for_backward(x, w_fp8, scale_inv, lora_A, lora_B, h)
        else:
            ctx.save_for_backward(x, w_fp8, scale_inv)
        ctx.has_lora = lora_A is not None and lora_B is not None
        ctx.lora_scaling = lora_scaling
        return y

    @staticmethod
    def backward(ctx, grad_y: torch.Tensor):
        if ctx.has_lora:
            x, w_fp8, scale_inv, lora_A, lora_B, h = ctx.saved_tensors
        else:
            x, w_fp8, scale_inv = ctx.saved_tensors
            lora_A = lora_B = h = None

        grad_x = grad_A = grad_B = None
        if ctx.needs_input_grad[0]:
            w_bf16 = dequant_fp8_block128(w_fp8, scale_inv)
            grad_x = F.linear(grad_y, w_bf16.t())
            del w_bf16

        if ctx.has_lora:
            s = ctx.lora_scaling
            # Flatten leading dims to 2D for matmul
            gy2d = grad_y.reshape(-1, grad_y.shape[-1])
            x2d = x.reshape(-1, x.shape[-1])
            h2d = h.reshape(-1, h.shape[-1])
            if ctx.needs_input_grad[4]:  # lora_B [M, r]
                grad_B = (gy2d.t() @ h2d) * s
            # grad_h = (gy2d @ lora_B) * s -> [BT, r]
            grad_h = F.linear(gy2d, lora_B.t()) * s
            if ctx.needs_input_grad[3]:  # lora_A [r, N]
                grad_A = grad_h.t() @ x2d
            if ctx.needs_input_grad[0]:
                grad_x = grad_x + F.linear(grad_h, lora_A.t()).reshape_as(x)

        return grad_x, None, None, grad_A, grad_B, None


class FP8BlockLinear(nn.Module):
    """Frozen 128x128 block-wise FP8 linear layer with optional pass-gated BF16 LoRA."""

    def __init__(self, in_features: int, out_features: int):
        super().__init__()
        assert in_features % 128 == 0 and out_features % 128 == 0
        self.in_features = in_features
        self.out_features = out_features
        self.register_buffer(
            "weight_fp8",
            torch.empty((out_features, in_features), dtype=torch.float8_e4m3fn, device="meta"),
        )
        self.register_buffer(
            "weight_scale_inv",
            torch.empty((out_features // 128, in_features // 128), dtype=torch.bfloat16, device="meta"),
        )
        self.lora_r: int = 0
        self.lora_scaling: float = 0.0
        self.lora_A: Optional[nn.Parameter] = None
        self.lora_B: Optional[nn.Parameter] = None
        self.lora_enabled: bool = False

    def attach_lora(self, r: int, alpha: float, device: torch.device):
        self.lora_r = r
        self.lora_scaling = alpha / float(r)
        # Keep FP32 master weights for accurate small-LR AdamW updates
        self.lora_A = nn.Parameter(torch.empty((r, self.in_features), dtype=torch.float32, device=device))
        self.lora_B = nn.Parameter(torch.zeros((self.out_features, r), dtype=torch.float32, device=device))
        nn.init.kaiming_uniform_(self.lora_A, a=math.sqrt(5))
        self.lora_enabled = True

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if self.lora_enabled and self.lora_A is not None:
            return _FP8BlockLinearFn.apply(
                x,
                self.weight_fp8,
                self.weight_scale_inv,
                self.lora_A.to(x.dtype),
                self.lora_B.to(x.dtype),
                self.lora_scaling,
            )
        return _FP8BlockLinearFn.apply(
            x, self.weight_fp8, self.weight_scale_inv, None, None, 0.0
        )


def _set_module(root: nn.Module, path: str, new_mod: nn.Module):
    parts = path.split(".")
    parent = root
    for p in parts[:-1]:
        parent = getattr(parent, p)
    setattr(parent, parts[-1], new_mod)


def load_qwen35_text_fp8(
    model_dir: str,
    device: str = "cuda",
    attn_implementation: str = "sdpa",
) -> Qwen3_5ForCausalLM:
    """Load Qwen3.8-27B-FP8 text-only CausalLM directly onto GPU with FP8 weights resident."""
    full_cfg = AutoConfig.from_pretrained(model_dir)
    text_cfg = full_cfg.text_config
    text_cfg._attn_implementation = attn_implementation
    text_cfg.use_cache = False

    idx = json.load(open(os.path.join(model_dir, "model.safetensors.index.json")))
    wm = idx["weight_map"]

    # Identify all language_model FP8 modules from index keys ending in .weight_scale_inv
    fp8_module_paths = set()
    for k in wm:
        if k.startswith("model.language_model.") and k.endswith(".weight_scale_inv"):
            mod_path = k[len("model.language_model.") : -len(".weight_scale_inv")]
            fp8_module_paths.add("model." + mod_path)

    with torch.device("meta"):
        model = Qwen3_5ForCausalLM(text_cfg)

    # Replace target nn.Linear modules with FP8BlockLinear on meta device
    replaced = 0
    for mod_path in sorted(fp8_module_paths):
        mod = model.get_submodule(mod_path)
        assert isinstance(mod, nn.Linear), f"Expected nn.Linear at {mod_path}, got {type(mod)}"
        _set_module(model, mod_path, FP8BlockLinear(mod.in_features, mod.out_features))
        replaced += 1

    # Group safetensor files to stream each file once
    by_file: dict[str, list[str]] = {}
    for k, fn in wm.items():
        if k.startswith("model.language_model.") or k == "lm_head.weight":
            by_file.setdefault(fn, []).append(k)

    dev = torch.device(device)
    loaded_keys = 0
    for fn, keys in sorted(by_file.items()):
        fp = os.path.join(model_dir, fn)
        with safe_open(fp, framework="pt", device=device) as f:
            for k in keys:
                tensor = f.get_tensor(k)
                if k == "lm_head.weight":
                    model.lm_head.weight = nn.Parameter(tensor.to(torch.bfloat16), requires_grad=False)
                    loaded_keys += 1
                    continue
                rel = "model." + k[len("model.language_model.") :]
                if rel.endswith(".weight_scale_inv"):
                    mod_path = rel[: -len(".weight_scale_inv")]
                    mod = model.get_submodule(mod_path)
                    mod.weight_scale_inv = tensor.to(torch.bfloat16).contiguous()
                elif rel.endswith(".weight") and rel[: -len(".weight")] in fp8_module_paths:
                    mod_path = rel[: -len(".weight")]
                    mod = model.get_submodule(mod_path)
                    mod.weight_fp8 = tensor.contiguous()
                else:
                    mod_path, attr = rel.rsplit(".", 1)
                    mod = model.get_submodule(mod_path)
                    t_bf16 = tensor.to(torch.bfloat16) if tensor.is_floating_point() else tensor
                    setattr(mod, attr, nn.Parameter(t_bf16, requires_grad=False))
                loaded_keys += 1

    # Materialize any remaining meta buffers (e.g., rotary_emb inv_freq)
    if getattr(model.model.rotary_emb, "inv_freq", None) is not None and model.model.rotary_emb.inv_freq.is_meta:
        from transformers.models.qwen3_5.modeling_qwen3_5 import Qwen3_5TextRotaryEmbedding
        model.model.rotary_emb = Qwen3_5TextRotaryEmbedding(config=text_cfg, device=dev)

    # Verify zero meta tensors remain
    meta_left = [n for n, p in model.named_parameters() if p.is_meta] + [
        n for n, b in model.named_buffers() if b.is_meta
    ]
    assert not meta_left, f"Meta tensors remaining: {meta_left[:10]}"

    # Freeze all base parameters
    for p in model.parameters():
        p.requires_grad_(False)

    mem_gb = torch.cuda.memory_allocated(dev) / 1e9
    print(
        f"[load_qwen35_text_fp8] Loaded {loaded_keys} tensors, replaced {replaced} FP8BlockLinear layers. "
        f"GPU mem={mem_gb:.2f} GB"
    )
    return model
