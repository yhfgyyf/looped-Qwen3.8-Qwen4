"""Native SGLang LoopUS runtime for Qwen4-Exp / Qwen4-35B-A3B-FP8.

Activated ONLY when the environment variable `SGLANG_QWEN4_LOOPUS_CKPT` is set.
Because Qwen4-35B-A3B-FP8 keeps attention, GatedDeltaNet, and shared_expert weights in
native BF16 (while routed experts are FP8 and the 20 GB N-gram table is offloaded to
pinned host RAM), Core LoRA deltas (`share_lora_k1=True`) are merged directly into the
16 real core layers' BF16 weights once at load time (zero forward-hook overhead, 100%
compatible with `finalize_fused_in_proj()`, weight-sharing `_clone_with_layer_id`, and
CUDA Graphs). At inference time, only `in_gate`, `out_gate`, and `step_embed` run between
loop passes.
"""
import logging
import os
from typing import Dict, Optional

import torch
import torch.nn as nn
import torch.nn.functional as F

logger = logging.getLogger(__name__)


def get_qwen4_loopus_ckpt() -> Optional[str]:
    p = os.environ.get("SGLANG_QWEN4_LOOPUS_CKPT", "").strip()
    return p if p else None


class _GroupedRMSNorm(nn.Module):
    def __init__(self, dim: int, group_size: int = 2048, eps: float = 1e-6):
        super().__init__()
        assert dim % group_size == 0
        self.dim = dim
        self.group_size = group_size
        self.weight = nn.Parameter(torch.ones(dim, dtype=torch.float32))
        self.eps = eps

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        orig_shape = x.shape
        xf = x.float().view(*orig_shape[:-1], -1, self.group_size)
        y = xf * torch.rsqrt(xf.pow(2).mean(dim=-1, keepdim=True) + self.eps)
        y = y.reshape(orig_shape)
        return (y * self.weight).to(x.dtype)


class _SelectiveGate(nn.Module):
    def __init__(self, dim: int, group_size: int = 2048, bottleneck: int = 512):
        super().__init__()
        self.norm_a = _GroupedRMSNorm(dim, group_size=group_size)
        self.norm_b = _GroupedRMSNorm(dim, group_size=group_size)
        self.fc1 = nn.Linear(dim * 2, bottleneck, bias=True, dtype=torch.float32)
        self.fc2 = nn.Linear(bottleneck, dim, bias=True, dtype=torch.float32)

    def forward(self, a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
        dt = a.dtype
        inp = torch.cat([self.norm_a(a), self.norm_b(b)], dim=-1)
        h = F.silu(F.linear(inp, self.fc1.weight.to(dt), self.fc1.bias.to(dt)))
        out = F.linear(h, self.fc2.weight.to(dt), self.fc2.bias.to(dt))
        return torch.sigmoid(out.float()).to(dt)


class Qwen4LoopUSRuntime(nn.Module):
    """Holds Qwen4 LoopUS gates + step_embed and merges shared Core LoRA into BF16 core weights."""

    def __init__(self, ckpt_path: str, hidden_size: int, hc_count: int, device: torch.device):
        super().__init__()
        ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=True)
        cfg = ckpt["config"]
        sd = ckpt["state_dict"]

        self.loop_start: int = int(cfg["loop_start"])
        self.loop_end: int = int(cfg["loop_end"])
        self.core_len: int = self.loop_end - self.loop_start + 1
        self.max_loops: int = int(cfg["max_loops"])
        self.lora_scale: float = float(cfg["lora_alpha"]) / float(cfg["lora_r"])
        self.share_lora_k1: bool = bool(cfg.get("share_lora_k1", True))
        assert self.share_lora_k1, "Qwen4 SGLang BF16 weight-merge requires share_lora_k1=True"

        hc_hidden = hidden_size * hc_count
        bottleneck = int(cfg["gate_bottleneck"])
        self.in_gate = _SelectiveGate(hc_hidden, group_size=hidden_size, bottleneck=bottleneck)
        self.out_gate = _SelectiveGate(hc_hidden, group_size=hidden_size, bottleneck=bottleneck)
        self.step_embed = nn.Embedding(self.max_loops, hc_hidden, dtype=torch.float32)

        in_sd = {k[len("in_gate."):]: v for k, v in sd.items() if k.startswith("in_gate.")}
        out_sd = {k[len("out_gate."):]: v for k, v in sd.items() if k.startswith("out_gate.")}
        self.in_gate.load_state_dict(in_sd, strict=True)
        self.out_gate.load_state_dict(out_sd, strict=True)
        self.step_embed.weight.data.copy_(sd["step_embed.weight"])
        self.to(device=device)

        self._lora_sd: Dict[str, torch.Tensor] = {
            k: v for k, v in sd.items() if k.startswith("base.model.layers.")
        }

    @torch.no_grad()
    def merge_core_lora_into_bf16_layers(self, layers: nn.ModuleList) -> int:
        """Merge LoRA deltas directly into the 16 real core layers' BF16 weights before fusion/cloning."""
        merged = 0

        def _add_delta(weight: torch.Tensor, row_start: int, key_prefix: str):
            A = self._lora_sd[f"{key_prefix}.lora_A"].to(device=weight.device, dtype=torch.float32)
            B = self._lora_sd[f"{key_prefix}.lora_B"].to(device=weight.device, dtype=torch.float32)
            delta = (B @ A) * self.lora_scale  # [out_dim, in_dim]
            out_dim = delta.shape[0]
            assert weight.dtype == torch.bfloat16, f"Expected BF16 weight for {key_prefix}, got {weight.dtype}"
            weight.data[row_start : row_start + out_dim].add_(delta.to(torch.bfloat16))

        for lid in range(self.loop_start, self.loop_end + 1):
            layer = layers[lid]
            pfx = f"base.model.layers.{lid}"

            # 1. Shared Expert MLP (BF16)
            se = layer.mlp.shared_expert
            inter = self._lora_sd[f"{pfx}.mlp.shared_expert.gate_proj.lora_B"].shape[0]
            _add_delta(se.gate_up_proj.weight, 0, f"{pfx}.mlp.shared_expert.gate_proj")
            _add_delta(se.gate_up_proj.weight, inter, f"{pfx}.mlp.shared_expert.up_proj")
            _add_delta(se.down_proj.weight, 0, f"{pfx}.mlp.shared_expert.down_proj")
            merged += 3

            # 2. GatedDeltaNet or Qwen Sparse Attention (BF16)
            if hasattr(layer, "linear_attn"):
                qkv_dim = self._lora_sd[f"{pfx}.linear_attn.in_proj_qkv.lora_B"].shape[0]
                _add_delta(layer.linear_attn.in_proj_qkvz.weight, 0, f"{pfx}.linear_attn.in_proj_qkv")
                _add_delta(layer.linear_attn.in_proj_qkvz.weight, qkv_dim, f"{pfx}.linear_attn.in_proj_z")
                _add_delta(layer.linear_attn.out_proj.weight, 0, f"{pfx}.linear_attn.out_proj")
                merged += 3
            else:
                q_sz = self._lora_sd[f"{pfx}.self_attn.q_proj.lora_B"].shape[0]
                k_sz = self._lora_sd[f"{pfx}.self_attn.k_proj.lora_B"].shape[0]
                _add_delta(layer.qkv_proj.weight, 0, f"{pfx}.self_attn.q_proj")
                _add_delta(layer.qkv_proj.weight, q_sz, f"{pfx}.self_attn.k_proj")
                _add_delta(layer.qkv_proj.weight, q_sz + k_sz, f"{pfx}.self_attn.v_proj")
                _add_delta(layer.o_proj.weight, 0, f"{pfx}.self_attn.o_proj")
                merged += 4

        self._lora_sd.clear()
        logger.info(
            "[Qwen4 LoopUS SGLang] Merged %d BF16 Core LoRA adapters into L%d..L%d (scale=%.2f)",
            merged, self.loop_start, self.loop_end, self.lora_scale,
        )
        return merged
