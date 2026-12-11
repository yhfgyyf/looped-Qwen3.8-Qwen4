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
import copy
import logging
import os
from collections import OrderedDict
from typing import Dict, Optional, Sequence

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
        self.enable_router_lora: bool = bool(cfg.get("enable_router_lora", False))
        self.router_lora_scale: float = (
            float(cfg.get("router_lora_alpha", 16.0)) / float(cfg.get("router_lora_r", 16))
        )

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

    def _compute_delta(self, key_prefix: str, device: torch.device, scale: float) -> torch.Tensor:
        A = self._lora_sd[f"{key_prefix}.lora_A"].to(device=device, dtype=torch.float32)
        B = self._lora_sd[f"{key_prefix}.lora_B"].to(device=device, dtype=torch.float32)
        return (B @ A) * scale

    @staticmethod
    def _clone_linear_with_weight(mod: nn.Module, new_weight: torch.Tensor) -> nn.Module:
        c = copy.copy(mod)
        c._parameters = OrderedDict(mod._parameters)
        c._parameters["weight"] = nn.Parameter(new_weight, requires_grad=False)
        return c

    @torch.no_grad()
    def merge_core_lora_into_bf16_layers(self, layers: nn.ModuleList) -> int:
        """Merge LoRA deltas directly into the 16 real core layers' BF16 weights (share_lora_k1=True mode)."""
        merged = 0

        def _add_delta(weight: torch.Tensor, row_start: int, key_prefix: str, scale: float):
            delta = self._compute_delta(key_prefix, weight.device, scale)
            out_dim = delta.shape[0]
            assert weight.dtype in (torch.bfloat16, torch.float32), (
                f"Expected BF16/FP32 weight for {key_prefix}, got {weight.dtype}"
            )
            weight.data[row_start : row_start + out_dim].add_(delta.to(weight.dtype))

        for lid in range(self.loop_start, self.loop_end + 1):
            layer = layers[lid]
            pfx = f"base.model.layers.{lid}"

            # 1. Shared Expert MLP (BF16)
            se = layer.mlp.shared_expert
            inter = self._lora_sd[f"{pfx}.mlp.shared_expert.gate_proj.lora_B"].shape[0]
            _add_delta(se.gate_up_proj.weight, 0, f"{pfx}.mlp.shared_expert.gate_proj", self.lora_scale)
            _add_delta(se.gate_up_proj.weight, inter, f"{pfx}.mlp.shared_expert.up_proj", self.lora_scale)
            _add_delta(se.down_proj.weight, 0, f"{pfx}.mlp.shared_expert.down_proj", self.lora_scale)
            merged += 3

            # Optional MoE router LoRA
            if self.enable_router_lora and f"{pfx}.mlp.gate.lora_A" in self._lora_sd:
                _add_delta(layer.mlp.gate.weight, 0, f"{pfx}.mlp.gate", self.router_lora_scale)
                merged += 1

            # 2. GatedDeltaNet or Qwen Sparse Attention (BF16)
            if hasattr(layer, "linear_attn"):
                qkv_dim = self._lora_sd[f"{pfx}.linear_attn.in_proj_qkv.lora_B"].shape[0]
                _add_delta(layer.linear_attn.in_proj_qkvz.weight, 0, f"{pfx}.linear_attn.in_proj_qkv", self.lora_scale)
                _add_delta(layer.linear_attn.in_proj_qkvz.weight, qkv_dim, f"{pfx}.linear_attn.in_proj_z", self.lora_scale)
                _add_delta(layer.linear_attn.out_proj.weight, 0, f"{pfx}.linear_attn.out_proj", self.lora_scale)
                merged += 3
            else:
                q_sz = self._lora_sd[f"{pfx}.self_attn.q_proj.lora_B"].shape[0]
                k_sz = self._lora_sd[f"{pfx}.self_attn.k_proj.lora_B"].shape[0]
                _add_delta(layer.qkv_proj.weight, 0, f"{pfx}.self_attn.q_proj", self.lora_scale)
                _add_delta(layer.qkv_proj.weight, q_sz, f"{pfx}.self_attn.k_proj", self.lora_scale)
                _add_delta(layer.qkv_proj.weight, q_sz + k_sz, f"{pfx}.self_attn.v_proj", self.lora_scale)
                _add_delta(layer.o_proj.weight, 0, f"{pfx}.self_attn.o_proj", self.lora_scale)
                merged += 4

        self._lora_sd.clear()
        logger.info(
            "[Qwen4 LoopUS SGLang] Merged %d BF16 Core LoRA adapters into L%d..L%d (share_lora_k1=True, scale=%.2f)",
            merged, self.loop_start, self.loop_end, self.lora_scale,
        )
        return merged

    @torch.no_grad()
    def install_decoupled_loop_weights(
        self,
        layers: nn.ModuleList,
        real_num_layers: int,
        virtual_layer_sources: Sequence[int],
    ) -> int:
        """Install decoupled Loop-Only BF16 weights on virtual loop layers (k>=2) while leaving real layers (k=1) 100% untouched Base!

        Allocates ONE shared BF16 copy (~1.12 GB total) per core layer `lid in L12..L27`, shared across all
        loop passes (k=2, 3, ...). FP8 routed experts (`mlp.experts`) stay 100% pointer-shared (0 GB extra).
        """
        assert not self.share_lora_k1
        merged = 0
        total_bytes = 0

        # Group virtual layer indices by source real layer_id
        src_to_vids: Dict[int, list[int]] = {}
        for offset, src in enumerate(virtual_layer_sources):
            vid = real_num_layers + offset
            src_to_vids.setdefault(int(src), []).append(vid)

        for lid in range(self.loop_start, self.loop_end + 1):
            vids = src_to_vids.get(lid, [])
            if not vids:
                continue
            real_layer = layers[lid]
            pfx = f"base.model.layers.{lid}"

            # 1. Decoupled MLP clone (shares 32GB FP8 `experts`, clones only BF16 `shared_expert` + optional `gate`)
            mlp_loop = copy.copy(real_layer.mlp)
            mlp_loop._modules = OrderedDict(real_layer.mlp._modules)

            se_orig = real_layer.mlp.shared_expert
            se_loop = copy.copy(se_orig)
            se_loop._modules = OrderedDict(se_orig._modules)

            gu_w = se_orig.gate_up_proj.weight.data.clone()
            inter = self._lora_sd[f"{pfx}.mlp.shared_expert.gate_proj.lora_B"].shape[0]
            gu_w[0:inter].add_(self._compute_delta(f"{pfx}.mlp.shared_expert.gate_proj", gu_w.device, self.lora_scale).to(gu_w.dtype))
            gu_w[inter : 2 * inter].add_(self._compute_delta(f"{pfx}.mlp.shared_expert.up_proj", gu_w.device, self.lora_scale).to(gu_w.dtype))
            se_loop._modules["gate_up_proj"] = self._clone_linear_with_weight(se_orig.gate_up_proj, gu_w)
            total_bytes += gu_w.numel() * gu_w.element_size()

            dn_w = se_orig.down_proj.weight.data.clone()
            dn_w.add_(self._compute_delta(f"{pfx}.mlp.shared_expert.down_proj", dn_w.device, self.lora_scale).to(dn_w.dtype))
            se_loop._modules["down_proj"] = self._clone_linear_with_weight(se_orig.down_proj, dn_w)
            total_bytes += dn_w.numel() * dn_w.element_size()
            mlp_loop._modules["shared_expert"] = se_loop
            merged += 3

            if self.enable_router_lora and f"{pfx}.mlp.gate.lora_A" in self._lora_sd:
                gate_orig = real_layer.mlp.gate
                gate_w = gate_orig.weight.data.clone()
                gate_w.add_(self._compute_delta(f"{pfx}.mlp.gate", gate_w.device, self.router_lora_scale).to(gate_w.dtype))
                mlp_loop._modules["gate"] = self._clone_linear_with_weight(gate_orig, gate_w)
                total_bytes += gate_w.numel() * gate_w.element_size()
                merged += 1

            # 2. Decoupled Attention / GDN clone (shared across k=2,3,... virtual layers of `lid`)
            if hasattr(real_layer, "linear_attn"):
                la_orig = real_layer.linear_attn
                qkvz_w = la_orig.in_proj_qkvz.weight.data.clone()
                qkv_dim = self._lora_sd[f"{pfx}.linear_attn.in_proj_qkv.lora_B"].shape[0]
                z_dim = self._lora_sd[f"{pfx}.linear_attn.in_proj_z.lora_B"].shape[0]
                qkvz_w[0:qkv_dim].add_(self._compute_delta(f"{pfx}.linear_attn.in_proj_qkv", qkvz_w.device, self.lora_scale).to(qkvz_w.dtype))
                qkvz_w[qkv_dim : qkv_dim + z_dim].add_(self._compute_delta(f"{pfx}.linear_attn.in_proj_z", qkvz_w.device, self.lora_scale).to(qkvz_w.dtype))

                if getattr(la_orig, "_fused_in_proj_weight", None) is not None:
                    ba_w = la_orig.in_proj_ba.weight.data
                    fused_loop = torch.cat([qkvz_w, ba_w], dim=0).contiguous()
                    qkvz_width = qkvz_w.shape[0]
                    qkvz_loop = self._clone_linear_with_weight(la_orig.in_proj_qkvz, fused_loop[:qkvz_width])
                    ba_loop = self._clone_linear_with_weight(la_orig.in_proj_ba, fused_loop[qkvz_width:])
                    total_bytes += fused_loop.numel() * fused_loop.element_size()
                else:
                    fused_loop = None
                    qkvz_width = qkvz_w.shape[0]
                    qkvz_loop = self._clone_linear_with_weight(la_orig.in_proj_qkvz, qkvz_w)
                    ba_loop = la_orig.in_proj_ba
                    total_bytes += qkvz_w.numel() * qkvz_w.element_size()

                out_w = la_orig.out_proj.weight.data.clone()
                out_w.add_(self._compute_delta(f"{pfx}.linear_attn.out_proj", out_w.device, self.lora_scale).to(out_w.dtype))
                out_loop = self._clone_linear_with_weight(la_orig.out_proj, out_w)
                total_bytes += out_w.numel() * out_w.element_size()
                merged += 3

                for vid in vids:
                    vl = layers[vid]
                    vl._modules["mlp"] = mlp_loop
                    vla = vl.linear_attn
                    vla._modules["in_proj_qkvz"] = qkvz_loop
                    vla._modules["in_proj_ba"] = ba_loop
                    vla._modules["out_proj"] = out_loop
                    if fused_loop is not None:
                        vla.__dict__["_fused_in_proj_weight"] = fused_loop
                        vla.__dict__["_fused_in_proj_qkvz_width"] = qkvz_width
            else:
                qkv_w = real_layer.qkv_proj.weight.data.clone()
                q_sz = self._lora_sd[f"{pfx}.self_attn.q_proj.lora_B"].shape[0]
                k_sz = self._lora_sd[f"{pfx}.self_attn.k_proj.lora_B"].shape[0]
                v_sz = self._lora_sd[f"{pfx}.self_attn.v_proj.lora_B"].shape[0]
                qkv_w[0:q_sz].add_(self._compute_delta(f"{pfx}.self_attn.q_proj", qkv_w.device, self.lora_scale).to(qkv_w.dtype))
                qkv_w[q_sz : q_sz + k_sz].add_(self._compute_delta(f"{pfx}.self_attn.k_proj", qkv_w.device, self.lora_scale).to(qkv_w.dtype))
                qkv_w[q_sz + k_sz : q_sz + k_sz + v_sz].add_(self._compute_delta(f"{pfx}.self_attn.v_proj", qkv_w.device, self.lora_scale).to(qkv_w.dtype))
                qkv_loop = self._clone_linear_with_weight(real_layer.qkv_proj, qkv_w)
                total_bytes += qkv_w.numel() * qkv_w.element_size()

                o_w = real_layer.o_proj.weight.data.clone()
                o_w.add_(self._compute_delta(f"{pfx}.self_attn.o_proj", o_w.device, self.lora_scale).to(o_w.dtype))
                o_loop = self._clone_linear_with_weight(real_layer.o_proj, o_w)
                total_bytes += o_w.numel() * o_w.element_size()
                merged += 4

                for vid in vids:
                    vl = layers[vid]
                    vl._modules["mlp"] = mlp_loop
                    vl._modules["qkv_proj"] = qkv_loop
                    vl._modules["o_proj"] = o_loop

        self._lora_sd.clear()
        logger.info(
            "[Qwen4 LoopUS SGLang] Installed %d DECOUPLED Loop-Only adapters on virtual layers (k>=2) for L%d..L%d "
            "(k=1 untouched Base! router_lora=%s, extra_vram=%.3f GB)",
            merged, self.loop_start, self.loop_end, self.enable_router_lora, total_bytes / 1e9,
        )
        return merged
