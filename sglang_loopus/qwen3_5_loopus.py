"""Native SGLang LoopUS V2 inference runtime for Qwen3.5 / Qwen3.8-27B-FP8.

Activated ONLY when the environment variable `SGLANG_LOOPUS_CKPT` is set.
Supports unrolled virtual layers so every loop pass k=1..K gets its own
independent RadixAttention KV cache & GatedDeltaNet recurrent/conv1d state
slots while running native FP8 kernels, Radix prefix caching, and CUDA Graphs.
"""
import logging
import os
import re
from typing import Dict, List, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

logger = logging.getLogger(__name__)

_LAYER_RE = re.compile(r"(model\.layers\.)(\d+)(\..*)")


def get_loopus_env() -> Optional[Tuple[str, int]]:
    ckpt = os.environ.get("SGLANG_LOOPUS_CKPT", "").strip()
    if not ckpt:
        return None
    k = int(os.environ.get("SGLANG_LOOPUS_K", "3"))
    return ckpt, k


def is_loopus_core_virtual_layer(layer_id: int) -> bool:
    env = get_loopus_env()
    if env is None:
        return False
    _, k = env
    loop_start = int(os.environ.get("SGLANG_LOOPUS_START", "24"))
    core_len = int(os.environ.get("SGLANG_LOOPUS_CORE_LEN", "16"))
    return loop_start <= layer_id < loop_start + core_len * k


def map_physical_name_to_virtual_names(
    name: str, loop_start: int = 24, core_len: int = 16, num_loops: int = 3
) -> List[str]:
    """Map a physical safetensors parameter name (layers 0..63) to virtual layer name(s)."""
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


class _LoopUSRMSNorm(nn.Module):
    def __init__(self, dim: int, eps: float = 1e-6):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(dim, dtype=torch.float32))
        self.eps = eps

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        xf = x.float()
        y = xf * torch.rsqrt(xf.pow(2).mean(dim=-1, keepdim=True) + self.eps)
        return (y * self.weight).to(x.dtype)


class _LoopUSSelectiveGate(nn.Module):
    def __init__(self, hidden_size: int, bottleneck: int = 512):
        super().__init__()
        self.norm_a = _LoopUSRMSNorm(hidden_size)
        self.norm_b = _LoopUSRMSNorm(hidden_size)
        self.fc1 = nn.Linear(hidden_size * 2, bottleneck, bias=True, dtype=torch.float32)
        self.fc2 = nn.Linear(bottleneck, hidden_size, bias=True, dtype=torch.float32)

    def forward(self, a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
        dt = a.dtype
        inp = torch.cat([self.norm_a(a), self.norm_b(b)], dim=-1)
        h = F.silu(F.linear(inp, self.fc1.weight.to(dt), self.fc1.bias.to(dt)))
        out = F.linear(h, self.fc2.weight.to(dt), self.fc2.bias.to(dt))
        return torch.sigmoid(out.float()).to(dt)


def _make_lora_hook(slices: List[Tuple[int, int, torch.Tensor, torch.Tensor]], scale: float):
    """Forward hook adding rank-r LoRA delta to packed/unpacked SGLang linear outputs."""
    def _hook(module, inp, out):
        x = inp[0]
        if isinstance(x, tuple):
            x = x[0]
        if isinstance(out, tuple):
            y, bias = out
            is_tuple = True
        else:
            y, bias = out, None
            is_tuple = False
        dt = x.dtype
        # Clone only if needed; SGLang linears return fresh output buffers
        for off, sz, A, B in slices:
            delta = F.linear(F.linear(x, A.to(dt)), B.to(dt))
            if sz == y.shape[-1] and off == 0:
                y.add_(delta, alpha=scale)
            else:
                y[..., off : off + sz].add_(delta, alpha=scale)
        return (y, bias) if is_tuple else y

    return _hook


class LoopUSRuntime(nn.Module):
    """Holds LoopUS V2 gates, step embeddings, and installs Core LoRA hooks on Qwen3_5ForCausalLM."""

    def __init__(self, ckpt_path: str, num_loops: int, hidden_size: int, device: torch.device):
        super().__init__()
        ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=True)
        cfg = ckpt["config"]
        sd = ckpt["state_dict"]

        self.loop_start: int = int(cfg["loop_start"])
        self.loop_end: int = int(cfg["loop_end"])
        self.core_len: int = self.loop_end - self.loop_start + 1
        self.num_loops: int = int(num_loops)
        self.lora_scale: float = float(cfg["lora_alpha"]) / float(cfg["lora_r"])
        self.share_lora_k1: bool = bool(cfg.get("share_lora_k1", True))
        self.max_loops: int = int(cfg["max_loops"])
        assert 1 <= self.num_loops <= self.max_loops

        bottleneck = int(cfg["gate_bottleneck"])
        self.in_gate = _LoopUSSelectiveGate(hidden_size, bottleneck)
        self.out_gate = _LoopUSSelectiveGate(hidden_size, bottleneck)
        self.step_embed = nn.Embedding(self.max_loops, hidden_size, dtype=torch.float32)

        # Load gate & step_embed weights strictly
        in_sd = {k[len("in_gate."):]: v for k, v in sd.items() if k.startswith("in_gate.")}
        out_sd = {k[len("out_gate."):]: v for k, v in sd.items() if k.startswith("out_gate.")}
        self.in_gate.load_state_dict(in_sd, strict=True)
        self.out_gate.load_state_dict(out_sd, strict=True)
        self.step_embed.weight.data.copy_(sd["step_embed.weight"])
        self.to(device=device)

        # Pre-move LoRA tensors (BF16 on GPU, read-only during inference)
        self._lora_sd: Dict[str, torch.Tensor] = {
            k: v.to(device=device, dtype=torch.bfloat16).contiguous()
            for k, v in sd.items()
            if k.startswith("base.model.layers.")
        }
        self._hooks = []

    def install_lora_hooks(self, layers: nn.ModuleList) -> int:
        """Attach LoRA hooks to all virtual core layers according to share_lora_k1."""
        installed = 0
        start_pass = 0 if self.share_lora_k1 else 1
        for p in range(start_pass, self.num_loops):
            for off in range(self.core_len):
                phys_idx = self.loop_start + off
                virt_idx = self.loop_start + p * self.core_len + off
                layer = layers[virt_idx]
                pfx = f"base.model.layers.{phys_idx}"

                # MLP: gate_up_proj = [gate_proj, up_proj], down_proj
                gA = self._lora_sd[f"{pfx}.mlp.gate_proj.lora_A"]
                gB = self._lora_sd[f"{pfx}.mlp.gate_proj.lora_B"]
                uA = self._lora_sd[f"{pfx}.mlp.up_proj.lora_A"]
                uB = self._lora_sd[f"{pfx}.mlp.up_proj.lora_B"]
                inter = gB.shape[0]
                self._hooks.append(
                    layer.mlp.gate_up_proj.register_forward_hook(
                        _make_lora_hook([(0, inter, gA, gB), (inter, inter, uA, uB)], self.lora_scale)
                    )
                )
                dA = self._lora_sd[f"{pfx}.mlp.down_proj.lora_A"]
                dB = self._lora_sd[f"{pfx}.mlp.down_proj.lora_B"]
                self._hooks.append(
                    layer.mlp.down_proj.register_forward_hook(
                        _make_lora_hook([(0, dB.shape[0], dA, dB)], self.lora_scale)
                    )
                )
                installed += 2

                # Attention / Linear Attention
                if hasattr(layer, "linear_attn"):
                    qkvA = self._lora_sd[f"{pfx}.linear_attn.in_proj_qkv.lora_A"]
                    qkvB = self._lora_sd[f"{pfx}.linear_attn.in_proj_qkv.lora_B"]
                    zA = self._lora_sd[f"{pfx}.linear_attn.in_proj_z.lora_A"]
                    zB = self._lora_sd[f"{pfx}.linear_attn.in_proj_z.lora_B"]
                    qkv_dim = qkvB.shape[0]
                    z_dim = zB.shape[0]
                    self._hooks.append(
                        layer.linear_attn.in_proj_qkvz.register_forward_hook(
                            _make_lora_hook(
                                [(0, qkv_dim, qkvA, qkvB), (qkv_dim, z_dim, zA, zB)],
                                self.lora_scale,
                            )
                        )
                    )
                    oA = self._lora_sd[f"{pfx}.linear_attn.out_proj.lora_A"]
                    oB = self._lora_sd[f"{pfx}.linear_attn.out_proj.lora_B"]
                    self._hooks.append(
                        layer.linear_attn.out_proj.register_forward_hook(
                            _make_lora_hook([(0, oB.shape[0], oA, oB)], self.lora_scale)
                        )
                    )
                    installed += 2
                else:
                    qA = self._lora_sd[f"{pfx}.self_attn.q_proj.lora_A"]
                    qB = self._lora_sd[f"{pfx}.self_attn.q_proj.lora_B"]
                    kA = self._lora_sd[f"{pfx}.self_attn.k_proj.lora_A"]
                    kB = self._lora_sd[f"{pfx}.self_attn.k_proj.lora_B"]
                    vA = self._lora_sd[f"{pfx}.self_attn.v_proj.lora_A"]
                    vB = self._lora_sd[f"{pfx}.self_attn.v_proj.lora_B"]
                    q_sz, k_sz, v_sz = qB.shape[0], kB.shape[0], vB.shape[0]
                    self._hooks.append(
                        layer.qkv_proj.register_forward_hook(
                            _make_lora_hook(
                                [
                                    (0, q_sz, qA, qB),
                                    (q_sz, k_sz, kA, kB),
                                    (q_sz + k_sz, v_sz, vA, vB),
                                ],
                                self.lora_scale,
                            )
                        )
                    )
                    oA = self._lora_sd[f"{pfx}.self_attn.o_proj.lora_A"]
                    oB = self._lora_sd[f"{pfx}.self_attn.o_proj.lora_B"]
                    self._hooks.append(
                        layer.o_proj.register_forward_hook(
                            _make_lora_hook([(0, oB.shape[0], oA, oB)], self.lora_scale)
                        )
                    )
                    installed += 2

        logger.info(
            "[LoopUS SGLang] Installed %d LoRA hooks across K=%d passes (core=%d..%d, share_lora_k1=%s, scale=%.2f)",
            installed,
            self.num_loops,
            self.loop_start,
            self.loop_end,
            self.share_lora_k1,
            self.lora_scale,
        )
        return installed
