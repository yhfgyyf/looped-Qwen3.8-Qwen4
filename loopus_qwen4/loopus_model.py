"""LoopUS wrapper for Qwen4-35B-A3B-FP8 (40-layer hybrid GDN+QSA MoE with 4-stream mHC & CPU N-gram).

Architecture:
  - Encoder (L0 .. loop_start-1, default L0..11 = 12 layers = 3 groups):
      * Frozen, includes Layer 1 CPU-resident N-gram PLE lookup; runs ONCE under torch.no_grad()!
      * Produces 4-stream anchor state h0 of shape [B, T, hc_count * hidden_size] = [B, T, 8192].
  - Looped Reasoning Core (loop_start .. loop_end, default L12..27 = 16 layers = 4 groups):
      * Shared Core LoRA (r=16, alpha=32, share_lora_k1=True) on BF16 linear_attn, self_attn, shared_expert.
      * Selective Residual Gates (in_gate, out_gate) with Grouped RMSNorm (4 streams x 2048) + step_embed.
      * Pass k=1: h1 = Core(h0 + step_embed[0]; LoRA ON)
      * Pass k>=2:
            h_in = h0 + in_gate(h0, h_{k-1}) * (h_{k-1} - h0) + step_embed[k-1]
            u_k  = Core(h_in; LoRA ON)
            h_k  = h_{k-1} + out_gate(h_{k-1}, u_k) * (u_k - h_{k-1})
  - Decoder (loop_end+1 .. 39, default L28..39 = 12 layers = 3 groups):
      * Frozen, checkpointed during training -> hyper_connection_mixer ([B,T,8192]->[B,T,2048]) -> lm_head.
"""
from dataclasses import asdict, dataclass
from typing import Optional

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint
from transformers.masking_utils import create_causal_mask, create_recurrent_attention_mask


@dataclass
class Qwen4LoopUSConfig:
    loop_start: int = 12       # inclusive (L0..11 encoder = 12 layers, includes L1 PLE n-gram!)
    loop_end: int = 27         # inclusive (L12..27 core = 16 layers = 4 groups; L28..39 decoder = 12 layers)
    max_loops: int = 4
    gate_bottleneck: int = 512
    gate_init_bias: float = -2.0
    in_gate_init_bias: Optional[float] = None   # overrides gate_init_bias if set (v3 default: -0.5)
    out_gate_init_bias: Optional[float] = None  # overrides gate_init_bias if set (v3 default: -1.0)
    lora_r: int = 16
    lora_alpha: float = 32.0
    ce_chunk_size: int = 1024
    train_max_loops: int = 3
    share_lora_k1: bool = True
    enable_router_lora: bool = False
    router_lora_r: int = 16
    router_lora_alpha: float = 16.0


class GroupedRMSNorm(nn.Module):
    """Per-stream RMSNorm matching Qwen4's 4-stream hyper-connection geometry (FP32 master)."""

    def __init__(self, dim: int, group_size: int = 2048, eps: float = 1e-6):
        super().__init__()
        assert dim % group_size == 0
        self.dim = dim
        self.group_size = group_size
        self.weight = nn.Parameter(torch.ones(dim, dtype=torch.float32))
        self.eps = eps

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if x.is_cuda and x.dtype == torch.bfloat16 and self.group_size <= 4096:
            from .fast_kernels import fused_rmsnorm
            return fused_rmsnorm(x, self.weight, self.group_size, eps=self.eps, w_offset=0.0)
        orig_shape = x.shape
        xf = x.float().view(*orig_shape[:-1], -1, self.group_size)
        y = xf * torch.rsqrt(xf.pow(2).mean(dim=-1, keepdim=True) + self.eps)
        y = y.reshape(orig_shape)
        return (y * self.weight).to(x.dtype)


class SelectiveGate(nn.Module):
    """Input-dependent selective gate g(a, b) in (0, 1)^{hc*H} with zero-weight init (FP32 master)."""

    def __init__(self, dim: int, group_size: int = 2048, bottleneck: int = 512, init_bias: float = -2.0):
        super().__init__()
        self.norm_a = GroupedRMSNorm(dim, group_size=group_size)
        self.norm_b = GroupedRMSNorm(dim, group_size=group_size)
        self.fc1 = nn.Linear(dim * 2, bottleneck, bias=True, dtype=torch.float32)
        self.fc2 = nn.Linear(bottleneck, dim, bias=True, dtype=torch.float32)
        nn.init.normal_(self.fc1.weight, std=0.02)
        nn.init.zeros_(self.fc1.bias)
        nn.init.zeros_(self.fc2.weight)
        nn.init.constant_(self.fc2.bias, init_bias)

    def forward(self, a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
        dt = a.dtype
        inp = torch.cat([self.norm_a(a), self.norm_b(b)], dim=-1)
        h = F.silu(F.linear(inp, self.fc1.weight.to(dt), self.fc1.bias.to(dt)))
        out = F.linear(h, self.fc2.weight.to(dt), self.fc2.bias.to(dt))
        return torch.sigmoid(out.float()).to(dt)


class ToggleableBF16LoRALinear(nn.Module):
    """Wraps a frozen BF16 nn.Linear with a toggleable FP32-master rank-r LoRA adapter."""

    def __init__(self, base_linear: nn.Linear, r: int = 16, alpha: float = 32.0):
        super().__init__()
        self.base = base_linear
        self.base.weight.requires_grad_(False)
        if self.base.bias is not None:
            self.base.bias.requires_grad_(False)
        self.in_features = base_linear.in_features
        self.out_features = base_linear.out_features
        self.lora_r = r
        self.lora_scale = alpha / r
        self.lora_enabled = False

        dev = base_linear.weight.device
        self.lora_A = nn.Parameter(torch.empty((r, self.in_features), dtype=torch.float32, device=dev))
        self.lora_B = nn.Parameter(torch.zeros((self.out_features, r), dtype=torch.float32, device=dev))
        nn.init.kaiming_uniform_(self.lora_A, a=5**0.5)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = self.base(x)
        if self.lora_enabled:
            dt = x.dtype
            delta = F.linear(F.linear(x, self.lora_A.to(dt)), self.lora_B.to(dt))
            out = out + delta * self.lora_scale
        return out


class ToggleableRouterLoRA(nn.Module):
    """Wraps a frozen Qwen4ExpTextTopKRouter with a toggleable FP32-master rank-r router LoRA.

    When lora_enabled=False (k=1 in v3), runs bit-for-bit identical to the untouched base router.
    When lora_enabled=True (k>=2 in v3), adds `(B @ A) * scale` to router logits prior to softmax/topk,
    which is mathematically identical to merging `(B @ A) * scale` into SGLang's `mlp.gate.weight`.
    """

    def __init__(self, base_router: nn.Module, r: int = 16, alpha: float = 16.0):
        super().__init__()
        self.base = base_router
        self.base.weight.requires_grad_(False)
        self.num_experts = int(base_router.num_experts)
        self.hidden_dim = int(base_router.hidden_dim)
        self.top_k = int(base_router.top_k)
        self.norm_topk_prob = bool(base_router.norm_topk_prob)
        self.lora_r = r
        self.lora_scale = alpha / r
        self.lora_enabled = False

        dev = base_router.weight.device
        self.lora_A = nn.Parameter(torch.empty((r, self.hidden_dim), dtype=torch.float32, device=dev))
        self.lora_B = nn.Parameter(torch.zeros((self.num_experts, r), dtype=torch.float32, device=dev))
        nn.init.kaiming_uniform_(self.lora_A, a=5**0.5)

    def forward(self, hidden_states: torch.Tensor):
        if not self.lora_enabled:
            return self.base(hidden_states)
        x = hidden_states.reshape(-1, self.hidden_dim)
        dt = x.dtype
        # Compute W_eff = W_base + (B @ A) * scale in router weight dtype for exact SGLang merge parity
        delta_w = (self.lora_B @ self.lora_A) * self.lora_scale
        eff_w = self.base.weight + delta_w.to(self.base.weight.dtype)
        router_logits = F.linear(x, eff_w)
        router_probs = F.softmax(router_logits, dtype=torch.float32, dim=-1)
        router_top_value, router_indices = torch.topk(router_probs, self.top_k, dim=-1)
        if self.norm_topk_prob:
            router_top_value = router_top_value / router_top_value.sum(dim=-1, keepdim=True)
        router_scores = router_top_value.to(router_logits.dtype)
        return router_logits, router_scores, router_indices


def _chunked_ce_block(h_chunk: torch.Tensor, lm_head_weight: torch.Tensor, labels_chunk: torch.Tensor) -> torch.Tensor:
    logits = F.linear(h_chunk, lm_head_weight).float()
    return F.cross_entropy(logits, labels_chunk, ignore_index=-100, reduction="sum")


def _chunked_weighted_ce_and_margin(
    h_chunk: torch.Tensor,
    lm_head_weight: torch.Tensor,
    labels_chunk: torch.Tensor,
    weights_chunk: Optional[torch.Tensor],
    prev_loss_chunk: Optional[torch.Tensor],
    margin: float,
    margin_coef: float,
) -> torch.Tensor:
    logits = F.linear(h_chunk, lm_head_weight).float()
    per_tok = F.cross_entropy(logits, labels_chunk, reduction="none")
    if weights_chunk is not None:
        w = weights_chunk
        loss = (per_tok * w).sum()
    else:
        w = None
        loss = per_tok.sum()
    if prev_loss_chunk is not None and margin_coef > 0.0:
        m_pen = F.relu(per_tok - prev_loss_chunk + margin)
        if w is not None:
            loss = loss + margin_coef * (m_pen * w).sum()
        else:
            loss = loss + margin_coef * m_pen.sum()
    return loss


def chunked_causal_lm_loss(
    hidden_states: torch.Tensor,
    lm_head_weight: torch.Tensor,
    labels: torch.Tensor,
    chunk_size: int = 1024,
    use_checkpoint: bool = False,
) -> torch.Tensor:
    shift_h = hidden_states[:, :-1, :].reshape(-1, hidden_states.shape[-1])
    shift_labels = labels[:, 1:].reshape(-1)
    valid_mask = shift_labels != -100
    n_valid = int(valid_mask.sum().item())
    if n_valid == 0:
        return hidden_states.sum() * 0.0
    valid_h = shift_h[valid_mask]
    valid_labels = shift_labels[valid_mask]
    total = valid_h.new_zeros((), dtype=torch.float32)
    for start in range(0, n_valid, chunk_size):
        end = min(start + chunk_size, n_valid)
        hc, lc = valid_h[start:end], valid_labels[start:end]
        if use_checkpoint and hc.requires_grad:
            total = total + checkpoint(_chunked_ce_block, hc, lm_head_weight, lc, use_reentrant=False)
        else:
            total = total + _chunked_ce_block(hc, lm_head_weight, lc)
    return total / n_valid


def _chunked_weighted_ce_and_rel_margin(
    h_chunk: torch.Tensor,
    lm_head_weight: torch.Tensor,
    labels_chunk: torch.Tensor,
    weights_chunk: Optional[torch.Tensor],
    prev_loss_chunk: Optional[torch.Tensor],
    hard_mask_chunk: Optional[torch.Tensor],
    rel_margin_rho: float,
    margin_coef: float,
) -> torch.Tensor:
    logits = F.linear(h_chunk, lm_head_weight).float()
    per_tok = F.cross_entropy(logits, labels_chunk, reduction="none")
    if weights_chunk is not None:
        w = weights_chunk
        loss = (per_tok * w).sum()
    else:
        w = None
        loss = per_tok.sum()
    if prev_loss_chunk is not None and margin_coef > 0.0:
        # Relative progress margin ONLY on genuinely hard tokens (prevents shrinking out_gate on easy 0.01-NLL tokens!)
        m_pen = F.relu(per_tok - (1.0 - rel_margin_rho) * prev_loss_chunk)
        if hard_mask_chunk is not None:
            m_pen = m_pen * hard_mask_chunk
        if w is not None:
            loss = loss + margin_coef * (m_pen * w).sum()
        else:
            loss = loss + margin_coef * m_pen.sum()
    return loss


def _chunked_kl_distill_block(
    h_student_chunk: torch.Tensor,
    lm_head_weight: torch.Tensor,
    teacher_h_chunk: torch.Tensor,
    temperature: float,
) -> torch.Tensor:
    with torch.no_grad():
        t_logits = F.linear(teacher_h_chunk, lm_head_weight).float() / temperature
        t_logp = F.log_softmax(t_logits, dim=-1)
        t_p = t_logp.exp()
    s_logits = F.linear(h_student_chunk, lm_head_weight).float() / temperature
    s_logp = F.log_softmax(s_logits, dim=-1)
    # Forward KL: sum_v p_teacher(v) * (log p_teacher(v) - log p_student(v)) * T^2
    return (t_p * (t_logp - s_logp)).sum(dim=-1).sum() * (temperature * temperature)


def _chunked_rltt_pg_block(
    h_chunk: torch.Tensor,
    lm_head_weight: torch.Tensor,
    target_chunk: torch.Tensor,
    old_logp_chunk: torch.Tensor,
    base_logp_chunk: torch.Tensor,
    s2a_logp_chunk: Optional[torch.Tensor],
    k2_logp_chunk: Optional[torch.Tensor],
    adv: float,
    clip_low: float,
    clip_high: float,
    kl_s2a_coef: float,
    kl_easy_base_coef: float,
    easy_nll_thresh: float,
    depth_inc_coef: float,
    hard_nll_thresh: float,
) -> torch.Tensor:
    """Chunked Dr.GRPO/DAPO clipped surrogate + Stage2A ref KL + easy-only Base KL + hard-token depth-increment."""
    logits = F.linear(h_chunk, lm_head_weight).float()
    logp = -F.cross_entropy(logits, target_chunk, reduction="none")  # [C]
    log_ratio = (logp - old_logp_chunk).clamp(-5.0, 5.0)
    ratio = log_ratio.exp()
    surr1 = ratio * adv
    surr2 = ratio.clamp(1.0 - clip_low, 1.0 + clip_high) * adv
    pg_loss = -torch.minimum(surr1, surr2)
    total = pg_loss.sum()
    if s2a_logp_chunk is not None and kl_s2a_coef > 0.0:
        # Primary RL trust-region KL against Stage 2A policy (preserves learned loop depth & gates!)
        log_r_s2a = (s2a_logp_chunk - logp).clamp(-8.0, 8.0)
        kl_s2a = (log_r_s2a.exp() - log_r_s2a - 1.0).clamp(0.0, 10.0)
        total = total + kl_s2a_coef * kl_s2a.sum()
    if kl_easy_base_coef > 0.0:
        # Syntax/API anchor to Base ONLY on easy tokens (-base_logp < easy_nll_thresh), NEVER pulling hard tokens back to K=1!
        easy_m = ((-base_logp_chunk) < easy_nll_thresh).float()
        log_r_base = (base_logp_chunk - logp).clamp(-8.0, 8.0)
        kl_base = (log_r_base.exp() - log_r_base - 1.0).clamp(0.0, 10.0) * easy_m
        total = total + kl_easy_base_coef * kl_base.sum()
    if k2_logp_chunk is not None and depth_inc_coef > 0.0 and adv > 0.0:
        hard_m = ((-base_logp_chunk) > hard_nll_thresh).float()
        d_pen = F.relu(k2_logp_chunk - logp + 0.01) * hard_m
        total = total + depth_inc_coef * adv * d_pen.sum()
    return total


@torch.no_grad()
def _chunked_target_logp_nograd(
    h_resp: torch.Tensor,
    lm_head_weight: torch.Tensor,
    targets: torch.Tensor,
    chunk_size: int = 1024,
) -> torch.Tensor:
    """Compute exact FP32 per-token log p(targets[t] | h_resp[t]) without materializing full [L, V]."""
    L = targets.shape[0]
    out = torch.empty((L,), dtype=torch.float32, device=h_resp.device)
    for s in range(0, L, chunk_size):
        e = min(s + chunk_size, L)
        logits = F.linear(h_resp[s:e], lm_head_weight).float()
        out[s:e] = -F.cross_entropy(logits, targets[s:e], reduction="none")
    return out


def chunked_token_losses_v3(
    hidden_states: torch.Tensor,
    lm_head_weight: torch.Tensor,
    labels: torch.Tensor,
    weights: Optional[torch.Tensor] = None,
    prev_per_tok_loss: Optional[torch.Tensor] = None,
    hard_mask: Optional[torch.Tensor] = None,
    rel_margin_rho: float = 0.08,
    margin_coef: float = 0.25,
    chunk_size: int = 1024,
    use_checkpoint: bool = True,
    return_per_tok: bool = False,
):
    shift_h = hidden_states[:, :-1, :].reshape(-1, hidden_states.shape[-1])
    shift_labels = labels[:, 1:].reshape(-1)
    valid_mask = shift_labels != -100
    n_valid = int(valid_mask.sum().item())
    if n_valid == 0:
        zero = hidden_states.sum() * 0.0
        return (zero, hidden_states.new_zeros((0,), dtype=torch.float32)) if return_per_tok else zero

    valid_h = shift_h[valid_mask]
    valid_labels = shift_labels[valid_mask]
    total_loss = valid_h.new_zeros((), dtype=torch.float32)
    per_tok_list = [] if return_per_tok else None

    for start in range(0, n_valid, chunk_size):
        end = min(start + chunk_size, n_valid)
        hc = valid_h[start:end]
        lc = valid_labels[start:end]
        wc = weights[start:end] if weights is not None else None
        pc = prev_per_tok_loss[start:end] if prev_per_tok_loss is not None else None
        hm = hard_mask[start:end] if hard_mask is not None else None

        if return_per_tok:
            with torch.no_grad():
                logits_ng = F.linear(hc.detach(), lm_head_weight).float()
                per_tok_list.append(F.cross_entropy(logits_ng, lc, reduction="none"))

        if use_checkpoint and hc.requires_grad:
            loss_c = checkpoint(
                _chunked_weighted_ce_and_rel_margin,
                hc, lm_head_weight, lc, wc, pc, hm, rel_margin_rho, margin_coef,
                use_reentrant=False,
            )
        else:
            loss_c = _chunked_weighted_ce_and_rel_margin(
                hc, lm_head_weight, lc, wc, pc, hm, rel_margin_rho, margin_coef
            )
        total_loss = total_loss + loss_c

    avg_loss = total_loss / n_valid
    if return_per_tok:
        return avg_loss, torch.cat(per_tok_list, dim=0)
    return avg_loss


def chunked_token_losses_and_objective(
    hidden_states: torch.Tensor,
    lm_head_weight: torch.Tensor,
    labels: torch.Tensor,
    weights: Optional[torch.Tensor] = None,
    prev_per_tok_loss: Optional[torch.Tensor] = None,
    margin: float = 0.03,
    margin_coef: float = 0.0,
    chunk_size: int = 1024,
    use_checkpoint: bool = True,
    return_per_tok: bool = False,
):
    shift_h = hidden_states[:, :-1, :].reshape(-1, hidden_states.shape[-1])
    shift_labels = labels[:, 1:].reshape(-1)
    valid_mask = shift_labels != -100
    n_valid = int(valid_mask.sum().item())
    if n_valid == 0:
        zero = hidden_states.sum() * 0.0
        return (zero, hidden_states.new_zeros((0,), dtype=torch.float32)) if return_per_tok else zero

    valid_h = shift_h[valid_mask]
    valid_labels = shift_labels[valid_mask]
    total_loss = valid_h.new_zeros((), dtype=torch.float32)
    per_tok_list = [] if return_per_tok else None

    for start in range(0, n_valid, chunk_size):
        end = min(start + chunk_size, n_valid)
        hc = valid_h[start:end]
        lc = valid_labels[start:end]
        wc = weights[start:end] if weights is not None else None
        pc = prev_per_tok_loss[start:end] if prev_per_tok_loss is not None else None

        if return_per_tok:
            with torch.no_grad():
                logits_ng = F.linear(hc.detach(), lm_head_weight).float()
                per_tok_list.append(F.cross_entropy(logits_ng, lc, reduction="none"))

        if use_checkpoint and hc.requires_grad:
            loss_c = checkpoint(
                _chunked_weighted_ce_and_margin,
                hc, lm_head_weight, lc, wc, pc, margin, margin_coef,
                use_reentrant=False,
            )
        else:
            loss_c = _chunked_weighted_ce_and_margin(
                hc, lm_head_weight, lc, wc, pc, margin, margin_coef
            )
        total_loss = total_loss + loss_c

    avg_loss = total_loss / n_valid
    if return_per_tok:
        return avg_loss, torch.cat(per_tok_list, dim=0)
    return avg_loss


class LoopUSQwen4(nn.Module):
    """LoopUS V2.5-SFT post-training wrapper for Qwen4-35B-A3B-FP8."""

    def __init__(self, base_model, cfg: Qwen4LoopUSConfig):
        super().__init__()
        self.base = base_model
        self.cfg = cfg
        self.tcfg = base_model.config
        self.hidden_size = int(self.tcfg.hidden_size)        # 2048
        self.hc_count = int(self.tcfg.hc_count)              # 4
        self.hc_hidden_size = self.hidden_size * self.hc_count  # 8192
        self.num_layers = int(self.tcfg.num_hidden_layers)   # 40
        assert 0 < cfg.loop_start <= cfg.loop_end < self.num_layers

        device = next(base_model.parameters()).device
        in_bias = cfg.in_gate_init_bias if cfg.in_gate_init_bias is not None else cfg.gate_init_bias
        out_bias = cfg.out_gate_init_bias if cfg.out_gate_init_bias is not None else cfg.gate_init_bias
        self.in_gate = SelectiveGate(
            self.hc_hidden_size, group_size=self.hidden_size,
            bottleneck=cfg.gate_bottleneck, init_bias=in_bias,
        ).to(device)
        self.out_gate = SelectiveGate(
            self.hc_hidden_size, group_size=self.hidden_size,
            bottleneck=cfg.gate_bottleneck, init_bias=out_bias,
        ).to(device)
        self.step_embed = nn.Embedding(cfg.max_loops, self.hc_hidden_size, dtype=torch.float32, device=device)
        nn.init.zeros_(self.step_embed.weight)

        # Attach toggleable LoRA to Core layers (L12..27) BF16 linear projections (+ optional router LoRA)
        self._core_lora_modules: list[nn.Module] = []
        self._layer_lora_modules: dict[int, list[nn.Module]] = {}
        self._attach_core_lora()

    def _attach_core_lora(self):
        for i in range(self.cfg.loop_start, self.cfg.loop_end + 1):
            layer = self.base.model.layers[i]
            l_mods = []
            if layer.layer_type == "linear_attention":
                targets = [(layer.linear_attn, ("in_proj_qkv", "in_proj_z", "out_proj"))]
            else:
                targets = [(layer.self_attn, ("q_proj", "k_proj", "v_proj", "o_proj"))]
            targets.append((layer.mlp.shared_expert, ("gate_proj", "up_proj", "down_proj")))

            for parent, names in targets:
                for attr in names:
                    lin = getattr(parent, attr)
                    assert isinstance(lin, nn.Linear), f"Expected nn.Linear at L{i}.{attr}, got {type(lin)}"
                    wrapped = ToggleableBF16LoRALinear(lin, r=self.cfg.lora_r, alpha=self.cfg.lora_alpha)
                    setattr(parent, attr, wrapped)
                    l_mods.append(wrapped)
                    self._core_lora_modules.append(wrapped)

            if self.cfg.enable_router_lora:
                wrapped_router = ToggleableRouterLoRA(
                    layer.mlp.gate, r=self.cfg.router_lora_r, alpha=self.cfg.router_lora_alpha
                )
                layer.mlp.gate = wrapped_router
                l_mods.append(wrapped_router)
                self._core_lora_modules.append(wrapped_router)

            self._layer_lora_modules[i] = l_mods

    def _set_layer_lora_enabled(self, layer_idx: int, enabled: bool):
        for m in self._layer_lora_modules.get(layer_idx, ()):
            m.lora_enabled = enabled

    def trainable_parameters(self) -> list[nn.Parameter]:
        return [p for p in self.parameters() if p.requires_grad]

    def save_loopus_checkpoint(self, path: str, meta: Optional[dict] = None):
        sd = {k: v.detach().cpu() for k, v in self.named_parameters() if v.requires_grad}
        torch.save({"config": asdict(self.cfg), "state_dict": sd, "meta": meta or {}}, path)

    def load_loopus_checkpoint(self, path: str):
        ckpt = torch.load(path, map_location="cpu", weights_only=True)
        missing, unexpected = self.load_state_dict(ckpt["state_dict"], strict=False)
        assert not unexpected, f"Unexpected keys in Qwen4 LoopUS ckpt: {unexpected}"
        print(f"[LoopUSQwen4] Loaded {len(ckpt['state_dict'])} trainable tensors from {path}", flush=True)

    def _prepare_inputs(self, input_ids: torch.Tensor, attention_mask: Optional[torch.Tensor] = None):
        tm = self.base.model
        inputs_embeds = tm.embed_tokens(input_ids)
        B, T, _ = inputs_embeds.shape
        position_ids = torch.arange(T, device=input_ids.device).view(1, 1, -1).expand(4, B, -1)
        text_position_ids = position_ids[0]
        rope_position_ids = position_ids[1:]

        if attention_mask is None and getattr(self.base, "_use_fast_kernels", False) and B == 1:
            attn_mask = None
            conv_mask = None
            ple_input_ids = input_ids
        else:
            mask_kwargs = {
                "config": tm.config,
                "inputs_embeds": inputs_embeds,
                "attention_mask": attention_mask,
                "past_key_values": None,
                "position_ids": text_position_ids,
                "allow_is_causal_skip": False,
            }
            causal_mask_mapping = {
                "indexed_attention": create_causal_mask(**mask_kwargs),
                "linear_attention": create_recurrent_attention_mask(**mask_kwargs),
            }
            attn_mask = causal_mask_mapping["indexed_attention"]
            conv_mask = causal_mask_mapping["linear_attention"]
            ple_input_ids = input_ids
            if tm.config.ple_layer_ids and conv_mask is not None:
                eos_id = tm.config.eos_token_id
                eos_id = eos_id[0] if isinstance(eos_id, list) else eos_id
                ple_input_ids = torch.where(conv_mask.bool(), ple_input_ids, eos_id)

        position_embeddings = tm.rotary_emb(inputs_embeds, rope_position_ids)
        h_init = inputs_embeds.repeat(1, 1, self.hc_count)  # [B, T, 8192]
        return h_init, position_embeddings, attn_mask, conv_mask, ple_input_ids

    def _run_layer(self, layer_idx: int, h: torch.Tensor, pos_emb, attn_mask, conv_mask, ple_input_ids, use_ckpt: bool = False, lora_enabled: bool = False):
        layer = self.base.model.layers[layer_idx]
        if use_ckpt and h.requires_grad:
            def _fn(x):
                self._set_layer_lora_enabled(layer_idx, lora_enabled)
                return layer(
                    x,
                    position_embeddings=pos_emb,
                    attention_mask=attn_mask,
                    conv_mask=conv_mask,
                    past_key_values=None,
                    ple_input_ids=ple_input_ids,
                )
            return checkpoint(_fn, h, use_reentrant=False)
        self._set_layer_lora_enabled(layer_idx, lora_enabled)
        return layer(
            h,
            position_embeddings=pos_emb,
            attention_mask=attn_mask,
            conv_mask=conv_mask,
            past_key_values=None,
            ple_input_ids=ple_input_ids,
        )

    def _run_core(self, h: torch.Tensor, pos_emb, attn_mask, conv_mask, use_ckpt: bool = False, lora_enabled: bool = False, ckpt_flags: Optional[dict[int, bool]] = None):
        for i in range(self.cfg.loop_start, self.cfg.loop_end + 1):
            c_i = ckpt_flags[i] if ckpt_flags is not None else use_ckpt
            h = self._run_layer(i, h, pos_emb, attn_mask, conv_mask, None, use_ckpt=c_i, lora_enabled=lora_enabled)
        return h

    def _run_decoder(self, h: torch.Tensor, pos_emb, attn_mask, conv_mask, use_ckpt: bool = False, ckpt_flags: Optional[dict[int, bool]] = None):
        for i in range(self.cfg.loop_end + 1, self.num_layers):
            c_i = ckpt_flags[i] if ckpt_flags is not None else use_ckpt
            h = self._run_layer(i, h, pos_emb, attn_mask, conv_mask, None, use_ckpt=c_i, lora_enabled=False)
        # Collapse 4-stream [B, T, 8192] -> [B, T, 2048] via hyper_connection_mixer!
        if use_ckpt and h.requires_grad:
            return checkpoint(self.base.model.hyper_connection_mixer, h, use_reentrant=False)
        return self.base.model.hyper_connection_mixer(h)

    def forward_train_v2_sft(
        self,
        input_ids: torch.Tensor,
        labels: torch.Tensor,
        num_loops: int = 3,
        hard_frac: float = 0.25,
        hard_boost: float = 3.0,
        margin: float = 0.03,
        margin_coef: float = 0.40,
        kl_coef: float = 0.08,
        kl_sample_tokens: int = 256,
    ) -> dict:
        """Shared-LoRA LoopUS SFT with Hard-Token Focusing + Progressive Depth Margin + Base KL Anchor."""
        assert self.cfg.share_lora_k1
        assert 2 <= num_loops <= self.cfg.max_loops

        # 1. Frozen Encoder (includes L1 CPU N-gram PLE!) + Frozen Base Reference under no_grad
        with torch.no_grad():
            h, pos_emb, attn_mask, conv_mask, ple_ids = self._prepare_inputs(input_ids)
            for i in range(self.cfg.loop_start):
                h = self._run_layer(i, h, pos_emb, attn_mask, conv_mask, ple_ids, use_ckpt=False, lora_enabled=False)
            h0 = h  # [B, T, 8192]
            h_ref = self._run_core(h0, pos_emb, attn_mask, conv_mask, use_ckpt=False, lora_enabled=False)
            dec_ref = self._run_decoder(h_ref, pos_emb, attn_mask, conv_mask, use_ckpt=False)

            shift_labels = labels[:, 1:].reshape(-1)
            valid_idx = torch.nonzero(shift_labels != -100, as_tuple=False).squeeze(-1)
            n_valid = valid_idx.numel()
            if n_valid > kl_sample_tokens:
                perm = torch.randperm(n_valid, device=input_ids.device)[:kl_sample_tokens]
                kl_pos = valid_idx[perm]
            else:
                kl_pos = valid_idx
            ref_h_kl = dec_ref[:, :-1, :].reshape(-1, self.hidden_size)[kl_pos]
            ref_logits_kl = F.linear(ref_h_kl, self.base.lm_head.weight).float()
            ref_logp_kl = F.log_softmax(ref_logits_kl, dim=-1)
            ref_p_kl = ref_logp_kl.exp()
            del h_ref, dec_ref, ref_logits_kl

        h0_det = h0.detach()

        # 2. Pass k=1 (Shared LoRA ON, checkpointed)
        step_e0 = self.step_embed.weight[0].to(h0_det.dtype).view(1, 1, -1)
        h1 = self._run_core(h0_det + step_e0, pos_emb, attn_mask, conv_mask, use_ckpt=True, lora_enabled=True)
        dec1 = self._run_decoder(h1, pos_emb, attn_mask, conv_mask, use_ckpt=True)
        loss_k1, per_tok_1 = chunked_token_losses_and_objective(
            dec1, self.base.lm_head.weight, labels,
            chunk_size=self.cfg.ce_chunk_size, use_checkpoint=True, return_per_tok=True,
        )
        k1_h_kl = dec1[:, :-1, :].reshape(-1, self.hidden_size)[kl_pos]
        k1_logp_kl = F.log_softmax(F.linear(k1_h_kl, self.base.lm_head.weight).float(), dim=-1)
        kl_loss = (ref_p_kl * (ref_logp_kl - k1_logp_kl)).sum(dim=-1).mean()
        del dec1, k1_h_kl, k1_logp_kl

        with torch.no_grad():
            if per_tok_1.numel() > 0:
                q_thresh = torch.quantile(per_tok_1, 1.0 - hard_frac)
                w_hard = 1.0 + hard_boost * (per_tok_1 >= q_thresh).float()
                w_hard = w_hard / w_hard.mean().clamp_min(1e-6)
            else:
                w_hard = None

        # 3. Passes k=2..num_loops
        h_prev = h1
        prev_tok_loss = per_tok_1.detach()
        step_losses = {1: float(loss_k1.detach().item())}
        loop_loss_terms = []
        g_in_m = g_out_m = 0.0

        for k in range(2, num_loops + 1):
            g_in = self.in_gate(h0_det, h_prev)
            step_e = self.step_embed.weight[k - 1].to(h0_det.dtype).view(1, 1, -1)
            h_in = h0_det + g_in * (h_prev - h0_det) + step_e
            u_k = self._run_core(h_in, pos_emb, attn_mask, conv_mask, use_ckpt=True, lora_enabled=True)
            g_out = self.out_gate(h_prev, u_k)
            h_k = h_prev + g_out * (u_k - h_prev)
            dec_k = self._run_decoder(h_k, pos_emb, attn_mask, conv_mask, use_ckpt=True)
            loss_k, per_tok_k = chunked_token_losses_and_objective(
                dec_k, self.base.lm_head.weight, labels,
                weights=w_hard,
                prev_per_tok_loss=prev_tok_loss,
                margin=margin,
                margin_coef=margin_coef,
                chunk_size=self.cfg.ce_chunk_size,
                use_checkpoint=True,
                return_per_tok=True,
            )
            del dec_k
            step_losses[k] = float(per_tok_k.mean().item())
            loop_loss_terms.append((k, loss_k))
            prev_tok_loss = per_tok_k.detach()
            h_prev = h_k
            if k == num_loops:
                g_in_m = float(g_in.detach().mean().item())
                g_out_m = float(g_out.detach().mean().item())

        if len(loop_loss_terms) == 1:
            loop_obj = loop_loss_terms[0][1]
        else:
            inter = sum(l for _, l in loop_loss_terms[:-1]) / (len(loop_loss_terms) - 1)
            loop_obj = 0.65 * loop_loss_terms[-1][1] + 0.35 * inter

        total_loss = 0.20 * loss_k1 + kl_coef * kl_loss + 0.80 * loop_obj
        return {
            "loss": total_loss,
            "kl_loss": float(kl_loss.detach().item()),
            "step_losses": step_losses,
            "g_in_mean": g_in_m,
            "g_out_mean": g_out_m,
        }

    def forward_train_v3_latent_sft(
        self,
        input_ids: torch.Tensor,
        labels: torch.Tensor,
        num_loops: int = 3,
        hard_frac: float = 0.30,
        hard_boost: float = 2.5,
        hard_nll_thresh: float = 0.25,
        easy_nll_thresh: float = 0.15,
        rel_margin_rho: float = 0.08,
        margin_coef: float = 0.25,
        kl_coef: float = 0.12,
        kl_sample_tokens: int = 512,
        k2_weight: float = 0.28,
    ) -> dict:
        """LoopUS-v3 Zero-Forgetting Decoupled Training: K=1 === untouched Base (no_grad), Loop-Only LoRA/Router for k>=2.

        Key upgrades over v2:
          1. Pass k=1 runs with lora_enabled=False and NO step_embed[0] -> 100% identical to Base K1 (zero forgetting!).
             Also saves ~30% VRAM and ~35% compute since k=1 needs no activation graph.
          2. Relative progress margin `ReLU(l_k - (1-rho)*l_{k-1})` applied ONLY on genuinely hard tokens (NLL_base > 0.25),
             preventing constant margin from shrinking out_gate on already-easy tokens.
          3. Easy-token Base KL anchor applied directly on K=num_loops (prevents loop passes from drifting on syntax/APIs).
        """
        assert not self.cfg.share_lora_k1, "forward_train_v3_latent_sft requires share_lora_k1=False"
        assert 2 <= num_loops <= self.cfg.max_loops

        # 1. Frozen Encoder + Frozen Base Pass k=1 (exact Base K1 reference, no_grad!)
        with torch.no_grad():
            h, pos_emb, attn_mask, conv_mask, ple_ids = self._prepare_inputs(input_ids)
            for i in range(self.cfg.loop_start):
                h = self._run_layer(i, h, pos_emb, attn_mask, conv_mask, ple_ids, use_ckpt=False, lora_enabled=False)
            h0 = h
            h1 = self._run_core(h0, pos_emb, attn_mask, conv_mask, use_ckpt=False, lora_enabled=False)
            dec1 = self._run_decoder(h1, pos_emb, attn_mask, conv_mask, use_ckpt=False)

            shift_labels = labels[:, 1:].reshape(-1)
            valid_idx = torch.nonzero(shift_labels != -100, as_tuple=False).squeeze(-1)
            n_valid = valid_idx.numel()

            _, per_tok_base = chunked_token_losses_v3(
                dec1, self.base.lm_head.weight, labels,
                chunk_size=self.cfg.ce_chunk_size, use_checkpoint=False, return_per_tok=True,
            )

            # Easy-token Base KL anchor positions (NLL_base < easy_nll_thresh, fallback to all valid)
            easy_rel = torch.nonzero(per_tok_base < easy_nll_thresh, as_tuple=False).squeeze(-1)
            if easy_rel.numel() < 32:
                easy_rel = torch.arange(n_valid, device=input_ids.device)
            if easy_rel.numel() > kl_sample_tokens:
                perm = torch.randperm(easy_rel.numel(), device=input_ids.device)[:kl_sample_tokens]
                kl_pos = valid_idx[easy_rel[perm]]
            else:
                kl_pos = valid_idx[easy_rel]
            ref_h_kl = dec1[:, :-1, :].reshape(-1, self.hidden_size)[kl_pos]
            ref_logits_kl = F.linear(ref_h_kl, self.base.lm_head.weight).float()
            ref_logp_kl = F.log_softmax(ref_logits_kl, dim=-1)
            ref_p_kl = ref_logp_kl.exp()
            del dec1, ref_h_kl, ref_logits_kl

            if per_tok_base.numel() > 0:
                q_thresh = torch.quantile(per_tok_base, 1.0 - hard_frac)
                hard_mask = (per_tok_base > hard_nll_thresh).float()
                focus_mask = ((per_tok_base >= q_thresh) | (per_tok_base > hard_nll_thresh)).float()
                w_hard = 1.0 + hard_boost * focus_mask
                w_hard = w_hard / w_hard.mean().clamp_min(1e-6)
            else:
                hard_mask = None
                w_hard = None

        h0_det = h0.detach()
        h_prev = h1.detach()
        prev_tok_loss = per_tok_base.detach()
        step_losses = {1: float(per_tok_base.mean().item()) if per_tok_base.numel() > 0 else 0.0}
        loop_loss_terms = []
        gate_stats = {}
        drift_stats = {}
        kl_loss = h0_det.new_zeros((), dtype=torch.float32)

        # 2. Loop-Specialized Passes k=2..num_loops (Loop-Only LoRA + Router LoRA ON)
        for k in range(2, num_loops + 1):
            g_in = self.in_gate(h0_det, h_prev)
            step_e = self.step_embed.weight[k - 1].to(h0_det.dtype).view(1, 1, -1)
            h_in = h0_det + g_in * (h_prev - h0_det) + step_e
            u_k = self._run_core(h_in, pos_emb, attn_mask, conv_mask, use_ckpt=True, lora_enabled=True)
            g_out = self.out_gate(h_prev, u_k)
            h_k = h_prev + g_out * (u_k - h_prev)
            dec_k = self._run_decoder(h_k, pos_emb, attn_mask, conv_mask, use_ckpt=True)

            loss_k, per_tok_k = chunked_token_losses_v3(
                dec_k, self.base.lm_head.weight, labels,
                weights=w_hard,
                prev_per_tok_loss=prev_tok_loss,
                hard_mask=hard_mask,
                rel_margin_rho=rel_margin_rho,
                margin_coef=margin_coef,
                chunk_size=self.cfg.ce_chunk_size,
                use_checkpoint=True,
                return_per_tok=True,
            )

            if k == num_loops and kl_pos.numel() > 0 and kl_coef > 0.0:
                k_h_kl = dec_k[:, :-1, :].reshape(-1, self.hidden_size)[kl_pos]
                k_logp_kl = F.log_softmax(F.linear(k_h_kl, self.base.lm_head.weight).float(), dim=-1)
                kl_loss = (ref_p_kl * (ref_logp_kl - k_logp_kl)).sum(dim=-1).mean()
                del k_h_kl, k_logp_kl

            del dec_k
            with torch.no_grad():
                step_losses[k] = float(per_tok_k.mean().item()) if per_tok_k.numel() > 0 else 0.0
                gate_stats[f"g_in_k{k}"] = float(g_in.detach().mean().item())
                gate_stats[f"g_out_k{k}"] = float(g_out.detach().mean().item())
                denom = h_prev.detach().float().norm(dim=-1).mean().clamp_min(1e-6)
                drift_stats[f"drift_k{k}"] = float((h_k.detach() - h_prev.detach()).float().norm(dim=-1).mean().item() / denom.item())

            loop_loss_terms.append((k, loss_k))
            prev_tok_loss = per_tok_k.detach()
            h_prev = h_k

        if len(loop_loss_terms) == 1:
            loop_obj = loop_loss_terms[0][1]
        else:
            inter = sum(l for _, l in loop_loss_terms[:-1]) / (len(loop_loss_terms) - 1)
            loop_obj = (1.0 - k2_weight) * loop_loss_terms[-1][1] + k2_weight * inter

        total_loss = loop_obj + kl_coef * kl_loss
        return {
            "loss": total_loss,
            "kl_loss": float(kl_loss.detach().item()),
            "step_losses": step_losses,
            "g_in_mean": gate_stats.get(f"g_in_k{num_loops}", 0.0),
            "g_out_mean": gate_stats.get(f"g_out_k{num_loops}", 0.0),
            "gate_stats": gate_stats,
            "drift_stats": drift_stats,
        }

    def forward_train_v3_distill_pair(
        self,
        long_ids: torch.Tensor,
        long_ans_start: int,
        compact_ids: torch.Tensor,
        compact_labels: torch.Tensor,
        compact_ans_start: int,
        ans_len: int,
        num_loops: int = 3,
        distill_coef: float = 0.35,
        distill_temp: float = 1.5,
        kl_coef: float = 0.08,
        kl_sample_tokens: int = 256,
    ) -> dict:
        """Cross-Length Latent-CoT Self-Distillation on a single paired sample (B=1).

        Teacher (frozen Base K1, no_grad): sees `prompt + think_long + ans_compact`
        Student (LoopUS-v3 K=3):           sees `prompt + think_compact + ans_compact`
        Matches exact token-aligned answer distributions D_KL(p_Base(ans|think_long) || p_K3(ans|think_compact)),
        teaching K=2,3's recurrent depth to supply the reasoning confidence of the omitted verbose thinking steps!
        """
        assert not self.cfg.share_lora_k1
        assert long_ids.shape[0] == 1 and compact_ids.shape[0] == 1 and ans_len > 0

        # 1. Teacher pass on LONG thinking + ans_compact (frozen Base K1, no_grad)
        with torch.no_grad():
            hl, pos_l, am_l, cm_l, ple_l = self._prepare_inputs(long_ids)
            for i in range(self.cfg.loop_start):
                hl = self._run_layer(i, hl, pos_l, am_l, cm_l, ple_l, use_ckpt=False, lora_enabled=False)
            hl1 = self._run_core(hl, pos_l, am_l, cm_l, use_ckpt=False, lora_enabled=False)
            dec_long = self._run_decoder(hl1, pos_l, am_l, cm_l, use_ckpt=False)
            # Predict token at position `long_ans_start + j` from hidden state `long_ans_start - 1 + j`
            teacher_ans_h = dec_long[0, long_ans_start - 1 : long_ans_start - 1 + ans_len, :].detach().clone()
            del hl, hl1, dec_long, pos_l, am_l, cm_l, ple_l

            # Frozen Base pass on COMPACT sequence (for h0, h1, and easy-token KL anchor)
            hc, pos_c, am_c, cm_c, ple_c = self._prepare_inputs(compact_ids)
            for i in range(self.cfg.loop_start):
                hc = self._run_layer(i, hc, pos_c, am_c, cm_c, ple_c, use_ckpt=False, lora_enabled=False)
            h0 = hc
            h1 = self._run_core(h0, pos_c, am_c, cm_c, use_ckpt=False, lora_enabled=False)
            dec1 = self._run_decoder(h1, pos_c, am_c, cm_c, use_ckpt=False)
            shift_labels = compact_labels[:, 1:].reshape(-1)
            valid_idx = torch.nonzero(shift_labels != -100, as_tuple=False).squeeze(-1)
            n_valid = valid_idx.numel()
            if n_valid > kl_sample_tokens:
                perm = torch.randperm(n_valid, device=compact_ids.device)[:kl_sample_tokens]
                kl_pos = valid_idx[perm]
            else:
                kl_pos = valid_idx
            ref_h_kl = dec1[:, :-1, :].reshape(-1, self.hidden_size)[kl_pos]
            ref_logp_kl = F.log_softmax(F.linear(ref_h_kl, self.base.lm_head.weight).float(), dim=-1)
            ref_p_kl = ref_logp_kl.exp()
            k1_ce = chunked_causal_lm_loss(dec1, self.base.lm_head.weight, compact_labels, use_checkpoint=False).item()
            del dec1, ref_h_kl

        # 2. Student Loop passes k=2..num_loops on COMPACT sequence
        h0_det = h0.detach()
        h_prev = h1.detach()
        ce_k2 = ce_k3 = h0_det.new_zeros((), dtype=torch.float32)
        distill_loss = h0_det.new_zeros((), dtype=torch.float32)
        kl_loss = h0_det.new_zeros((), dtype=torch.float32)
        g_in_m = g_out_m = 0.0

        for k in range(2, num_loops + 1):
            g_in = self.in_gate(h0_det, h_prev)
            step_e = self.step_embed.weight[k - 1].to(h0_det.dtype).view(1, 1, -1)
            h_in = h0_det + g_in * (h_prev - h0_det) + step_e
            u_k = self._run_core(h_in, pos_c, am_c, cm_c, use_ckpt=True, lora_enabled=True)
            g_out = self.out_gate(h_prev, u_k)
            h_k = h_prev + g_out * (u_k - h_prev)
            dec_k = self._run_decoder(h_k, pos_c, am_c, cm_c, use_ckpt=True)

            ce_k = chunked_causal_lm_loss(
                dec_k, self.base.lm_head.weight, compact_labels,
                chunk_size=self.cfg.ce_chunk_size, use_checkpoint=True,
            )
            if k < num_loops:
                ce_k2 = ce_k
            else:
                ce_k3 = ce_k
                # Token-aligned cross-length answer distillation (chunked for low VRAM!)
                student_ans_h = dec_k[0, compact_ans_start - 1 : compact_ans_start - 1 + ans_len, :]
                d_sum = h0_det.new_zeros((), dtype=torch.float32)
                c_sz = min(self.cfg.ce_chunk_size, 512)
                for s in range(0, ans_len, c_sz):
                    e = min(s + c_sz, ans_len)
                    d_sum = d_sum + checkpoint(
                        _chunked_kl_distill_block,
                        student_ans_h[s:e], self.base.lm_head.weight, teacher_ans_h[s:e], distill_temp,
                        use_reentrant=False,
                    )
                distill_loss = d_sum / ans_len
                if kl_pos.numel() > 0 and kl_coef > 0.0:
                    k_h_kl = dec_k[:, :-1, :].reshape(-1, self.hidden_size)[kl_pos]
                    k_logp_kl = F.log_softmax(F.linear(k_h_kl, self.base.lm_head.weight).float(), dim=-1)
                    kl_loss = (ref_p_kl * (ref_logp_kl - k_logp_kl)).sum(dim=-1).mean()
                    del k_h_kl, k_logp_kl
                g_in_m = float(g_in.detach().mean().item())
                g_out_m = float(g_out.detach().mean().item())
            del dec_k
            h_prev = h_k

        total_loss = 0.72 * ce_k3 + 0.28 * ce_k2 + distill_coef * distill_loss + kl_coef * kl_loss
        return {
            "loss": total_loss,
            "distill_loss": float(distill_loss.detach().item()),
            "kl_loss": float(kl_loss.detach().item()),
            "step_losses": {1: float(k1_ce), 2: float(ce_k2.detach().item()), 3: float(ce_k3.detach().item())},
            "g_in_mean": g_in_m,
            "g_out_mean": g_out_m,
        }

    @torch.no_grad()
    def get_trainable_state_gpu(self) -> dict[str, torch.Tensor]:
        """Snapshot all trainable adapter parameters on GPU (~150 MB) for <0.5ms adapter swapping."""
        return {k: v.detach().clone() for k, v in self.named_parameters() if v.requires_grad}

    @torch.no_grad()
    def load_trainable_state_gpu(self, sd_gpu: dict[str, torch.Tensor]):
        """Restore trainable adapter parameters in-place on GPU in <0.5ms."""
        pmap = dict(self.named_parameters())
        for k, v in sd_gpu.items():
            pmap[k].data.copy_(v)

    @torch.no_grad()
    def _prepare_rope_only(self, pos_1d: torch.Tensor, ref_tensor: torch.Tensor):
        rope_pos = pos_1d.view(1, 1, -1).expand(3, 1, -1)
        return self.base.model.rotary_emb(ref_tensor, rope_pos)

    def _build_selective_ckpt_plan(self, T: int, selective_ckpt: bool, target_gb: float = 68.0) -> dict[int, dict[int, bool]]:
        """QSA-first VRAM-bounded selective checkpoint plan for k in (2, 3), keeping peak <= ~68 GB on 96 GB GPU."""
        # Layer indices executed per pass k: Core L12..27 (16) + Dec L28..39 (12) = 28 per loop -> 56 total
        core_ids = list(range(self.cfg.loop_start, self.cfg.loop_end + 1))
        dec_ids = list(range(self.cfg.loop_end + 1, self.num_layers))
        if not selective_ckpt:
            return {k: {i: True for i in core_ids + dec_ids} for k in (2, 3)}

        base_gb = 38.5 + 2.5 * (T / 1000.0)
        per_layer_gb = 0.215 * (T / 1000.0)
        n_no_ckpt = min(56, max(0, int((target_gb - base_gb) / max(per_layer_gb, 1e-4))))

        # Prioritize skipping checkpoint on QSA layers FIRST (highest recompute ms per GB!), then Decoder, then Core
        layers = self.base.model.layers
        qsa_slots = [(k, i) for k in (3, 2) for i in (dec_ids + core_ids) if layers[i].layer_type != "linear_attention"]
        gdn_slots = [(k, i) for k in (3, 2) for i in (dec_ids + core_ids) if layers[i].layer_type == "linear_attention"]
        skip_set = set((qsa_slots + gdn_slots)[:n_no_ckpt])
        return {k: {i: ((k, i) not in skip_set) for i in core_ids + dec_ids} for k in (2, 3)}

    @torch.no_grad()
    def compute_rltt_ref_logps(
        self,
        input_ids: torch.Tensor,
        resp_start: int,
        num_loops: int = 3,
    ) -> dict[str, torch.Tensor]:
        """Pre-compute exact PyTorch FP32 per-response-token log-probs for Base (K=1) and current policy (K=2..num_loops).

        Returns CPU float32 tensors of shape [L_resp] where L_resp = T - resp_start.
        """
        return self.compute_rltt_ref_logps_and_cache(
            input_ids, resp_start=resp_start, num_loops=num_loops,
            s2a_sd_gpu=None, cur_sd_gpu=None, cache_h01=False,
        )

    @torch.no_grad()
    def compute_rltt_ref_logps_and_cache(
        self,
        input_ids: torch.Tensor,
        resp_start: int,
        num_loops: int = 3,
        s2a_sd_gpu: Optional[dict[str, torch.Tensor]] = None,
        cur_sd_gpu: Optional[dict[str, torch.Tensor]] = None,
        cache_h01: bool = False,
    ) -> dict[str, torch.Tensor]:
        """Merged RefLogP-cur + RefLogP-S2A sharing Frozen Encoder + Base K=1 + optional CPU pinned (h0, h1) cache."""
        assert not self.cfg.share_lora_k1, "RLTT-GRPO requires share_lora_k1=False (K=1 === Base)"
        assert input_ids.shape[0] == 1 and 1 <= resp_start < input_ids.shape[1]
        T = input_ids.shape[1]
        targets = input_ids[0, resp_start:T]
        use_fast = getattr(self.base, "_use_fast_kernels", False)
        if use_fast:
            from .fast_kernels import fast_chunked_target_logp_nograd as _logp_fn
        else:
            _logp_fn = _chunked_target_logp_nograd

        h, pos_emb, attn_mask, conv_mask, ple_ids = self._prepare_inputs(input_ids)
        for i in range(self.cfg.loop_start):
            h = self._run_layer(i, h, pos_emb, attn_mask, conv_mask, ple_ids, use_ckpt=False, lora_enabled=False)
        h0 = h

        # K=1 === untouched Base
        h1 = self._run_core(h0, pos_emb, attn_mask, conv_mask, use_ckpt=False, lora_enabled=False)
        dec1 = self._run_decoder(h1, pos_emb, attn_mask, conv_mask, use_ckpt=False)
        base_logp = _logp_fn(
            dec1[0, resp_start - 1 : T - 1, :], self.base.lm_head.weight, targets, self.cfg.ce_chunk_size
        ).cpu()
        del dec1

        out = {"base_logp": base_logp}
        h_prev = h1
        for k in range(2, num_loops + 1):
            g_in = self.in_gate(h0, h_prev)
            step_e = self.step_embed.weight[k - 1].to(h0.dtype).view(1, 1, -1)
            h_in = h0 + g_in * (h_prev - h0) + step_e
            u_k = self._run_core(h_in, pos_emb, attn_mask, conv_mask, use_ckpt=False, lora_enabled=True)
            g_out = self.out_gate(h_prev, u_k)
            h_prev = h_prev + g_out * (u_k - h_prev)
            dec_k = self._run_decoder(h_prev, pos_emb, attn_mask, conv_mask, use_ckpt=False)
            out[f"old_logp_k{k}"] = _logp_fn(
                dec_k[0, resp_start - 1 : T - 1, :], self.base.lm_head.weight, targets, self.cfg.ce_chunk_size
            ).cpu()
            del dec_k

        # Merged Stage 2A reference pass reusing EXACT SAME (h0, h1) — zero Enc/BaseK1/BaseDec recompute!
        if s2a_sd_gpu is not None:
            assert cur_sd_gpu is not None, "cur_sd_gpu required when s2a_sd_gpu is provided"
            self.load_trainable_state_gpu(s2a_sd_gpu)
            h_prev_s2a = h1
            for k in range(2, num_loops + 1):
                g_in = self.in_gate(h0, h_prev_s2a)
                step_e = self.step_embed.weight[k - 1].to(h0.dtype).view(1, 1, -1)
                h_in = h0 + g_in * (h_prev_s2a - h0) + step_e
                u_k = self._run_core(h_in, pos_emb, attn_mask, conv_mask, use_ckpt=False, lora_enabled=True)
                g_out = self.out_gate(h_prev_s2a, u_k)
                h_prev_s2a = h_prev_s2a + g_out * (u_k - h_prev_s2a)
                dec_k = self._run_decoder(h_prev_s2a, pos_emb, attn_mask, conv_mask, use_ckpt=False)
                out[f"s2a_logp_k{k}"] = _logp_fn(
                    dec_k[0, resp_start - 1 : T - 1, :], self.base.lm_head.weight, targets, self.cfg.ce_chunk_size
                ).cpu()
                del dec_k
            self.load_trainable_state_gpu(cur_sd_gpu)

        if cache_h01:
            # Store compact [1, T, 8192] BF16 in pinned CPU RAM (~110 MB per T=3413 traj)
            h0_cpu = torch.empty(h0.shape, dtype=h0.dtype, pin_memory=True)
            h1_cpu = torch.empty(h1.shape, dtype=h1.dtype, pin_memory=True)
            h0_cpu.copy_(h0, non_blocking=False)
            h1_cpu.copy_(h1, non_blocking=False)
            out["h0_cpu"] = h0_cpu
            out["h1_cpu"] = h1_cpu

        return out

    def forward_train_v3_rltt_grpo(
        self,
        input_ids: torch.Tensor,
        resp_start: int,
        advantage: float,
        base_logp: torch.Tensor,
        old_logp_k2: torch.Tensor,
        old_logp_k3: torch.Tensor,
        s2a_logp_k2: Optional[torch.Tensor] = None,
        s2a_logp_k3: Optional[torch.Tensor] = None,
        num_loops: int = 3,
        clip_low: float = 0.20,
        clip_high: float = 0.28,
        kl_s2a_coef: float = 0.03,
        kl_easy_base_coef: float = 0.01,
        easy_nll_thresh: float = 0.15,
        depth_inc_coef: float = 0.08,
        hard_nll_thresh: float = 0.25,
        k2_weight: float = 0.25,
        cached_h0: Optional[torch.Tensor] = None,
        cached_h1: Optional[torch.Tensor] = None,
        selective_ckpt: bool = False,
    ) -> dict:
        """Stage 2B v2 Length-Aware RLTT-GRPO (Balanced Dr.GRPO + Stage2A ref KL + easy-only Base KL + multi-depth credit).

        Supports P1 cached (h0, h1) skipping 28 frozen layers, P4 1-pass fused chunked RLTT-PG LMHead,
        and P5 dynamic selective checkpointing.
        """
        assert not self.cfg.share_lora_k1, "forward_train_v3_rltt_grpo requires share_lora_k1=False"
        assert input_ids.shape[0] == 1 and num_loops == 3
        T = input_ids.shape[1]
        L_resp = T - resp_start
        assert L_resp > 0 and base_logp.shape[0] == L_resp
        targets = input_ids[0, resp_start:T]
        dev = input_ids.device
        use_fast = getattr(self.base, "_use_fast_kernels", False)

        base_lp = base_logp.to(device=dev, dtype=torch.float32, non_blocking=True)
        old_lp_map = {
            2: old_logp_k2.to(device=dev, dtype=torch.float32, non_blocking=True),
            3: old_logp_k3.to(device=dev, dtype=torch.float32, non_blocking=True),
        }
        s2a_lp_map = {
            2: (s2a_logp_k2 if s2a_logp_k2 is not None else old_logp_k2).to(device=dev, dtype=torch.float32, non_blocking=True),
            3: (s2a_logp_k3 if s2a_logp_k3 is not None else old_logp_k3).to(device=dev, dtype=torch.float32, non_blocking=True),
        }

        # 1. Frozen Encoder + Untouched Base Pass k=1 (reuse cached_h0/h1 if provided -> skip 28 frozen layers!)
        if cached_h0 is not None and cached_h1 is not None:
            with torch.no_grad():
                h0_det = cached_h0.detach()
                h_prev = cached_h1.detach()
                pos_emb = self._prepare_rope_only(torch.arange(T, device=dev, dtype=torch.long), h0_det)
                if use_fast:
                    attn_mask = None
                    conv_mask = None
                else:
                    _, _, attn_mask, conv_mask, _ = self._prepare_inputs(input_ids)
        else:
            with torch.no_grad():
                h, pos_emb, attn_mask, conv_mask, ple_ids = self._prepare_inputs(input_ids)
                for i in range(self.cfg.loop_start):
                    h = self._run_layer(i, h, pos_emb, attn_mask, conv_mask, ple_ids, use_ckpt=False, lora_enabled=False)
                h0 = h
                h1 = self._run_core(h0, pos_emb, attn_mask, conv_mask, use_ckpt=False, lora_enabled=False)
            h0_det = h0.detach()
            h_prev = h1.detach()

        c_sz = self.cfg.ce_chunk_size
        adv = float(advantage)
        ckpt_plan = self._build_selective_ckpt_plan(T, selective_ckpt and use_fast)

        loss_sums = {}
        k2_logp_det = None
        stats = {"L_resp": L_resp}
        if use_fast:
            from .fast_kernels import fused_chunked_rltt_pg_loss
            adv_per_tok = torch.full((L_resp,), adv, dtype=torch.float32, device=dev)
            tok_weight = torch.ones((L_resp,), dtype=torch.float32, device=dev)

        # 2. Trainable Loop Passes k=2, 3 (Loop-Only Core LoRA + Router LoRA ON)
        for k in (2, 3):
            g_in = self.in_gate(h0_det, h_prev)
            step_e = self.step_embed.weight[k - 1].to(h0_det.dtype).view(1, 1, -1)
            h_in = h0_det + g_in * (h_prev - h0_det) + step_e
            u_k = self._run_core(h_in, pos_emb, attn_mask, conv_mask, use_ckpt=True, lora_enabled=True, ckpt_flags=ckpt_plan[k])
            g_out = self.out_gate(h_prev, u_k)
            h_k = h_prev + g_out * (u_k - h_prev)
            dec_k = self._run_decoder(h_k, pos_emb, attn_mask, conv_mask, use_ckpt=False, ckpt_flags=ckpt_plan[k])

            h_resp = dec_k[0, resp_start - 1 : T - 1, :]
            old_lp = old_lp_map[k]
            s2a_lp = s2a_lp_map[k]
            cur_k2_ref = k2_logp_det if k == 3 else None
            cur_d_coef = depth_inc_coef if k == 3 else 0.0

            if use_fast:
                # P4: 1-Pass Fused Chunked RLTT-PG Linear+CE (computes loss, cur_lp, AND d_h_unit in 1 pass!)
                l_sum, cur_lp = fused_chunked_rltt_pg_loss(
                    h_resp, self.base.lm_head.weight, targets,
                    old_lp, base_lp, s2a_lp, cur_k2_ref,
                    adv_per_tok, tok_weight,
                    clip_low, clip_high, kl_s2a_coef, kl_easy_base_coef,
                    easy_nll_thresh, cur_d_coef, hard_nll_thresh, c_sz,
                )
            else:
                with torch.no_grad():
                    cur_lp = _chunked_target_logp_nograd(h_resp.detach(), self.base.lm_head.weight, targets, c_sz)
                l_sum = h0_det.new_zeros((), dtype=torch.float32)
                for s in range(0, L_resp, c_sz):
                    e = min(s + c_sz, L_resp)
                    k2_c = cur_k2_ref[s:e] if cur_k2_ref is not None else None
                    l_sum = l_sum + checkpoint(
                        _chunked_rltt_pg_block,
                        h_resp[s:e], self.base.lm_head.weight, targets[s:e],
                        old_lp[s:e], base_lp[s:e], s2a_lp[s:e], k2_c,
                        adv, clip_low, clip_high, kl_s2a_coef, kl_easy_base_coef,
                        easy_nll_thresh, cur_d_coef, hard_nll_thresh,
                        use_reentrant=False,
                    )

            with torch.no_grad():
                ratio_k = (cur_lp - old_lp).clamp(-5.0, 5.0).exp()
                clipped = (
                    ((adv > 0.0) & (ratio_k > 1.0 + clip_high))
                    | ((adv < 0.0) & (ratio_k < 1.0 - clip_low))
                ).float().mean().item()
                log_rs = (s2a_lp - cur_lp).clamp(-8.0, 8.0)
                kl_s = (log_rs.exp() - log_rs - 1.0).clamp(0.0, 10.0).mean().item()
                easy_m = ((-base_lp) < easy_nll_thresh).float()
                log_rb = (base_lp - cur_lp).clamp(-8.0, 8.0)
                kl_eb = ((log_rb.exp() - log_rb - 1.0).clamp(0.0, 10.0) * easy_m).sum().item() / max(1.0, easy_m.sum().item())
                stats[f"mean_logp_k{k}"] = float(cur_lp.mean().item())
                stats[f"mean_ratio_k{k}"] = float(ratio_k.mean().item())
                stats[f"clip_frac_k{k}"] = float(clipped)
                stats[f"kl_s2a_k{k}"] = float(kl_s)
                stats[f"kl_easy_base_k{k}"] = float(kl_eb)
                stats[f"g_in_k{k}"] = float(g_in.detach().mean().item())
                stats[f"g_out_k{k}"] = float(g_out.detach().mean().item())
                if k == 2:
                    k2_logp_det = cur_lp

            loss_sums[k] = l_sum
            del dec_k
            h_prev = h_k

        total_loss_sum = (1.0 - k2_weight) * loss_sums[3] + k2_weight * loss_sums[2]
        total_loss_mean = total_loss_sum / float(L_resp)
        stats["loss_sum"] = total_loss_sum
        stats["loss_mean_tensor"] = total_loss_mean
        stats["loss_mean"] = float(total_loss_mean.detach().item())
        stats["depth_gain_k23"] = stats["mean_logp_k3"] - stats["mean_logp_k2"]
        return stats

    def forward_train_v3_rltt_grpo_packed(
        self,
        trajs: list[dict],
        refs_list: list[dict],
        cached_h01_list: Optional[list[tuple[torch.Tensor, torch.Tensor]]] = None,
        num_loops: int = 3,
        clip_low: float = 0.20,
        clip_high: float = 0.28,
        kl_s2a_coef: float = 0.03,
        kl_easy_base_coef: float = 0.01,
        easy_nll_thresh: float = 0.15,
        depth_inc_coef: float = 0.08,
        hard_nll_thresh: float = 0.25,
        k2_weight: float = 0.25,
        selective_ckpt: bool = True,
    ) -> dict:
        """P5b: Zero-padding Varlen Sequence Packing for multiple short trajectories (each T_i <= 2048).

        Uses exact document-isolated `cu_seqlens` (fla Triton conv1d & GDN) + block-diagonal causal FlexAttention
        (exact QSA since every doc <= 2048!) + exact Dr.GRPO per-trajectory 1/L_resp_i mean weighting.
        Returns `loss_mean_tensor` = (1/P) * sum_{i=1..P} loss_mean_i.
        """
        from .fast_kernels import (
            clear_packed_context,
            fused_chunked_rltt_pg_loss,
            prepare_doc_causal_flex_args,
            set_packed_context,
        )

        assert not self.cfg.share_lora_k1 and num_loops == 3
        assert getattr(self.base, "_use_fast_kernels", False), "Packed training requires fast kernels enabled!"
        P = len(trajs)
        assert P >= 2
        dev = next(self.parameters()).device

        lens = [len(t["full_ids"]) for t in trajs]
        max_doc_len = max(lens)
        assert max_doc_len <= 2048, f"Packed QSA requires each trajectory <= 2048 tokens, got {max_doc_len}"
        T_pack = sum(lens)

        # Build cu_seqlens, per-doc position_ids, and doc_ids on GPU
        cu_list = [0]
        pos_parts, doc_parts = [], []
        resp_h_indices, target_parts = [], []
        base_parts, old2_parts, old3_parts, s2a2_parts, s2a3_parts = [], [], [], [], []
        adv_parts, weight_parts = [], []
        offset = 0
        tot_resp = 0
        for idx, (t, r) in enumerate(zip(trajs, refs_list)):
            Ti = len(t["full_ids"])
            rs = int(t["resp_start"])
            Lr = Ti - rs
            tot_resp += Lr
            cu_list.append(offset + Ti)
            pos_parts.append(torch.arange(Ti, dtype=torch.long, device=dev))
            doc_parts.append(torch.full((Ti,), idx, dtype=torch.int32, device=dev))
            resp_h_indices.append(torch.arange(offset + rs - 1, offset + Ti - 1, dtype=torch.long, device=dev))
            target_parts.append(torch.tensor(t["full_ids"][rs:Ti], dtype=torch.long, device=dev))
            base_parts.append(r["base_logp"].to(device=dev, dtype=torch.float32, non_blocking=True))
            old2_parts.append(r["old_logp_k2"].to(device=dev, dtype=torch.float32, non_blocking=True))
            old3_parts.append(r["old_logp_k3"].to(device=dev, dtype=torch.float32, non_blocking=True))
            s2a2_parts.append(r.get("s2a_logp_k2", r["old_logp_k2"]).to(device=dev, dtype=torch.float32, non_blocking=True))
            s2a3_parts.append(r.get("s2a_logp_k3", r["old_logp_k3"]).to(device=dev, dtype=torch.float32, non_blocking=True))
            adv_parts.append(torch.full((Lr,), float(t["advantage"]), dtype=torch.float32, device=dev))
            # Keep per-token weights O(1) inside BF16 d_logits GEMM, divide by mean_L * P after!
            weight_parts.append(torch.full((Lr,), float(tot_resp if False else 1.0) / float(Lr), dtype=torch.float32, device=dev))
            offset += Ti

        mean_L = float(tot_resp) / float(P)
        cu_seqlens = torch.tensor(cu_list, dtype=torch.long, device=dev)
        pos_1d = torch.cat(pos_parts, dim=0)
        doc_ids = torch.cat(doc_parts, dim=0)
        resp_idx = torch.cat(resp_h_indices, dim=0)
        targets = torch.cat(target_parts, dim=0)
        base_lp = torch.cat(base_parts, dim=0)
        old_lp_map = {2: torch.cat(old2_parts, dim=0), 3: torch.cat(old3_parts, dim=0)}
        s2a_lp_map = {2: torch.cat(s2a2_parts, dim=0), 3: torch.cat(s2a3_parts, dim=0)}
        adv_per_tok = torch.cat(adv_parts, dim=0)
        # Scale by mean_L so mean weight is ~1.0 (optimal BF16 dynamic precision in d_logits GEMM!)
        tok_weight = torch.cat(weight_parts, dim=0) * mean_L

        # 1. Obtain exact per-document (h0, h1) — zero cross-doc PLE leakage!
        if cached_h01_list is not None:
            h0_det = torch.cat([h0i.detach() for h0i, _ in cached_h01_list], dim=1)
            h_prev = torch.cat([h1i.detach() for _, h1i in cached_h01_list], dim=1)
        else:
            h0_list, h1_list = [], []
            with torch.no_grad():
                for t in trajs:
                    ids_i = torch.tensor([t["full_ids"]], dtype=torch.long, device=dev)
                    hi, posi, ami, cmi, plei = self._prepare_inputs(ids_i)
                    for li in range(self.cfg.loop_start):
                        hi = self._run_layer(li, hi, posi, ami, cmi, plei, use_ckpt=False, lora_enabled=False)
                    h0_list.append(hi)
                    h1_list.append(self._run_core(hi, posi, ami, cmi, use_ckpt=False, lora_enabled=False))
            h0_det = torch.cat(h0_list, dim=1).detach()
            h_prev = torch.cat(h1_list, dim=1).detach()

        pos_emb = self._prepare_rope_only(pos_1d, h0_det)
        doc_flex_args = prepare_doc_causal_flex_args(doc_ids, T_pack, block_size=64)
        ckpt_plan = self._build_selective_ckpt_plan(T_pack, selective_ckpt)
        c_sz = self.cfg.ce_chunk_size

        loss_sums = {}
        k2_logp_det = None
        stats = {"L_resp": tot_resp, "n_packed": P}

        set_packed_context(cu_seqlens=cu_seqlens, doc_flex_args=doc_flex_args, max_doc_len=max_doc_len)
        try:
            for k in (2, 3):
                g_in = self.in_gate(h0_det, h_prev)
                step_e = self.step_embed.weight[k - 1].to(h0_det.dtype).view(1, 1, -1)
                h_in = h0_det + g_in * (h_prev - h0_det) + step_e
                u_k = self._run_core(h_in, pos_emb, None, None, use_ckpt=True, lora_enabled=True, ckpt_flags=ckpt_plan[k])
                g_out = self.out_gate(h_prev, u_k)
                h_k = h_prev + g_out * (u_k - h_prev)
                dec_k = self._run_decoder(h_k, pos_emb, None, None, use_ckpt=False, ckpt_flags=ckpt_plan[k])

                h_resp = dec_k[0].index_select(0, resp_idx)
                old_lp = old_lp_map[k]
                s2a_lp = s2a_lp_map[k]
                cur_k2_ref = k2_logp_det if k == 3 else None
                cur_d_coef = depth_inc_coef if k == 3 else 0.0

                l_sum, cur_lp = fused_chunked_rltt_pg_loss(
                    h_resp, self.base.lm_head.weight, targets,
                    old_lp, base_lp, s2a_lp, cur_k2_ref,
                    adv_per_tok, tok_weight,
                    clip_low, clip_high, kl_s2a_coef, kl_easy_base_coef,
                    easy_nll_thresh, cur_d_coef, hard_nll_thresh, c_sz,
                )

                with torch.no_grad():
                    ratio_k = (cur_lp - old_lp).clamp(-5.0, 5.0).exp()
                    clipped = (
                        ((adv_per_tok > 0.0) & (ratio_k > 1.0 + clip_high))
                        | ((adv_per_tok < 0.0) & (ratio_k < 1.0 - clip_low))
                    ).float().mean().item()
                    log_rs = (s2a_lp - cur_lp).clamp(-8.0, 8.0)
                    kl_s = (log_rs.exp() - log_rs - 1.0).clamp(0.0, 10.0).mean().item()
                    easy_m = ((-base_lp) < easy_nll_thresh).float()
                    log_rb = (base_lp - cur_lp).clamp(-8.0, 8.0)
                    kl_eb = ((log_rb.exp() - log_rb - 1.0).clamp(0.0, 10.0) * easy_m).sum().item() / max(1.0, easy_m.sum().item())
                    stats[f"mean_logp_k{k}"] = float(cur_lp.mean().item())
                    stats[f"mean_ratio_k{k}"] = float(ratio_k.mean().item())
                    stats[f"clip_frac_k{k}"] = float(clipped)
                    stats[f"kl_s2a_k{k}"] = float(kl_s)
                    stats[f"kl_easy_base_k{k}"] = float(kl_eb)
                    stats[f"g_in_k{k}"] = float(g_in.detach().mean().item())
                    stats[f"g_out_k{k}"] = float(g_out.detach().mean().item())
                    if k == 2:
                        k2_logp_det = cur_lp

                loss_sums[k] = l_sum
                del dec_k
                h_prev = h_k
        finally:
            clear_packed_context()

        # Undo mean_L scaling and average across P trajectories -> exact (1/P) * sum_i loss_mean_i!
        total_loss_mean = ((1.0 - k2_weight) * loss_sums[3] + k2_weight * loss_sums[2]) / (mean_L * float(P))
        stats["loss_mean_tensor"] = total_loss_mean
        stats["loss_mean"] = float(total_loss_mean.detach().item())
        stats["depth_gain_k23"] = stats["mean_logp_k3"] - stats["mean_logp_k2"]
        return stats

    @torch.no_grad()
    def forward_eval_all_k(self, input_ids: torch.Tensor, max_k: int = 4, include_base_ref: bool = True) -> dict[int, torch.Tensor]:
        """Return final-token logits dict {0: Base_K1, 1: K1, ..., max_k: K_max} for MC evaluation."""
        h, pos_emb, attn_mask, conv_mask, ple_ids = self._prepare_inputs(input_ids)
        for i in range(self.cfg.loop_start):
            h = self._run_layer(i, h, pos_emb, attn_mask, conv_mask, ple_ids, use_ckpt=False, lora_enabled=False)
        h0 = h
        out = {}

        if include_base_ref:
            h_ref = self._run_core(h0, pos_emb, attn_mask, conv_mask, use_ckpt=False, lora_enabled=False)
            dec_ref = self._run_decoder(h_ref, pos_emb, attn_mask, conv_mask, use_ckpt=False)
            out[0] = F.linear(dec_ref[:, -1, :], self.base.lm_head.weight).float()

        if self.cfg.share_lora_k1:
            step_e0 = self.step_embed.weight[0].to(h0.dtype).view(1, 1, -1)
            h_prev = self._run_core(h0 + step_e0, pos_emb, attn_mask, conv_mask, use_ckpt=False, lora_enabled=True)
        else:
            h_prev = self._run_core(h0, pos_emb, attn_mask, conv_mask, use_ckpt=False, lora_enabled=False)
        dec1 = self._run_decoder(h_prev, pos_emb, attn_mask, conv_mask, use_ckpt=False)
        out[1] = F.linear(dec1[:, -1, :], self.base.lm_head.weight).float()

        for k in range(2, max_k + 1):
            g_in = self.in_gate(h0, h_prev)
            step_e = self.step_embed.weight[k - 1].to(h0.dtype).view(1, 1, -1)
            h_in = h0 + g_in * (h_prev - h0) + step_e
            u_k = self._run_core(h_in, pos_emb, attn_mask, conv_mask, use_ckpt=False, lora_enabled=True)
            g_out = self.out_gate(h_prev, u_k)
            h_prev = h_prev + g_out * (u_k - h_prev)
            dec_k = self._run_decoder(h_prev, pos_emb, attn_mask, conv_mask, use_ckpt=False)
            out[k] = F.linear(dec_k[:, -1, :], self.base.lm_head.weight).float()
        return out
