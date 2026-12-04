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
    lora_r: int = 16
    lora_alpha: float = 32.0
    ce_chunk_size: int = 1024
    train_max_loops: int = 3
    share_lora_k1: bool = True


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
    """LoopUS SFT post-training wrapper for Qwen4-35B-A3B-FP8."""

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
        self.in_gate = SelectiveGate(
            self.hc_hidden_size, group_size=self.hidden_size,
            bottleneck=cfg.gate_bottleneck, init_bias=cfg.gate_init_bias,
        ).to(device)
        self.out_gate = SelectiveGate(
            self.hc_hidden_size, group_size=self.hidden_size,
            bottleneck=cfg.gate_bottleneck, init_bias=cfg.gate_init_bias,
        ).to(device)
        self.step_embed = nn.Embedding(cfg.max_loops, self.hc_hidden_size, dtype=torch.float32, device=device)
        nn.init.zeros_(self.step_embed.weight)

        # Attach toggleable LoRA to Core layers (L12..27) BF16 linear projections
        self._core_lora_modules: list[ToggleableBF16LoRALinear] = []
        self._layer_lora_modules: dict[int, list[ToggleableBF16LoRALinear]] = {}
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
        conv_mask = causal_mask_mapping["linear_attention"]
        ple_input_ids = input_ids
        if tm.config.ple_layer_ids and conv_mask is not None:
            eos_id = tm.config.eos_token_id
            eos_id = eos_id[0] if isinstance(eos_id, list) else eos_id
            ple_input_ids = torch.where(conv_mask.bool(), ple_input_ids, eos_id)

        position_embeddings = tm.rotary_emb(inputs_embeds, rope_position_ids)
        h_init = inputs_embeds.repeat(1, 1, self.hc_count)  # [B, T, 8192]
        return h_init, position_embeddings, causal_mask_mapping["indexed_attention"], conv_mask, ple_input_ids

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

    def _run_core(self, h: torch.Tensor, pos_emb, attn_mask, conv_mask, use_ckpt: bool = False, lora_enabled: bool = False):
        for i in range(self.cfg.loop_start, self.cfg.loop_end + 1):
            h = self._run_layer(i, h, pos_emb, attn_mask, conv_mask, None, use_ckpt=use_ckpt, lora_enabled=lora_enabled)
        return h

    def _run_decoder(self, h: torch.Tensor, pos_emb, attn_mask, conv_mask, use_ckpt: bool = False):
        for i in range(self.cfg.loop_end + 1, self.num_layers):
            h = self._run_layer(i, h, pos_emb, attn_mask, conv_mask, None, use_ckpt=use_ckpt, lora_enabled=False)
        # Collapse 4-stream [B, T, 8192] -> [B, T, 2048] via hyper_connection_mixer!
        if use_ckpt and h.requires_grad:
            return checkpoint(self.base.model.hyper_connection_mixer, h, use_reentrant=False)
        return self.base.model.hyper_connection_mixer(h)

    def forward_train_sft(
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

        step_e0 = self.step_embed.weight[0].to(h0.dtype).view(1, 1, -1) if self.cfg.share_lora_k1 else 0.0
        h_prev = self._run_core(h0 + step_e0, pos_emb, attn_mask, conv_mask, use_ckpt=False, lora_enabled=self.cfg.share_lora_k1)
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
