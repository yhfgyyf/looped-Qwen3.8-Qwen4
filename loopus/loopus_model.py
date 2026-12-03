"""LoopUS (arXiv:2605.11011) post-training wrapper for Qwen3.8-27B-FP8.

Architecture:
  - Encoder (L0 .. loop_start-1): frozen FP8, runs under torch.no_grad() during training
  - Looped Reasoning Core (loop_start .. loop_end):
      * Pass k=1: pure frozen base model (LoRA disabled) -> exact parity with base model!
      * Pass k>=2:
          h_in  = h0 + in_gate(h0, h_{k-1}) * (h_{k-1} - h0) + step_embed[k-1]
          u_k   = Core(h_in; LoRA enabled)
          h_k   = h_{k-1} + out_gate(h_{k-1}, u_k) * (u_k - h_{k-1})
  - Decoder (loop_end+1 .. 63): frozen FP8, checkpointed during training so gradients flow
    into the looped core without mutating K=1 base capabilities.
"""
from dataclasses import asdict, dataclass
import random
from typing import Optional

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint
from transformers.cache_utils import DynamicCache
from transformers.masking_utils import create_causal_mask, create_recurrent_attention_mask

try:
    from .fp8_linear import FP8BlockLinear
except ImportError:
    from fp8_linear import FP8BlockLinear


@dataclass
class LoopUSConfig:
    loop_start: int = 24       # inclusive (group 6 start; 24 encoder layers before)
    loop_end: int = 39         # inclusive (16 core layers = 4 groups of 3GDN+1Attn; 24 decoder layers after)
    max_loops: int = 4         # supports K = 1, 2, 3, 4
    gate_bottleneck: int = 512
    gate_init_bias: float = -2.0
    lora_r: int = 16
    lora_alpha: float = 32.0
    ce_chunk_size: int = 1024
    # Loop depths sampled during training (uniform over [2..train_max_loops])
    train_max_loops: int = 3
    # V2: share core LoRA across K=1..K so K1->K2->K3 measures pure loop depth without LoRA-toggle confound
    share_lora_k1: bool = False


class RMSNorm(nn.Module):
    def __init__(self, dim: int, eps: float = 1e-6):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(dim, dtype=torch.float32))
        self.eps = eps

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        xf = x.float()
        y = xf * torch.rsqrt(xf.pow(2).mean(dim=-1, keepdim=True) + self.eps)
        return (y * self.weight).to(x.dtype)


class SelectiveGate(nn.Module):
    """Input-dependent selective gate g(a, b) in (0, 1)^H with zero-weight init (FP32 master)."""

    def __init__(self, hidden_size: int, bottleneck: int = 512, init_bias: float = -2.0):
        super().__init__()
        self.norm_a = RMSNorm(hidden_size)
        self.norm_b = RMSNorm(hidden_size)
        self.fc1 = nn.Linear(hidden_size * 2, bottleneck, bias=True, dtype=torch.float32)
        self.fc2 = nn.Linear(bottleneck, hidden_size, bias=True, dtype=torch.float32)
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


def _chunked_ce_block(
    h_chunk: torch.Tensor,
    lm_head_weight: torch.Tensor,
    labels_chunk: torch.Tensor,
) -> torch.Tensor:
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
    """Chunked causal LM objective supporting hard-token weights & progressive depth margin."""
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

    denom = float(n_valid)
    avg_loss = total_loss / denom
    if return_per_tok:
        return avg_loss, torch.cat(per_tok_list, dim=0)
    return avg_loss


def chunked_causal_lm_loss(
    hidden_states: torch.Tensor,
    lm_head_weight: torch.Tensor,
    labels: torch.Tensor,
    chunk_size: int = 1024,
    use_checkpoint: bool = True,
) -> torch.Tensor:
    """Compute exact causal LM cross-entropy without materializing full [T, V] logits."""
    # Shift for next-token prediction
    shift_h = hidden_states[:, :-1, :].reshape(-1, hidden_states.shape[-1])
    shift_labels = labels[:, 1:].reshape(-1)
    valid_mask = shift_labels != -100
    n_valid = valid_mask.sum()
    if n_valid.item() == 0:
        return hidden_states.sum() * 0.0
    valid_h = shift_h[valid_mask]
    valid_labels = shift_labels[valid_mask]
    total_loss = valid_h.new_zeros((), dtype=torch.float32)
    for start in range(0, valid_h.shape[0], chunk_size):
        hc = valid_h[start : start + chunk_size]
        lc = valid_labels[start : start + chunk_size]
        if use_checkpoint and hc.requires_grad:
            loss_c = checkpoint(_chunked_ce_block, hc, lm_head_weight, lc, use_reentrant=False)
        else:
            loss_c = _chunked_ce_block(hc, lm_head_weight, lc)
        total_loss = total_loss + loss_c
    return total_loss / n_valid.float()


def _chunked_v3_sft_block(
    h_chunk: torch.Tensor,
    h_base_chunk: torch.Tensor,
    lm_head_weight: torch.Tensor,
    labels_chunk: torch.Tensor,
    ce_w_chunk: torch.Tensor,
    kl_w_chunk: torch.Tensor,
    prev_loss_chunk: Optional[torch.Tensor],
    margin: float,
    margin_coef: float,
) -> tuple[torch.Tensor, torch.Tensor]:
    """V3 chunked objective: hard-token weighted CE + progressive depth margin + difficulty-inverse exact Base-KL."""
    logits_k = F.linear(h_chunk, lm_head_weight).float()
    logp_k = F.log_softmax(logits_k, dim=-1)
    per_tok = F.nll_loss(logp_k, labels_chunk, reduction="none")
    ce_part = (per_tok * ce_w_chunk).sum()
    if prev_loss_chunk is not None and margin_coef > 0.0:
        m_pen = F.relu(per_tok - prev_loss_chunk + margin)
        ce_part = ce_part + margin_coef * (m_pen * ce_w_chunk).sum()

    with torch.no_grad():
        logits_b = F.linear(h_base_chunk, lm_head_weight).float()
        logp_b = F.log_softmax(logits_b, dim=-1)
        p_b = logp_b.exp()
    kl_tok = (p_b * (logp_b - logp_k)).sum(dim=-1)
    kl_part = (kl_tok * kl_w_chunk).sum()
    return ce_part + kl_part, kl_tok.detach().sum()


def chunked_v3_sft_objective(
    hidden_states: torch.Tensor,
    base_hidden_states: torch.Tensor,
    lm_head_weight: torch.Tensor,
    labels: torch.Tensor,
    ce_weights: torch.Tensor,
    kl_weights: torch.Tensor,
    prev_per_tok_loss: Optional[torch.Tensor] = None,
    margin: float = 0.03,
    margin_coef: float = 0.4,
    chunk_size: int = 512,
    use_checkpoint: bool = True,
    return_per_tok: bool = False,
):
    shift_h = hidden_states[:, :-1, :].reshape(-1, hidden_states.shape[-1])
    shift_hb = base_hidden_states[:, :-1, :].reshape(-1, base_hidden_states.shape[-1])
    shift_labels = labels[:, 1:].reshape(-1)
    valid_mask = shift_labels != -100
    n_valid = int(valid_mask.sum().item())
    if n_valid == 0:
        zero = hidden_states.sum() * 0.0
        return (zero, 0.0, hidden_states.new_zeros((0,), dtype=torch.float32)) if return_per_tok else (zero, 0.0)

    valid_h = shift_h[valid_mask]
    valid_hb = shift_hb[valid_mask].detach()
    valid_labels = shift_labels[valid_mask]
    total_loss = valid_h.new_zeros((), dtype=torch.float32)
    total_kl = 0.0
    per_tok_list = [] if return_per_tok else None

    for start in range(0, n_valid, chunk_size):
        end = min(start + chunk_size, n_valid)
        hc = valid_h[start:end]
        hbc = valid_hb[start:end]
        lc = valid_labels[start:end]
        cw = ce_weights[start:end]
        kw = kl_weights[start:end]
        pc = prev_per_tok_loss[start:end] if prev_per_tok_loss is not None else None

        if return_per_tok:
            with torch.no_grad():
                logits_ng = F.linear(hc.detach(), lm_head_weight).float()
                per_tok_list.append(F.cross_entropy(logits_ng, lc, reduction="none"))

        if use_checkpoint and hc.requires_grad:
            loss_c, kl_c = checkpoint(
                _chunked_v3_sft_block,
                hc, hbc, lm_head_weight, lc, cw, kw, pc, margin, margin_coef,
                use_reentrant=False,
            )
        else:
            loss_c, kl_c = _chunked_v3_sft_block(
                hc, hbc, lm_head_weight, lc, cw, kw, pc, margin, margin_coef
            )
        total_loss = total_loss + loss_c
        total_kl += float(kl_c.item())

    avg_loss = total_loss / float(n_valid)
    avg_kl = total_kl / float(n_valid)
    if return_per_tok:
        return avg_loss, avg_kl, torch.cat(per_tok_list, dim=0)
    return avg_loss, avg_kl


def _chunked_v3_grpo_block(
    h_chunk: torch.Tensor,
    h_base_chunk: torch.Tensor,
    lm_head_weight: torch.Tensor,
    labels_chunk: torch.Tensor,
    old_logp_chunk: Optional[torch.Tensor],
    advantage: float,
    kl_coef: float,
    clip_eps: float,
) -> tuple[torch.Tensor, torch.Tensor]:
    logits_k = F.linear(h_chunk, lm_head_weight).float()
    logp_k = F.log_softmax(logits_k, dim=-1)
    tok_logp = logp_k.gather(-1, labels_chunk.unsqueeze(-1)).squeeze(-1)

    if old_logp_chunk is not None:
        ratio = torch.exp((tok_logp - old_logp_chunk).clamp(-10.0, 10.0))
        surr1 = ratio * advantage
        surr2 = ratio.clamp(1.0 - clip_eps, 1.0 + clip_eps) * advantage
        pg_loss = -torch.minimum(surr1, surr2).sum()
    else:
        pg_loss = -(advantage * tok_logp).sum()

    with torch.no_grad():
        logits_b = F.linear(h_base_chunk, lm_head_weight).float()
        logp_b = F.log_softmax(logits_b, dim=-1)
        p_b = logp_b.exp()
    kl_tok = (p_b * (logp_b - logp_k)).sum(dim=-1)
    return pg_loss + kl_coef * kl_tok.sum(), kl_tok.detach().sum()


class LoopUSQwen35(nn.Module):
    """Wraps Qwen3_5ForCausalLM (with FP8BlockLinear) into a LoopUS latent refinement model."""

    def __init__(self, base_model: nn.Module, cfg: LoopUSConfig):
        super().__init__()
        self.base = base_model
        self.cfg = cfg
        text_cfg = base_model.config
        self.num_layers = text_cfg.num_hidden_layers
        self.hidden_size = text_cfg.hidden_size
        assert 0 < cfg.loop_start <= cfg.loop_end < self.num_layers - 1

        dev = next(base_model.parameters()).device
        self.in_gate = SelectiveGate(self.hidden_size, cfg.gate_bottleneck, cfg.gate_init_bias).to(dev)
        self.out_gate = SelectiveGate(self.hidden_size, cfg.gate_bottleneck, cfg.gate_init_bias).to(dev)
        # Step embeddings for k=1..max_loops (index k-1); FP32 master weights
        self.step_embed = nn.Embedding(cfg.max_loops, self.hidden_size, dtype=torch.float32, device=dev)
        nn.init.zeros_(self.step_embed.weight)

        # Attach pass>=2 LoRA to all FP8BlockLinear modules inside the looped core
        self.core_fp8_modules: list[FP8BlockLinear] = []
        self.layer_fp8_modules: dict[int, list[FP8BlockLinear]] = {}
        if cfg.lora_r > 0:
            for layer_idx in range(cfg.loop_start, cfg.loop_end + 1):
                layer = self.base.model.layers[layer_idx]
                mods = []
                for mod in layer.modules():
                    if isinstance(mod, FP8BlockLinear):
                        mod.attach_lora(cfg.lora_r, cfg.lora_alpha, device=dev)
                        self.core_fp8_modules.append(mod)
                        mods.append(mod)
                self.layer_fp8_modules[layer_idx] = mods

        # Keep base frozen; only LoopUS components + core LoRA are trainable
        self._set_core_lora_enabled(False)

    def _set_core_lora_enabled(self, enabled: bool):
        for mod in self.core_fp8_modules:
            mod.lora_enabled = enabled

    def _set_layer_lora_enabled(self, layer_idx: int, enabled: bool):
        for mod in self.layer_fp8_modules.get(layer_idx, ()):
            mod.lora_enabled = enabled

    def trainable_parameters(self):
        return [p for p in self.parameters() if p.requires_grad]

    def trainable_state_dict(self) -> dict[str, torch.Tensor]:
        return {k: v.detach().cpu() for k, v in self.state_dict().items() if self.get_parameter_or_none(k)}

    def get_parameter_or_none(self, name: str) -> bool:
        try:
            p = self.get_parameter(name)
            return p.requires_grad
        except AttributeError:
            return False

    def load_loopus_checkpoint(self, path: str):
        ckpt = torch.load(path, map_location="cpu", weights_only=True)
        missing, unexpected = self.load_state_dict(ckpt["state_dict"], strict=False)
        assert not unexpected, f"Unexpected keys in LoopUS ckpt: {unexpected}"
        print(f"[LoopUS] Loaded {len(ckpt['state_dict'])} trainable tensors from {path}")

    def save_loopus_checkpoint(self, path: str, meta: Optional[dict] = None):
        sd = {k: v.detach().cpu() for k, v in self.named_parameters() if v.requires_grad}
        torch.save({"config": asdict(self.cfg), "state_dict": sd, "meta": meta or {}}, path)

    def _prepare_inputs(self, input_ids: torch.Tensor, attention_mask: Optional[torch.Tensor] = None, past_key_values=None):
        text_model = self.base.model
        inputs_embeds = text_model.embed_tokens(input_ids)
        past_seen = past_key_values.get_seq_length() if past_key_values is not None else 0
        position_ids = torch.arange(inputs_embeds.shape[1], device=inputs_embeds.device) + past_seen
        position_ids = position_ids.view(1, 1, -1).expand(4, inputs_embeds.shape[0], -1)
        text_position_ids = position_ids[0]
        rope_position_ids = position_ids[1:]
        mask_kwargs = {
            "config": text_model.config,
            "inputs_embeds": inputs_embeds,
            "attention_mask": attention_mask,
            "past_key_values": past_key_values,
            "position_ids": text_position_ids,
        }
        causal_mask_mapping = {
            "full_attention": create_causal_mask(**mask_kwargs),
            "linear_attention": create_recurrent_attention_mask(**mask_kwargs),
        }
        position_embeddings = text_model.rotary_emb(inputs_embeds, rope_position_ids)
        return inputs_embeds, position_embeddings, causal_mask_mapping, text_position_ids

    def _run_layer(self, layer_idx: int, h: torch.Tensor, position_embeddings, causal_mask_mapping, text_position_ids, past_key_values=None, use_cache: bool = False, use_ckpt: bool = False, lora_enabled: bool = False):
        text_model = self.base.model
        layer = text_model.layers[layer_idx]
        attn_mask = causal_mask_mapping[text_model.config.layer_types[layer_idx]]
        if use_ckpt and h.requires_grad:
            def _fn(x):
                self._set_layer_lora_enabled(layer_idx, lora_enabled)
                return layer(
                    x,
                    position_embeddings=position_embeddings,
                    attention_mask=attn_mask,
                    position_ids=text_position_ids,
                    past_key_values=None,
                    use_cache=False,
                )
            return checkpoint(_fn, h, use_reentrant=False)
        self._set_layer_lora_enabled(layer_idx, lora_enabled)
        return layer(
            h,
            position_embeddings=position_embeddings,
            attention_mask=attn_mask,
            position_ids=text_position_ids,
            past_key_values=past_key_values,
            use_cache=use_cache,
        )

    def _run_core(self, h: torch.Tensor, position_embeddings, causal_mask_mapping, text_position_ids, past_key_values=None, use_cache: bool = False, use_ckpt: bool = False, lora_enabled: bool = False):
        for i in range(self.cfg.loop_start, self.cfg.loop_end + 1):
            h = self._run_layer(
                i, h, position_embeddings, causal_mask_mapping, text_position_ids,
                past_key_values=past_key_values, use_cache=use_cache, use_ckpt=use_ckpt,
                lora_enabled=lora_enabled,
            )
        return h

    def _run_decoder(self, h: torch.Tensor, position_embeddings, causal_mask_mapping, text_position_ids, past_key_values=None, use_cache: bool = False, use_ckpt: bool = False):
        for i in range(self.cfg.loop_end + 1, self.num_layers):
            h = self._run_layer(
                i, h, position_embeddings, causal_mask_mapping, text_position_ids,
                past_key_values=past_key_values, use_cache=use_cache, use_ckpt=use_ckpt,
            )
        return self.base.model.norm(h)

    def forward_train(
        self,
        input_ids: torch.Tensor,
        labels: torch.Tensor,
        num_loops: Optional[int] = None,
        compute_base_loss: bool = True,
        deep_supervision: bool = True,
    ) -> dict:
        """Memory-efficient LoopUS training step:
        - Encoder (L0..23) & Pass k=1 (L24..39) run under torch.no_grad() (zero saved activations!)
        - Passes k=2..K run with LoRA enabled + Selective Gates + per-layer checkpointing
        - Random Deep Supervision: supervises final step K (and intermediate steps if K>2)
        """
        K = num_loops if num_loops is not None else random.randint(2, self.cfg.train_max_loops)
        assert 2 <= K <= self.cfg.max_loops

        # 1. Frozen Encoder + Pass k=1 under no_grad
        self._set_core_lora_enabled(False)
        with torch.no_grad():
            h, pos_emb, masks, text_pos = self._prepare_inputs(input_ids)
            for i in range(self.cfg.loop_start):
                h = self._run_layer(i, h, pos_emb, masks, text_pos, use_ckpt=False)
            h0 = h  # encoder anchor [B, T, H]
            h1 = self._run_core(h0, pos_emb, masks, text_pos, use_ckpt=False)
            base_loss_val = None
            if compute_base_loss:
                dec1 = self._run_decoder(h1, pos_emb, masks, text_pos, use_ckpt=False)
                base_loss_val = chunked_causal_lm_loss(
                    dec1, self.base.lm_head.weight, labels,
                    chunk_size=self.cfg.ce_chunk_size, use_checkpoint=False,
                ).item()
                del dec1

        # 2. Trainable Loop passes k = 2 .. K
        h_prev = h1.detach()
        h0_det = h0.detach()
        losses = []
        gate_stats = {}
        for k in range(2, K + 1):
            g_in = self.in_gate(h0_det, h_prev)
            step_e = self.step_embed.weight[k - 1].to(h0_det.dtype).view(1, 1, -1)
            h_in = h0_det + g_in * (h_prev - h0_det) + step_e
            u_k = self._run_core(h_in, pos_emb, masks, text_pos, use_ckpt=True, lora_enabled=True)
            g_out = self.out_gate(h_prev, u_k)
            h_k = h_prev + g_out * (u_k - h_prev)
            if k == K:
                gate_stats["g_in_mean"] = float(g_in.detach().mean().item())
                gate_stats["g_out_mean"] = float(g_out.detach().mean().item())
            # Supervise final step K, and with deep_supervision supervise intermediate k too
            if k == K or (deep_supervision and k < K):
                dec_k = self._run_decoder(h_k, pos_emb, masks, text_pos, use_ckpt=True)
                loss_k = chunked_causal_lm_loss(
                    dec_k, self.base.lm_head.weight, labels,
                    chunk_size=self.cfg.ce_chunk_size, use_checkpoint=True,
                )
                losses.append((k, loss_k))
            h_prev = h_k

        # Weight final step higher (or equal average across supervised depths)
        if len(losses) == 1:
            total_loss = losses[0][1]
        else:
            # 0.7 weight on final step K, 0.3 split on intermediate steps
            inter = sum(l for _, l in losses[:-1]) / (len(losses) - 1)
            total_loss = 0.7 * losses[-1][1] + 0.3 * inter

        return {
            "loss": total_loss,
            "K": K,
            "base_loss": base_loss_val,
            "step_losses": {k: float(l.detach().item()) for k, l in losses},
            **gate_stats,
        }

    def forward_train_v2_sft(
        self,
        input_ids: torch.Tensor,
        labels: torch.Tensor,
        num_loops: int = 3,
        hard_frac: float = 0.25,
        hard_boost: float = 3.0,
        margin: float = 0.03,
        margin_coef: float = 0.5,
        kl_coef: float = 0.10,
        kl_sample_tokens: int = 256,
    ) -> dict:
        """Upgrade 1: Shared-LoRA LoopUS SFT with Hard-Token Focus + Progressive Depth Margin + Base KL Anchor.

        - Encoder (L0..23) runs under no_grad()
        - Base reference pass (lora=OFF, no_grad) anchors K=1 via KL to prevent style drift/forgetting
        - K=1, 2, ..., num_loops ALL share Core LoRA so K1->K2->K3 measures genuine recurrent depth
        - Top-25% hardest tokens get 4x weight on k>=2 + explicit ReLU(l_k - sg(l_{k-1}) + margin)
        """
        assert self.cfg.share_lora_k1, "forward_train_v2_sft requires share_lora_k1=True"
        assert 2 <= num_loops <= self.cfg.max_loops

        # 1. Frozen Encoder + Frozen Base Reference under no_grad
        with torch.no_grad():
            h, pos_emb, masks, text_pos = self._prepare_inputs(input_ids)
            for i in range(self.cfg.loop_start):
                h = self._run_layer(i, h, pos_emb, masks, text_pos, lora_enabled=False)
            h0 = h
            h_ref = self._run_core(h0, pos_emb, masks, text_pos, lora_enabled=False)
            dec_ref = self._run_decoder(h_ref, pos_emb, masks, text_pos)

            shift_labels = labels[:, 1:].reshape(-1)
            valid_idx = torch.nonzero(shift_labels != -100, as_tuple=False).squeeze(-1)
            n_valid = valid_idx.numel()
            # Sample subset of valid positions for cheap, exact KL anchor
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
        h1 = self._run_core(h0_det + step_e0, pos_emb, masks, text_pos, use_ckpt=True, lora_enabled=True)
        dec1 = self._run_decoder(h1, pos_emb, masks, text_pos, use_ckpt=True)
        loss_k1, per_tok_1 = chunked_token_losses_and_objective(
            dec1, self.base.lm_head.weight, labels,
            chunk_size=self.cfg.ce_chunk_size, use_checkpoint=True, return_per_tok=True,
        )
        # Base-anchor KL(p_ref || p_k1) on sampled valid tokens
        k1_h_kl = dec1[:, :-1, :].reshape(-1, self.hidden_size)[kl_pos]
        k1_logp_kl = F.log_softmax(F.linear(k1_h_kl, self.base.lm_head.weight).float(), dim=-1)
        kl_loss = (ref_p_kl * (ref_logp_kl - k1_logp_kl)).sum(dim=-1).mean()
        del dec1, k1_h_kl, k1_logp_kl

        # Hard-token weights from detached K=1 per-token loss (Top hard_frac gets 1 + hard_boost weight)
        with torch.no_grad():
            if per_tok_1.numel() > 0:
                q_thresh = torch.quantile(per_tok_1, 1.0 - hard_frac)
                w_hard = 1.0 + hard_boost * (per_tok_1 >= q_thresh).float()
                w_hard = w_hard / w_hard.mean().clamp_min(1e-6)
            else:
                w_hard = None

        # 3. Passes k=2..num_loops with Hard-Token Weighted CE + Monotonic Depth Margin
        h_prev = h1
        prev_tok_loss = per_tok_1.detach()
        step_losses = {1: float(loss_k1.detach().item())}
        loop_loss_terms = []
        g_in_m = g_out_m = 0.0

        for k in range(2, num_loops + 1):
            g_in = self.in_gate(h0_det, h_prev)
            step_e = self.step_embed.weight[k - 1].to(h0_det.dtype).view(1, 1, -1)
            h_in = h0_det + g_in * (h_prev - h0_det) + step_e
            u_k = self._run_core(h_in, pos_emb, masks, text_pos, use_ckpt=True, lora_enabled=True)
            g_out = self.out_gate(h_prev, u_k)
            h_k = h_prev + g_out * (u_k - h_prev)
            dec_k = self._run_decoder(h_k, pos_emb, masks, text_pos, use_ckpt=True)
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

        # Combine: anchored K=1 + progressively heavier weight on deeper loops K=2, K=3
        if len(loop_loss_terms) == 1:
            loop_obj = loop_loss_terms[0][1]
        else:
            # 0.35 on intermediate steps, 0.65 on final step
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

    def forward_train_v2_rlvr(
        self,
        input_ids: torch.Tensor,
        opt_token_ids: torch.Tensor,
        gold_opt_idx: int,
        num_loops: int = 3,
        kl_coef: float = 0.05,
        prog_coef: float = 0.40,
        rank_coef: float = 0.30,
    ) -> dict:
        """Upgrade 2: Exact Analytical Rao-Blackwellized GRPO + Verifiable Rank/Depth-Margin RLVR.

        Operates over the exact verifiable option policy p_k(a | x) at the final decision token,
        yielding zero-variance exact policy gradients + hard-question focusing (weighting by 1 - p_ref(gold))
        + progressive cross-loop margin (m_3 > m_2 > m_1) + full-vocab KL anchor to base model.
        """
        assert 2 <= num_loops <= self.cfg.max_loops
        # 1. Frozen Encoder + Frozen Base reference policy under no_grad
        with torch.no_grad():
            h, pos_emb, masks, text_pos = self._prepare_inputs(input_ids)
            for i in range(self.cfg.loop_start):
                h = self._run_layer(i, h, pos_emb, masks, text_pos, lora_enabled=False)
            h0 = h
            h_ref = self._run_core(h0, pos_emb, masks, text_pos, lora_enabled=False)
            dec_ref = self._run_decoder(h_ref, pos_emb, masks, text_pos)
            ref_full_logits = F.linear(dec_ref[:, -1, :], self.base.lm_head.weight).float()
            ref_full_logp = F.log_softmax(ref_full_logits, dim=-1)
            ref_full_p = ref_full_logp.exp()
            ref_opt_logits = ref_full_logits[0, opt_token_ids]
            ref_opt_p = torch.softmax(ref_opt_logits, dim=-1)
            p_ref_gold = float(ref_opt_p[gold_opt_idx].item())
            ref_correct = int(ref_opt_logits.argmax().item() == gold_opt_idx)
            del h_ref, dec_ref, ref_full_logits

        h0_det = h0.detach()
        # Focus RL updates strongly on questions where the base model fails or is uncertain
        hard_weight = 0.25 + 1.5 * (1.0 - p_ref_gold)

        # Build exact binary reward vector over valid options [M]
        n_opts = opt_token_ids.shape[0]
        rewards = torch.zeros(n_opts, device=input_ids.device, dtype=torch.float32)
        rewards[gold_opt_idx] = 1.0
        non_gold_mask = torch.ones(n_opts, device=input_ids.device, dtype=torch.bool)
        non_gold_mask[gold_opt_idx] = False

        # 2. Run K=1..num_loops with shared LoRA (or K1 frozen if share_lora_k1=False)
        k1_lora = self.cfg.share_lora_k1
        if k1_lora:
            step_e0 = self.step_embed.weight[0].to(h0_det.dtype).view(1, 1, -1)
            h1 = self._run_core(h0_det + step_e0, pos_emb, masks, text_pos, use_ckpt=True, lora_enabled=True)
            dec1 = self._run_decoder(h1, pos_emb, masks, text_pos, use_ckpt=True)
        else:
            with torch.no_grad():
                h1 = self._run_core(h0_det, pos_emb, masks, text_pos, lora_enabled=False)
                dec1 = self._run_decoder(h1, pos_emb, masks, text_pos)

        full_l1 = F.linear(dec1[:, -1, :], self.base.lm_head.weight).float()
        opt_l1 = full_l1[0, opt_token_ids]
        margin_1 = opt_l1[gold_opt_idx] - opt_l1[non_gold_mask].max()
        k1_correct = int(opt_l1.argmax().item() == gold_opt_idx)
        del dec1

        total_rl_loss = opt_l1.new_zeros(())
        if k1_lora:
            # Anchor K=1 mildly to reference + light verifiable signal
            full_logp1 = F.log_softmax(full_l1, dim=-1)
            kl1 = (ref_full_p * (ref_full_logp - full_logp1)).sum(dim=-1).mean()
            ce1 = -F.log_softmax(opt_l1, dim=-1)[gold_opt_idx]
            total_rl_loss = total_rl_loss + 0.15 * hard_weight * ce1 + kl_coef * kl1

        h_prev = h1 if k1_lora else h1.detach()
        prev_margin = margin_1.detach()
        step_acc = {1: k1_correct}
        step_p_gold = {1: float(torch.softmax(opt_l1.detach(), dim=-1)[gold_opt_idx].item())}
        g_in_m = g_out_m = 0.0

        for k in range(2, num_loops + 1):
            g_in = self.in_gate(h0_det, h_prev)
            step_e = self.step_embed.weight[k - 1].to(h0_det.dtype).view(1, 1, -1)
            h_in = h0_det + g_in * (h_prev - h0_det) + step_e
            u_k = self._run_core(h_in, pos_emb, masks, text_pos, use_ckpt=True, lora_enabled=True)
            g_out = self.out_gate(h_prev, u_k)
            h_k = h_prev + g_out * (u_k - h_prev)
            dec_k = self._run_decoder(h_k, pos_emb, masks, text_pos, use_ckpt=True)

            full_lk = F.linear(dec_k[:, -1, :], self.base.lm_head.weight).float()
            full_logpk = F.log_softmax(full_lk, dim=-1)
            opt_lk = full_lk[0, opt_token_ids]
            opt_logpk = F.log_softmax(opt_lk, dim=-1)
            opt_pk = opt_logpk.exp()
            del dec_k

            # Exact Analytical Rao-Blackwellized GRPO loss over all M options
            p_gold_det = opt_pk[gold_opt_idx].detach()
            std_r = torch.sqrt(p_gold_det * (1.0 - p_gold_det) + 0.05)
            adv = (rewards - p_gold_det) / std_r
            grpo_loss = -(opt_pk.detach() * adv * opt_logpk).sum()

            # Smooth CE + Pairwise Rank Margin (pushes gold above strongest distractor!)
            ce_k = -opt_logpk[gold_opt_idx]
            margin_k = opt_lk[gold_opt_idx] - opt_lk[non_gold_mask].max()
            rank_loss = F.softplus(1.0 - margin_k)

            # Progressive cross-loop margin: forces K=2 > K=1 and K=3 > K=2!
            prog_loss = F.relu(prev_margin - margin_k + 0.25)

            # Full-vocab KL anchor to base model (prevents format/distribution collapse!)
            kl_k = (ref_full_p * (ref_full_logp - full_logpk)).sum(dim=-1).mean()

            step_w = 0.65 if k == num_loops else 0.35
            total_rl_loss = total_rl_loss + step_w * (
                hard_weight * (grpo_loss + 0.5 * ce_k + rank_coef * rank_loss)
                + prog_coef * prog_loss
                + kl_coef * kl_k
            )

            step_acc[k] = int(opt_lk.detach().argmax().item() == gold_opt_idx)
            step_p_gold[k] = float(p_gold_det.item())
            prev_margin = margin_k.detach()
            h_prev = h_k
            if k == num_loops:
                g_in_m = float(g_in.detach().mean().item())
                g_out_m = float(g_out.detach().mean().item())

        return {
            "loss": total_rl_loss,
            "ref_correct": ref_correct,
            "step_acc": step_acc,
            "step_p_gold": step_p_gold,
            "g_in_mean": g_in_m,
            "g_out_mean": g_out_m,
        }

    def forward_train_v3_sft(
        self,
        input_ids: torch.Tensor,
        labels: torch.Tensor,
        num_loops: int = 3,
        kl_coef: float = 0.08,
        margin_coef: float = 0.40,
        margin: float = 0.025,
        hard_frac: float = 0.20,
        hard_boost: float = 4.0,
        chunk_size: int = 512,
        uniform_kl: bool = False,
    ) -> dict:
        """V3 Stage 1 SFT: Strictly Frozen K=1 + Difficulty-Inverse Full-Sequence Base-KL
        + Top-20% Hard-Token Focus + Progressive Cross-Loop Margin (supports up to 16k seq).
        """
        assert 2 <= num_loops <= self.cfg.max_loops
        assert not self.cfg.share_lora_k1, "V3 requires share_lora_k1=False (Frozen Base K=1 moat)"

        # 1. Frozen Encoder + Frozen Base K=1 under no_grad
        with torch.no_grad():
            h, pos_emb, masks, text_pos = self._prepare_inputs(input_ids)
            for i in range(self.cfg.loop_start):
                h = self._run_layer(i, h, pos_emb, masks, text_pos, lora_enabled=False)
            h0 = h
            h1 = self._run_core(h0, pos_emb, masks, text_pos, lora_enabled=False)
            dec1 = self._run_decoder(h1, pos_emb, masks, text_pos)

            # Compute per-token base NLL in chunks to derive hardness & adaptive weights
            shift_hb = dec1[:, :-1, :].reshape(-1, dec1.shape[-1])
            shift_lbl = labels[:, 1:].reshape(-1)
            valid_mask = shift_lbl != -100
            valid_hb = shift_hb[valid_mask]
            valid_lbl = shift_lbl[valid_mask]
            n_valid = int(valid_lbl.shape[0])
            base_tok_losses = []
            for s in range(0, n_valid, chunk_size):
                e = min(s + chunk_size, n_valid)
                lg = F.linear(valid_hb[s:e], self.base.lm_head.weight).float()
                base_tok_losses.append(F.cross_entropy(lg, valid_lbl[s:e], reduction="none"))
            tok_l1 = torch.cat(base_tok_losses, dim=0) if base_tok_losses else dec1.new_zeros((0,), dtype=torch.float32)
            base_nll = float(tok_l1.mean().item()) if n_valid > 0 else 0.0

            # KL weights: uniform strong KL prevents off-policy/telegraphic drift on high-NLL tokens!
            if uniform_kl:
                kl_weights = torch.full_like(tok_l1, kl_coef)
            else:
                hardness = (tok_l1 / 2.0).clamp(0.0, 1.0)
                kl_weights = kl_coef * (1.5 - 1.2 * hardness)

            # Hard-token CE weights: Top-20% get hard_boost (4x), mid-30% get 1.0x, easy 50% get 0.25x
            ce_weights = torch.full_like(tok_l1, 0.25)
            if n_valid > 0:
                q_hi = torch.quantile(tok_l1, 1.0 - hard_frac)
                q_mid = torch.quantile(tok_l1, 0.50)
                ce_weights = torch.where(tok_l1 >= q_mid, torch.ones_like(ce_weights), ce_weights)
                ce_weights = torch.where(tok_l1 >= q_hi, torch.full_like(ce_weights, hard_boost), ce_weights)
                ce_weights = ce_weights / ce_weights.mean().clamp(min=1e-6)

        h0_det = h0.detach()
        h_prev = h1.detach()
        prev_tok_l = tok_l1.detach()
        step_losses = {1: base_nll}
        loop_loss_terms = []
        kl_vals = []
        g_in_m = g_out_m = 0.0

        for k in range(2, num_loops + 1):
            g_in = self.in_gate(h0_det, h_prev)
            step_e = self.step_embed.weight[k - 1].to(h0_det.dtype).view(1, 1, -1)
            h_in = h0_det + g_in * (h_prev - h0_det) + step_e
            u_k = self._run_core(h_in, pos_emb, masks, text_pos, use_ckpt=True, lora_enabled=True)
            g_out = self.out_gate(h_prev, u_k)
            h_k = h_prev + g_out * (u_k - h_prev)
            dec_k = self._run_decoder(h_k, pos_emb, masks, text_pos, use_ckpt=True)

            loss_k, kl_k, tok_lk = chunked_v3_sft_objective(
                dec_k,
                dec1,
                self.base.lm_head.weight,
                labels,
                ce_weights=ce_weights,
                kl_weights=kl_weights,
                prev_per_tok_loss=prev_tok_l,
                margin=margin,
                margin_coef=margin_coef,
                chunk_size=chunk_size,
                use_checkpoint=True,
                return_per_tok=True,
            )
            step_losses[k] = float(tok_lk.mean().item()) if tok_lk.numel() > 0 else 0.0
            kl_vals.append(kl_k)
            loop_loss_terms.append(loss_k)
            prev_tok_l = tok_lk.detach()
            h_prev = h_k
            if k == num_loops:
                g_in_m = float(g_in.detach().mean().item())
                g_out_m = float(g_out.detach().mean().item())
            del dec_k

        if len(loop_loss_terms) == 1:
            total_loss = loop_loss_terms[0]
        else:
            inter = sum(loop_loss_terms[:-1]) / (len(loop_loss_terms) - 1)
            total_loss = 0.65 * loop_loss_terms[-1] + 0.35 * inter

        return {
            "loss": total_loss,
            "kl_loss": sum(kl_vals) / max(len(kl_vals), 1),
            "step_losses": step_losses,
            "g_in_mean": g_in_m,
            "g_out_mean": g_out_m,
        }

    def forward_train_v3_seq_grpo(
        self,
        input_ids: torch.Tensor,
        labels: torch.Tensor,
        advantage: float,
        num_loops: int = 3,
        kl_coef: float = 0.03,
        clip_eps: float = 0.2,
        old_logps: Optional[torch.Tensor] = None,
        chunk_size: int = 512,
    ) -> dict:
        """V3 Stage 2: Sequence-Level Verifiable GRPO over full CoT/Code/Agentic rollouts
        with Frozen Base K=1 and exact full-sequence token-level Base-KL anchoring.
        """
        assert 2 <= num_loops <= self.cfg.max_loops
        with torch.no_grad():
            h, pos_emb, masks, text_pos = self._prepare_inputs(input_ids)
            for i in range(self.cfg.loop_start):
                h = self._run_layer(i, h, pos_emb, masks, text_pos, lora_enabled=False)
            h0 = h
            h1 = self._run_core(h0, pos_emb, masks, text_pos, lora_enabled=False)
            dec1 = self._run_decoder(h1, pos_emb, masks, text_pos)

        h0_det = h0.detach()
        h_prev = h1.detach()
        g_in_m = g_out_m = 0.0
        for k in range(2, num_loops + 1):
            g_in = self.in_gate(h0_det, h_prev)
            step_e = self.step_embed.weight[k - 1].to(h0_det.dtype).view(1, 1, -1)
            h_in = h0_det + g_in * (h_prev - h0_det) + step_e
            u_k = self._run_core(h_in, pos_emb, masks, text_pos, use_ckpt=True, lora_enabled=True)
            g_out = self.out_gate(h_prev, u_k)
            h_prev = h_prev + g_out * (u_k - h_prev)
            if k == num_loops:
                g_in_m = float(g_in.detach().mean().item())
                g_out_m = float(g_out.detach().mean().item())

        dec_k = self._run_decoder(h_prev, pos_emb, masks, text_pos, use_ckpt=True)

        shift_h = dec_k[:, :-1, :].reshape(-1, dec_k.shape[-1])
        shift_hb = dec1[:, :-1, :].reshape(-1, dec1.shape[-1])
        shift_lbl = labels[:, 1:].reshape(-1)
        valid_mask = shift_lbl != -100
        n_valid = int(valid_mask.sum().item())
        if n_valid == 0:
            return {"loss": dec_k.sum() * 0.0, "kl": 0.0, "n_tok": 0, "g_in_mean": g_in_m, "g_out_mean": g_out_m}

        valid_h = shift_h[valid_mask]
        valid_hb = shift_hb[valid_mask].detach()
        valid_lbl = shift_lbl[valid_mask]
        total_loss = valid_h.new_zeros((), dtype=torch.float32)
        total_kl = 0.0

        for s in range(0, n_valid, chunk_size):
            e = min(s + chunk_size, n_valid)
            olp = old_logps[s:e] if old_logps is not None else None
            lc, klc = checkpoint(
                _chunked_v3_grpo_block,
                valid_h[s:e], valid_hb[s:e], self.base.lm_head.weight, valid_lbl[s:e],
                olp, float(advantage), float(kl_coef), float(clip_eps),
                use_reentrant=False,
            )
            total_loss = total_loss + lc
            total_kl += float(klc.item())

        return {
            "loss": total_loss / float(n_valid),
            "kl": total_kl / float(n_valid),
            "n_tok": n_valid,
            "g_in_mean": g_in_m,
            "g_out_mean": g_out_m,
        }

    @torch.no_grad()
    def forward_eval_all_k(
        self, input_ids: torch.Tensor, max_k: int = 4, include_base_ref: bool = False
    ) -> dict:
        """Fast single-pass evaluation returning last-token logits [B, V] for every k in 1..max_k.
        When share_lora_k1=True and include_base_ref=True, also returns key 0 = untouched base K=1.
        """
        assert 1 <= max_k <= self.cfg.max_loops
        h, pos_emb, masks, text_pos = self._prepare_inputs(input_ids)
        for i in range(self.cfg.loop_start):
            h = self._run_layer(i, h, pos_emb, masks, text_pos, lora_enabled=False)
        h0 = h

        logits_by_k = {}
        if include_base_ref and self.cfg.share_lora_k1:
            h_ref = self._run_core(h0, pos_emb, masks, text_pos, lora_enabled=False)
            dec_ref = self._run_decoder(h_ref, pos_emb, masks, text_pos)
            logits_by_k[0] = F.linear(dec_ref[:, -1, :], self.base.lm_head.weight).float()
            del h_ref, dec_ref

        if self.cfg.share_lora_k1:
            step_e0 = self.step_embed.weight[0].to(h0.dtype).view(1, 1, -1)
            h_prev = self._run_core(h0 + step_e0, pos_emb, masks, text_pos, lora_enabled=True)
        else:
            h_prev = self._run_core(h0, pos_emb, masks, text_pos, lora_enabled=False)

        dec1 = self._run_decoder(h_prev, pos_emb, masks, text_pos)
        logits_by_k[1] = F.linear(dec1[:, -1, :], self.base.lm_head.weight).float()
        del dec1

        if max_k >= 2:
            for k in range(2, max_k + 1):
                g_in = self.in_gate(h0, h_prev)
                step_e = self.step_embed.weight[k - 1].to(h0.dtype).view(1, 1, -1)
                h_in = h0 + g_in * (h_prev - h0) + step_e
                u_k = self._run_core(h_in, pos_emb, masks, text_pos, lora_enabled=True)
                g_out = self.out_gate(h_prev, u_k)
                h_prev = h_prev + g_out * (u_k - h_prev)
                dec_k = self._run_decoder(h_prev, pos_emb, masks, text_pos)
                logits_by_k[k] = F.linear(dec_k[:, -1, :], self.base.lm_head.weight).float()
                del dec_k
        return logits_by_k

    @torch.no_grad()
    def generate_greedy(
        self,
        input_ids: torch.Tensor,
        num_loops: int = 1,
        max_new_tokens: int = 128,
        eos_token_ids: tuple[int, ...] = (248044, 248046),
        loopcd_omega: float = 0.0,
    ) -> torch.Tensor:
        """Autoregressive greedy decode with per-pass DynamicCache for exact K-loop & optional LoopCD."""
        assert 1 <= num_loops <= self.cfg.max_loops
        text_cfg = self.base.config
        # Separate caches: base_cache handles Encoder + Pass 1 Core + Decoder;
        # loop_caches[p] (for p=2..K) handle per-pass Core KV/GDN states!
        base_cache = DynamicCache(config=text_cfg)
        loop_caches = {p: DynamicCache(config=text_cfg) for p in range(2, num_loops + 1)}
        # If LoopCD is active (omega > 0 and num_loops >= 2), also maintain a decoder cache for K=1
        dec1_cache = DynamicCache(config=text_cfg) if (loopcd_omega > 0.0 and num_loops >= 2) else None

        cur_ids = input_ids
        generated = []
        for _ in range(max_new_tokens):
            self._set_core_lora_enabled(False)
            h, pos_emb, masks, text_pos = self._prepare_inputs(cur_ids, past_key_values=base_cache)
            for i in range(self.cfg.loop_start):
                h = self._run_layer(
                    i, h, pos_emb, masks, text_pos, past_key_values=base_cache, use_cache=True
                )
            h0 = h
            if self.cfg.share_lora_k1:
                step_e0 = self.step_embed.weight[0].to(h0.dtype).view(1, 1, -1)
                h_prev = self._run_core(
                    h0 + step_e0, pos_emb, masks, text_pos,
                    past_key_values=base_cache, use_cache=True, lora_enabled=True,
                )
            else:
                h_prev = self._run_core(
                    h0, pos_emb, masks, text_pos,
                    past_key_values=base_cache, use_cache=True, lora_enabled=False,
                )
            logits_1 = None
            if dec1_cache is not None:
                dec1 = self._run_decoder(
                    h_prev, pos_emb, masks, text_pos, past_key_values=dec1_cache, use_cache=True
                )
                logits_1 = F.linear(dec1[:, -1, :], self.base.lm_head.weight).float()

            if num_loops >= 2:
                for k in range(2, num_loops + 1):
                    g_in = self.in_gate(h0, h_prev)
                    step_e = self.step_embed.weight[k - 1].to(h0.dtype).view(1, 1, -1)
                    h_in = h0 + g_in * (h_prev - h0) + step_e
                    u_k = self._run_core(
                        h_in, pos_emb, masks, text_pos,
                        past_key_values=loop_caches[k], use_cache=True, lora_enabled=True,
                    )
                    g_out = self.out_gate(h_prev, u_k)
                    h_prev = h_prev + g_out * (u_k - h_prev)

            dec = self._run_decoder(
                h_prev, pos_emb, masks, text_pos, past_key_values=base_cache, use_cache=True
            )
            logits = F.linear(dec[:, -1, :], self.base.lm_head.weight).float()
            if logits_1 is not None:
                logits = logits + loopcd_omega * (logits - logits_1)
            next_tok = logits.argmax(dim=-1, keepdim=True)
            generated.append(next_tok)
            if next_tok.item() in eos_token_ids:
                break
            cur_ids = next_tok
        return torch.cat(generated, dim=-1) if generated else input_ids.new_empty((input_ids.shape[0], 0))
