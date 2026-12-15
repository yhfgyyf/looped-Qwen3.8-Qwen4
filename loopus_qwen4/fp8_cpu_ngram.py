"""Memory-efficient loader for Qwen4-35B-A3B-FP8 (Qwen4Exp architecture) on a single 96 GB GPU.

Key design:
  - 20.48 GB N-gram / PLE embedding table (`layers.1.ple.ple_embedding.ngram_embedding`, 128 FP8 shards)
    stays 100% resident in host CPU RAM as uint8 (float8_e4m3fn view); lookup gathers ONLY the tiny
    `[B, T, 16, 128]` slice on CPU and transfers ~8 MB to GPU -> BF16 * weight_scale.
  - 32.22 GB routed MoE experts (40 layers x 256 experts x {gate_proj, up_proj, down_proj}) stay
    compressed in native 128x128 blockwise FP8 on GPU and dequantize on-the-fly during forward/backward.
  - Non-expert text projections (GDN, QSA, shared_expert, hyper_connection, embed_tokens, lm_head)
    are native BF16 (~5.65 GB).
  - Total GPU weight footprint: ~37.9 GB (leaving ~58 GB free VRAM on a 96 GB GPU).
"""
import glob
import json
import os
import re
import time
from typing import Optional

import torch
import torch.nn as nn
import torch.nn.functional as F
from safetensors import safe_open
from transformers.models.qwen4_exp.configuration_qwen4_exp import Qwen4ExpTextConfig
from transformers.models.qwen4_exp.modeling_qwen4_exp import Qwen4ExpForCausalLM


def _dequant_fp8_3d_block128(w_fp8: torch.Tensor, scale_inv: torch.Tensor, dtype: torch.dtype) -> torch.Tensor:
    """Dequantize [E, Out, In] FP8 tensor with [E, Out//128, In//128] FP32 block scales to `dtype`."""
    E, O, I = w_fp8.shape
    bo, bi = O // 128, I // 128
    w = w_fp8.to(dtype).view(E, bo, 128, bi, 128)
    s = scale_inv.to(dtype).view(E, bo, 1, bi, 1)
    return (w * s).reshape(E, O, I)


def _dequant_fp8_2d_block128(w_fp8: torch.Tensor, scale_inv: torch.Tensor, dtype: torch.dtype) -> torch.Tensor:
    """Dequantize [Out, In] FP8 tensor with [Out//128, In//128] FP32 block scales to `dtype`."""
    O, I = w_fp8.shape
    bo, bi = O // 128, I // 128
    w = w_fp8.to(dtype).view(bo, 128, bi, 128)
    s = scale_inv.to(dtype).view(bo, 1, bi, 1)
    return (w * s).reshape(O, I)


class CPUFP8NGramEmbedding(nn.Module):
    """Host-CPU-resident FP8 N-gram embedding table (20.48 GB in CPU RAM, 0 MB in GPU VRAM)."""

    def __init__(self, num_embeddings: int, embedding_dim: int, device: str = "cuda"):
        super().__init__()
        self.num_embeddings = num_embeddings
        self.embedding_dim = embedding_dim
        self.target_device = device
        # Store as uint8 in CPU RAM (exact bit-view of float8_e4m3fn) for ultra-fast C++ index gather
        self.register_buffer(
            "weight_u8",
            torch.empty((num_embeddings, embedding_dim), dtype=torch.uint8, device="cpu"),
            persistent=False,
        )
        self.register_buffer(
            "weight_scale",
            torch.ones(1, dtype=torch.bfloat16, device=device),
            persistent=False,
        )

    @property
    def weight(self):
        # Satisfies Qwen4ExpTextNGramEmbedding's `.weight.device` check cleanly (keeps gather on CPU)
        return self.weight_u8

    def forward(self, ngram_ids: torch.Tensor) -> torch.Tensor:
        orig_dev = ngram_ids.device
        ids_cpu = ngram_ids.to("cpu", non_blocking=False)
        gathered_u8 = self.weight_u8[ids_cpu]  # fast C++ CPU gather
        # Move compact uint8 slice (~8 MB for 4k seq) to GPU, view as fp8 -> bf16 * scale
        out_dev = self.weight_scale.device if orig_dev.type == "cpu" else orig_dev
        gathered_gpu = gathered_u8.to(out_dev, non_blocking=True)
        out = gathered_gpu.view(torch.float8_e4m3fn).to(torch.bfloat16) * self.weight_scale.to(out_dev)
        return out


class FP8MoEExperts(nn.Module):
    """Frozen 128x128 blockwise FP8 routed MoE experts with fast on-the-fly active-expert dequant."""

    def __init__(self, num_experts: int, hidden_dim: int, intermediate_dim: int, act_fn, device: str = "cuda"):
        super().__init__()
        self.num_experts = num_experts
        self.hidden_dim = hidden_dim
        self.intermediate_dim = intermediate_dim
        self.act_fn = act_fn

        self.register_buffer(
            "gate_up_w",
            torch.empty((num_experts, 2 * intermediate_dim, hidden_dim), dtype=torch.float8_e4m3fn, device=device),
            persistent=False,
        )
        self.register_buffer(
            "gate_up_s",
            torch.empty((num_experts, (2 * intermediate_dim) // 128, hidden_dim // 128), dtype=torch.float32, device=device),
            persistent=False,
        )
        self.register_buffer(
            "down_w",
            torch.empty((num_experts, hidden_dim, intermediate_dim), dtype=torch.float8_e4m3fn, device=device),
            persistent=False,
        )
        self.register_buffer(
            "down_s",
            torch.empty((num_experts, hidden_dim // 128, intermediate_dim // 128), dtype=torch.float32, device=device),
            persistent=False,
        )

    def forward(
        self,
        hidden_states: torch.Tensor,
        top_k_index: torch.Tensor,
        top_k_weights: torch.Tensor,
    ) -> torch.Tensor:
        dtype = hidden_states.dtype
        N, H = hidden_states.shape
        K = top_k_index.shape[1]

        # Sort token-expert assignments by expert_id so each active expert is a contiguous slice!
        flat_exp = top_k_index.reshape(-1)  # [N*K]
        flat_tok = torch.arange(N, device=hidden_states.device).unsqueeze(1).expand(N, K).reshape(-1)
        flat_w = top_k_weights.reshape(-1)

        order = torch.argsort(flat_exp, stable=True)
        sorted_exp = flat_exp[order]
        sorted_tok = flat_tok[order]
        sorted_w = flat_w[order]

        unique_exps, counts = torch.unique_consecutive(sorted_exp, return_counts=True)
        # Vectorized dequant of ONLY the hit experts in 2 fast GPU ops!
        gu_bf16 = _dequant_fp8_3d_block128(self.gate_up_w[unique_exps], self.gate_up_s[unique_exps], dtype)
        dn_bf16 = _dequant_fp8_3d_block128(self.down_w[unique_exps], self.down_s[unique_exps], dtype)

        gathered_x = hidden_states[sorted_tok]  # [N*K, H]
        counts_list = counts.tolist()
        x_splits = torch.split(gathered_x, counts_list, dim=0)
        outs = []
        for idx, xs in enumerate(x_splits):
            gu = F.linear(xs, gu_bf16[idx])
            gate, up = gu.chunk(2, dim=-1)
            h = self.act_fn(gate) * up
            outs.append(F.linear(h, dn_bf16[idx]))
        del gu_bf16, dn_bf16

        y_sorted = torch.cat(outs, dim=0).float() * sorted_w.unsqueeze(-1).float()
        final_hidden = torch.zeros(hidden_states.shape, dtype=torch.float32, device=hidden_states.device)
        final_hidden.index_add_(0, sorted_tok, y_sorted)
        return final_hidden.to(dtype)


def _fast_qsa_indexer_forward(self, hidden_states, position_embeddings, attention_mask, past_key_values=None):
    """Fully vectorized GPU replacement for Qwen4ExpTextQSAIndexer.forward (eliminates 4096-step Python loop!).

    Mathematically identical to the reference causal block-topk QSA indexer:
      - If kv_length <= token_budget (2048): every visible token is selected -> returns all-True / all-0 mask immediately!
      - If kv_length > token_budget: pools complete blocks of size compress_ratio=4, applies k_layernorm & RoPE
        at block-start positions, computes all query-to-block ReLU-sum scores in one batched matmul, selects
        causal top-k blocks (block_topk=512), expands back to token mask + current partial tail tokens.
    """
    import math
    from transformers.models.qwen4_exp.modeling_qwen4_exp import apply_rotary_pos_emb

    B, T, _ = hidden_states.shape
    kv_len = attention_mask.shape[-1]

    # Fast path: when full sequence fits inside token_budget (2048), ALL causal tokens are selected!
    if kv_len <= self.token_budget and past_key_values is None:
        if attention_mask.is_floating_point():
            return torch.zeros((B, 1, T, kv_len), dtype=attention_mask.dtype, device=hidden_states.device)
        return torch.ones((B, 1, T, kv_len), dtype=torch.bool, device=hidden_states.device)

    full_cos, full_sin = position_embeddings
    cur_cos, cur_sin = full_cos[:, -T:, :], full_sin[:, -T:, :]

    qk = self.index_qk_proj(hidden_states)
    q, token_k = torch.split(
        qk, [self.index_n_heads * self.index_head_dim, self.index_kv_heads * self.index_head_dim], dim=-1
    )
    q = self.q_layernorm(q.reshape(B, T, self.index_n_heads, self.index_head_dim))
    q = apply_rotary_pos_emb(q, cos=cur_cos, sin=cur_sin, unsqueeze_dim=2)  # [B, T, H_idx, D_idx]
    raw_keys = token_k.reshape(B, T, self.index_head_dim)
    if past_key_values is not None:
        raw_keys = past_key_values.update_indexer(raw_keys, self.layer_idx)

    cr = self.compress_ratio  # 4
    n_blocks = kv_len // cr
    # Pool every complete block of `cr` contiguous tokens: [B, n_blocks, D_idx]
    blk_keys = raw_keys[:, : n_blocks * cr, :].view(B, n_blocks, cr, self.index_head_dim).float().mean(dim=2).to(raw_keys.dtype)
    blk_keys = self.k_layernorm(blk_keys)
    start_pos = torch.arange(0, n_blocks * cr, cr, device=hidden_states.device)
    blk_keys = apply_rotary_pos_emb(
        blk_keys.unsqueeze(2),
        cos=full_cos.index_select(1, start_pos),
        sin=full_sin.index_select(1, start_pos),
        unsqueeze_dim=2,
    ).squeeze(2)  # [B, n_blocks, D_idx]

    # Batched ReLU-sum scores: q [B, T, H_idx, D] x blk_keys [B, n_blocks, D] -> [B, T, n_blocks]
    # Compute in chunks over T to keep memory tiny even at T=8192
    q_f = q.float()
    k_f = blk_keys.float()
    k_top = min(self.block_topk, n_blocks)
    # Causal block visibility: query at absolute pos p can see complete block b iff (b + 1) * cr - 1 <= p
    q_pos = torch.arange(kv_len - T, kv_len, device=hidden_states.device)  # [T]
    blk_end = (torch.arange(n_blocks, device=hidden_states.device) + 1) * cr - 1  # [n_blocks]

    sel_mask = torch.zeros((B, T, kv_len), dtype=torch.bool, device=hidden_states.device)
    chunk_q = 1024
    for qs in range(0, T, chunk_q):
        qe = min(qs + chunk_q, T)
        qc = q_f[:, qs:qe]  # [B, C, H_idx, D]
        # [B, C, H_idx, n_blocks]
        sc = torch.einsum("bchd,bnd->bchn", qc, k_f)
        sc = torch.relu(sc).sum(dim=2) * (self.index_head_dim ** -0.5)  # [B, C, n_blocks]
        causal_blk = blk_end.unsqueeze(0) <= q_pos[qs:qe].unsqueeze(1)  # [C, n_blocks]
        sc = sc.masked_fill(~causal_blk.unsqueeze(0), -1e9)
        top_b = sc.topk(k_top, dim=-1).indices  # [B, C, k_top]
        # Expand selected blocks to token mask: [B, C, n_blocks] -> repeat_interleave(cr)
        blk_sel = torch.zeros((B, qe - qs, n_blocks), dtype=torch.bool, device=hidden_states.device)
        blk_sel.scatter_(-1, top_b, True)
        blk_sel = blk_sel & causal_blk.unsqueeze(0)
        sel_mask[:, qs:qe, : n_blocks * cr] = blk_sel.repeat_interleave(cr, dim=-1)
        # Always include the current partial block tail tokens: from floor((p+1)/cr)*cr .. p
        p_c = q_pos[qs:qe]  # [C]
        tail_start = ((p_c + 1) // cr) * cr  # [C]
        tok_idx = torch.arange(kv_len, device=hidden_states.device).unsqueeze(0)  # [1, kv_len]
        tail_mask = (tok_idx >= tail_start.unsqueeze(1)) & (tok_idx <= p_c.unsqueeze(1))
        sel_mask[:, qs:qe, :] |= tail_mask.unsqueeze(0)

    sel_mask = sel_mask.unsqueeze(1)  # [B, 1, T, kv_len]
    if attention_mask.is_floating_point():
        min_dtype = torch.finfo(attention_mask.dtype).min
        return torch.where(sel_mask, attention_mask.new_zeros(()), min_dtype)
    return sel_mask


_EXPERT_RE = re.compile(
    r"^model\.language_model\.layers\.(\d+)\.mlp\.experts\.(\d+)\.(gate_proj|up_proj|down_proj)\.(weight|weight_scale_inv)$"
)
_PLE_SHARD_RE = re.compile(
    r"^model\.language_model\.layers\.(\d+)\.ple\.ple_embedding\.ngram_embedding\.shard_(\d+)\.weight$"
)


def load_qwen4_text_fp8_cpu_ngram(model_dir: str, device: str = "cuda", use_fast_kernels: Optional[bool] = None) -> Qwen4ExpForCausalLM:
    """Load Qwen4-35B-A3B-FP8 text backbone with CPU-resident N-gram table & GPU FP8 MoE experts."""
    t0 = time.time()
    raw_cfg = json.load(open(os.path.join(model_dir, "config.json"), encoding="utf-8"))
    tcfg = dict(raw_cfg["text_config"])
    tcfg["model_type"] = "qwen4_exp_text"
    cfg = Qwen4ExpTextConfig(**tcfg)
    cfg._attn_implementation = "sdpa"

    with torch.device("meta"):
        model = Qwen4ExpForCausalLM(cfg)

    # 1. Replace Layer 1 PLE ngram_embedding with CPU-resident FP8 table (20.48 GB in CPU RAM)
    ple_modules = {}
    for layer_idx, layer in enumerate(model.model.layers):
        if layer.ple is not None:
            old_emb = layer.ple.ple_embedding.ngram_embedding
            cpu_emb = CPUFP8NGramEmbedding(old_emb.num_embeddings, old_emb.embedding_dim, device=device)
            layer.ple.ple_embedding.ngram_embedding = cpu_emb
            ple_modules[layer_idx] = cpu_emb

    # 2. Replace all 40 layers' MoE experts with FP8MoEExperts on GPU (32.22 GB in FP8)
    #    and patch QSA indexer with vectorized GPU implementation!
    import types
    for layer in model.model.layers:
        old_exp = layer.mlp.experts
        layer.mlp.experts = FP8MoEExperts(
            num_experts=cfg.num_experts,
            hidden_dim=cfg.hidden_size,
            intermediate_dim=cfg.moe_intermediate_size,
            act_fn=old_exp.act_fn,
            device=device,
        )
        if hasattr(layer, "self_attn") and hasattr(layer.self_attn, "indexer"):
            layer.self_attn.indexer.forward = types.MethodType(_fast_qsa_indexer_forward, layer.self_attn.indexer)

    # 3. Materialize all remaining non-expert/non-ngram parameters & buffers on GPU (BF16 / int64)
    def _materialize_module(mod: nn.Module):
        for pname, p in list(mod._parameters.items()):
            if p is not None and p.device.type == "meta":
                dt = torch.bfloat16 if p.is_floating_point() else p.dtype
                mod._parameters[pname] = nn.Parameter(
                    torch.empty(p.shape, dtype=dt, device=device), requires_grad=False
                )
        for bname, b in list(mod._buffers.items()):
            if b is not None and b.device.type == "meta":
                mod._buffers[bname] = torch.empty(b.shape, dtype=b.dtype, device=device)
        for child in mod.children():
            if isinstance(child, (CPUFP8NGramEmbedding, FP8MoEExperts)):
                continue
            _materialize_module(child)

    _materialize_module(model)

    # Re-compute rotary_emb inv_freq (buffer initialized in __init__ on meta!)
    from transformers.models.qwen4_exp.modeling_qwen4_exp import Qwen4ExpTextRotaryEmbedding
    model.model.rotary_emb = Qwen4ExpTextRotaryEmbedding(config=cfg, device=device)

    # Build lookup dicts for direct loading
    params_map = dict(model.named_parameters())
    bufs_map = dict(model.named_buffers())
    num_ple_shards = int(tcfg.get("split_ngram_parts", 128))
    loaded_direct = set()
    n_experts_loaded = 0
    n_ple_shards_loaded = 0

    sf_files = sorted(glob.glob(os.path.join(model_dir, "model-*.safetensors")))
    assert sf_files, f"No safetensors shards found in {model_dir}"

    for sf in sf_files:
        with safe_open(sf, framework="pt", device="cpu") as f:
            for k in f.keys():
                if "visual" in k or k.startswith("mtp."):
                    continue

                # Case A: FP8 routed MoE expert weight or scale_inv
                m_exp = _EXPERT_RE.match(k)
                if m_exp:
                    lid, eid, proj, kind = int(m_exp.group(1)), int(m_exp.group(2)), m_exp.group(3), m_exp.group(4)
                    exp_mod: FP8MoEExperts = model.model.layers[lid].mlp.experts
                    ten = f.get_tensor(k).to(device, non_blocking=True)
                    inter = exp_mod.intermediate_dim
                    if proj == "gate_proj":
                        if kind == "weight":
                            exp_mod.gate_up_w[eid, :inter, :].copy_(ten)
                        else:
                            exp_mod.gate_up_s[eid, : inter // 128, :].copy_(ten)
                    elif proj == "up_proj":
                        if kind == "weight":
                            exp_mod.gate_up_w[eid, inter:, :].copy_(ten)
                        else:
                            exp_mod.gate_up_s[eid, inter // 128 :, :].copy_(ten)
                    else:  # down_proj
                        if kind == "weight":
                            exp_mod.down_w[eid].copy_(ten)
                        else:
                            exp_mod.down_s[eid].copy_(ten)
                    n_experts_loaded += 1
                    continue

                # Case B: CPU-resident FP8 PLE N-gram shard
                m_ple = _PLE_SHARD_RE.match(k)
                if m_ple:
                    lid, sid = int(m_ple.group(1)), int(m_ple.group(2))
                    cpu_emb = ple_modules[lid]
                    ten = f.get_tensor(k)  # stays on CPU!
                    shard_size = (cpu_emb.num_embeddings + num_ple_shards - 1) // num_ple_shards
                    s0 = sid * shard_size
                    s1 = s0 + ten.shape[0]
                    cpu_emb.weight_u8[s0:s1].copy_(ten.view(torch.uint8))
                    n_ple_shards_loaded += 1
                    continue

                # Case C: PLE N-gram weight_scale
                if k.endswith(".ple.ple_embedding.ngram_embedding.weight_scale"):
                    lid = int(k.split(".")[3])
                    ple_modules[lid].weight_scale.copy_(f.get_tensor(k).to(device=device, dtype=torch.bfloat16))
                    continue

                # Case D: Standard BF16 parameter or int64 buffer
                nk = k.replace("model.language_model.", "model.")
                if nk in params_map:
                    ten = f.get_tensor(k)
                    params_map[nk].data.copy_(ten.to(device=device, dtype=params_map[nk].dtype))
                    loaded_direct.add(nk)
                elif nk in bufs_map:
                    ten = f.get_tensor(k)
                    bufs_map[nk].copy_(ten.to(device=device, dtype=bufs_map[nk].dtype))
                    loaded_direct.add(nk)
                else:
                    raise KeyError(f"Unmapped text checkpoint key: {k} -> {nk}")

    # Verify ZERO missing standard parameters!
    expected_params = set(params_map.keys())
    missing = expected_params - loaded_direct
    assert not missing, f"Missing {len(missing)} parameters: {sorted(missing)[:10]}"
    assert n_ple_shards_loaded == num_ple_shards * len(ple_modules), (
        f"Expected {num_ple_shards * len(ple_modules)} PLE shards, got {n_ple_shards_loaded}"
    )

    for p in model.parameters():
        p.requires_grad_(False)

    if use_fast_kernels is None:
        use_fast_kernels = os.environ.get("QWEN4_FAST_KERNELS", "1") != "0"
    model._use_fast_kernels = bool(use_fast_kernels)
    if use_fast_kernels:
        from .fast_kernels import apply_fast_qwen4_kernels
        apply_fast_qwen4_kernels(model)

    torch.cuda.synchronize()
    gpu_gb = torch.cuda.memory_allocated() / 1e9
    cpu_ple_gb = sum(e.weight_u8.numel() for e in ple_modules.values()) / 1e9
    print(
        f"[load_qwen4_text_fp8_cpu_ngram] Loaded in {time.time()-t0:.1f}s: "
        f"{len(loaded_direct)} BF16/buf tensors, {n_experts_loaded} FP8 expert tensors, "
        f"{n_ple_shards_loaded} CPU PLE shards ({cpu_ple_gb:.2f} GB RAM) | GPU mem={gpu_gb:.2f} GB",
        flush=True,
    )
    return model
