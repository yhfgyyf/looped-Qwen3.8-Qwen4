"""Stage 2A: Train Qwen4-35B-A3B LoopUS-v3 (Zero-Forgetting Decoupled Loop + Cross-Length Latent-CoT Self-Distillation).

Key LoopUS-v3 upgrades:
  1. `share_lora_k1=False`: Pass k=1 runs on 100% untouched Base weights (under torch.no_grad()) ->
     ZERO catastrophic forgetting, ZERO K=1 cheating, ~10 GB lower peak VRAM (~77.6 GB on 1x 96 GB GPU).
  2. Loop-Only Core LoRA (r=32, alpha=64, 15.34M) + BF16 MoE Router LoRA (r=16, alpha=16, 0.59M) active ONLY for k>=2.
  3. Awakened Gate init (`in_gate=-0.5`, `out_gate=-1.0`, `lr_gate=1e-3`) + Relative Progress Margin ONLY on hard tokens
     (`NLL_base > 0.25`) + Easy-Token Base KL Anchor directly on K=3 (`NLL_base < 0.15`).
  4. Stratified Multi-Horizon Mixing EVERY step (`4k` + `8k` + `16k` + Cross-Length Self-Distillation pair) using the
     100%-execution-verified `yhfgyyf/loop-Qwen4-35B-A3B-LatentCoT-v3` dataset.
"""
import argparse
import json
import math
import os
import random
import time

import torch
import torch.nn.functional as F

from .fp8_cpu_ngram import load_qwen4_text_fp8_cpu_ngram
from .loopus_model import LoopUSQwen4, Qwen4LoopUSConfig, chunked_causal_lm_loss


@torch.no_grad()
def eval_val_v3(model: LoopUSQwen4, val_ids: torch.Tensor, val_lbl: torch.Tensor, max_n: int = 12, max_k: int = 4) -> dict:
    model.eval()
    n = min(max_n, val_ids.shape[0])
    if n == 0:
        return {
            "nll": {k: 0.0 for k in range(1, max_k + 1)},
            "drop_k3": 0.0, "k23_share": 0.0,
            "g_in_k2": 0.0, "g_out_k2": 0.0,
            "g_in_k3": 0.0, "g_out_k3": 0.0,
            "drift_k2": 0.0, "drift_k3": 0.0,
        }
    sums = {k: 0.0 for k in range(1, max_k + 1)}
    g_in2 = g_out2 = g_in3 = g_out3 = d2 = d3 = 0.0
    for idx in range(n):
        ids = val_ids[idx : idx + 1].cuda()
        lbl = val_lbl[idx : idx + 1].cuda()
        h, pos_emb, attn_mask, conv_mask, ple_ids = model._prepare_inputs(ids)
        for i in range(model.cfg.loop_start):
            h = model._run_layer(i, h, pos_emb, attn_mask, conv_mask, ple_ids, lora_enabled=False)
        h0 = h

        # K=1 === untouched Base K1
        h_prev = model._run_core(h0, pos_emb, attn_mask, conv_mask, lora_enabled=False)
        dec1 = model._run_decoder(h_prev, pos_emb, attn_mask, conv_mask)
        sums[1] += chunked_causal_lm_loss(dec1, model.base.lm_head.weight, lbl, use_checkpoint=False).item()
        del dec1

        for k in range(2, max_k + 1):
            g_in = model.in_gate(h0, h_prev)
            step_e = model.step_embed.weight[k - 1].to(h0.dtype).view(1, 1, -1)
            h_in = h0 + g_in * (h_prev - h0) + step_e
            u_k = model._run_core(h_in, pos_emb, attn_mask, conv_mask, lora_enabled=True)
            g_out = model.out_gate(h_prev, u_k)
            h_new = h_prev + g_out * (u_k - h_prev)
            denom = h_prev.float().norm(dim=-1).mean().clamp_min(1e-6).item()
            drift = (h_new - h_prev).float().norm(dim=-1).mean().item() / denom
            if k == 2:
                g_in2 += g_in.mean().item()
                g_out2 += g_out.mean().item()
                d2 += drift
            elif k == 3:
                g_in3 += g_in.mean().item()
                g_out3 += g_out.mean().item()
                d3 += drift
            h_prev = h_new
            dec_k = model._run_decoder(h_prev, pos_emb, attn_mask, conv_mask)
            sums[k] += chunked_causal_lm_loss(dec_k, model.base.lm_head.weight, lbl, use_checkpoint=False).item()
            del dec_k
    model.train()
    nll = {k: sums[k] / n for k in range(1, max_k + 1)}
    tot_drop = nll[1] - nll[3]
    k23_share = ((nll[2] - nll[3]) / tot_drop) if tot_drop > 1e-6 else 0.0
    return {
        "nll": nll,
        "drop_k3": tot_drop,
        "k23_share": k23_share,
        "g_in_k2": g_in2 / n, "g_out_k2": g_out2 / n,
        "g_in_k3": g_in3 / n, "g_out_k3": g_out3 / n,
        "drift_k2": d2 / n, "drift_k3": d3 / n,
    }


@torch.no_grad()
def eval_distill_val(model: LoopUSQwen4, pairs: list[dict], max_n: int = 16) -> dict:
    """Measure Cross-Length Self-Distillation progress: KL(p_Base(ans|long) || p_K(ans|compact)) for K=1 vs K=3."""
    model.eval()
    n = min(max_n, len(pairs))
    if n == 0:
        return {"kl_k1": 0.0, "kl_k3": 0.0, "ce_k1": 0.0, "ce_k3": 0.0}
    kl1_s = kl3_s = ce1_s = ce3_s = 0.0
    for dp in pairs[:n]:
        l_ids = torch.tensor([dp["long_ids"]], dtype=torch.long, device="cuda")
        c_ids = torch.tensor([dp["compact_ids"]], dtype=torch.long, device="cuda")
        c_lbl = torch.tensor([dp["compact_labels"]], dtype=torch.long, device="cuda")
        l_as, c_as, alen = dp["long_ans_start"], dp["compact_ans_start"], dp["ans_len"]

        hl, pl, al, cl, plel = model._prepare_inputs(l_ids)
        for i in range(model.cfg.loop_start):
            hl = model._run_layer(i, hl, pl, al, cl, plel, lora_enabled=False)
        dec_l = model._run_decoder(model._run_core(hl, pl, al, cl, lora_enabled=False), pl, al, cl)
        t_h = dec_l[0, l_as - 1 : l_as - 1 + alen, :]
        del hl, dec_l

        hc, pc, ac, cc, plec = model._prepare_inputs(c_ids)
        for i in range(model.cfg.loop_start):
            hc = model._run_layer(i, hc, pc, ac, cc, plec, lora_enabled=False)
        h0 = hc
        h1 = model._run_core(h0, pc, ac, cc, lora_enabled=False)
        dec1 = model._run_decoder(h1, pc, ac, cc)
        ce1_s += chunked_causal_lm_loss(dec1, model.base.lm_head.weight, c_lbl, use_checkpoint=False).item()
        s1_h = dec1[0, c_as - 1 : c_as - 1 + alen, :]

        h_prev = h1
        for k in (2, 3):
            g_in = model.in_gate(h0, h_prev)
            step_e = model.step_embed.weight[k - 1].to(h0.dtype).view(1, 1, -1)
            u_k = model._run_core(h0 + g_in * (h_prev - h0) + step_e, pc, ac, cc, lora_enabled=True)
            g_out = model.out_gate(h_prev, u_k)
            h_prev = h_prev + g_out * (u_k - h_prev)
        dec3 = model._run_decoder(h_prev, pc, ac, cc)
        ce3_s += chunked_causal_lm_loss(dec3, model.base.lm_head.weight, c_lbl, use_checkpoint=False).item()
        s3_h = dec3[0, c_as - 1 : c_as - 1 + alen, :]

        k1_tot = k3_tot = 0.0
        for s in range(0, alen, 512):
            e = min(s + 512, alen)
            tlp = F.log_softmax(F.linear(t_h[s:e], model.base.lm_head.weight).float(), dim=-1)
            tp = tlp.exp()
            s1lp = F.log_softmax(F.linear(s1_h[s:e], model.base.lm_head.weight).float(), dim=-1)
            s3lp = F.log_softmax(F.linear(s3_h[s:e], model.base.lm_head.weight).float(), dim=-1)
            k1_tot += (tp * (tlp - s1lp)).sum(dim=-1).sum().item()
            k3_tot += (tp * (tlp - s3lp)).sum(dim=-1).sum().item()
        kl1_s += k1_tot / alen
        kl3_s += k3_tot / alen
        del dec1, dec3, t_h, s1_h, s3_h
    model.train()
    return {"kl_k1": kl1_s / n, "kl_k3": kl3_s / n, "ce_k1": ce1_s / n, "ce_k3": ce3_s / n}


class ShuffledCyclicSampler:
    def __init__(self, n: int, seed: int):
        self.n = n
        self.rng = random.Random(seed)
        self.order = list(range(n))
        self.rng.shuffle(self.order)
        self.ptr = 0

    def next_batch(self, bs: int) -> list[int]:
        if self.n == 0:
            return []
        out = []
        while len(out) < bs:
            if self.ptr >= self.n:
                self.rng.shuffle(self.order)
                self.ptr = 0
            out.append(self.order[self.ptr])
            self.ptr += 1
        return out


def main():
    ap = argparse.ArgumentParser(description="Train LoopUS-v3 Decoupled Latent-CoT adapter for Qwen4-35B-A3B-FP8.")
    ap.add_argument("--model_dir", type=str, required=True, help="Path to Qwen4-35B-A3B-FP8 model directory")
    ap.add_argument("--data_dir", type=str, required=True, help="Directory with train/val_{4k,8k,16k}.pt & distill_pairs_*.pt")
    ap.add_argument("--output_dir", type=str, required=True, help="Directory to save checkpoints and logs")
    ap.add_argument("--loop_start", type=int, default=12)
    ap.add_argument("--loop_end", type=int, default=27)
    ap.add_argument("--lora_r", type=int, default=32)
    ap.add_argument("--lora_alpha", type=float, default=64.0)
    ap.add_argument("--router_lora_r", type=int, default=16)
    ap.add_argument("--router_lora_alpha", type=float, default=16.0)
    ap.add_argument("--total_steps", type=int, default=420)
    ap.add_argument("--eval_every", type=int, default=70)
    ap.add_argument("--lr_gate", type=float, default=1.0e-3)
    ap.add_argument("--lr_lora", type=float, default=1.5e-4)
    ap.add_argument("--lr_router", type=float, default=3.0e-4)
    ap.add_argument("--kl_coef", type=float, default=0.12)
    ap.add_argument("--margin_coef", type=float, default=0.25)
    ap.add_argument("--rel_margin_rho", type=float, default=0.08)
    ap.add_argument("--distill_coef", type=float, default=0.35)
    ap.add_argument("--distill_weight", type=float, default=0.25)
    ap.add_argument("--seed", type=int, default=20261210)
    a = ap.parse_args()

    random.seed(a.seed)
    torch.manual_seed(a.seed)

    base = load_qwen4_text_fp8_cpu_ngram(a.model_dir, device="cuda")
    cfg = Qwen4LoopUSConfig(
        loop_start=a.loop_start,
        loop_end=a.loop_end,
        max_loops=4,
        gate_bottleneck=512,
        gate_init_bias=-2.0,
        in_gate_init_bias=-0.5,
        out_gate_init_bias=-1.0,
        lora_r=a.lora_r,
        lora_alpha=a.lora_alpha,
        ce_chunk_size=1024,
        train_max_loops=3,
        share_lora_k1=False,
        enable_router_lora=(a.router_lora_r > 0),
        router_lora_r=a.router_lora_r,
        router_lora_alpha=a.router_lora_alpha,
    )
    model = LoopUSQwen4(base, cfg)

    gate_params = [p for n, p in model.named_parameters() if p.requires_grad and n.startswith(("in_gate.", "out_gate.", "step_embed."))]
    router_params = [p for n, p in model.named_parameters() if p.requires_grad and ".mlp.gate.lora_" in n]
    lora_params = [p for n, p in model.named_parameters() if p.requires_grad and "lora_" in n and ".mlp.gate.lora_" not in n]
    assert len(gate_params) + len(router_params) + len(lora_params) == len(model.trainable_parameters())
    print(
        f"[Qwen4-LoopUS-v3 Stage2A] Trainable (share_lora_k1=False, K=1===Base): "
        f"gate/step={sum(p.numel() for p in gate_params)/1e6:.2f}M, "
        f"core_lora(r={a.lora_r})={sum(p.numel() for p in lora_params)/1e6:.2f}M, "
        f"router_lora(r={a.router_lora_r})={sum(p.numel() for p in router_params)/1e6:.2f}M",
        flush=True,
    )

    tr4 = torch.load(os.path.join(a.data_dir, "train_4k.pt"), weights_only=True)
    va4 = torch.load(os.path.join(a.data_dir, "val_4k.pt"), weights_only=True)
    tr8 = torch.load(os.path.join(a.data_dir, "train_8k.pt"), weights_only=True)
    va8 = torch.load(os.path.join(a.data_dir, "val_8k.pt"), weights_only=True)
    tr16 = torch.load(os.path.join(a.data_dir, "train_16k.pt"), weights_only=True)
    va16 = torch.load(os.path.join(a.data_dir, "val_16k.pt"), weights_only=True)
    distill_tr = torch.load(os.path.join(a.data_dir, "distill_pairs_train.pt"), weights_only=False)
    distill_va = torch.load(os.path.join(a.data_dir, "distill_pairs_val.pt"), weights_only=False)

    os.makedirs(a.output_dir, exist_ok=True)
    log_f = open(os.path.join(a.output_dir, "train_log.jsonl"), "w", encoding="utf-8")
    t_all = time.time()

    param_groups = [
        {"params": gate_params, "lr": a.lr_gate, "weight_decay": 0.01},
        {"params": lora_params, "lr": a.lr_lora, "weight_decay": 0.01},
    ]
    if router_params:
        param_groups.append({"params": router_params, "lr": a.lr_router, "weight_decay": 0.01})
    opt = torch.optim.AdamW(param_groups, betas=(0.9, 0.95))
    warm = max(16, int(0.10 * a.total_steps))

    def lr_fn(step):
        if step < warm:
            return float(step + 1) / warm
        prog = (step - warm) / max(1, a.total_steps - warm)
        return 0.10 + 0.90 * 0.5 * (1.0 + math.cos(math.pi * prog))

    sched = torch.optim.lr_scheduler.LambdaLR(opt, lr_fn)

    v4_0 = eval_val_v3(model, va4["input_ids"], va4["labels"], max_n=12, max_k=4)
    v8_0 = eval_val_v3(model, va8["input_ids"], va8["labels"], max_n=10, max_k=4)
    v16_0 = eval_val_v3(model, va16["input_ids"], va16["labels"], max_n=8, max_k=4)
    dv_0 = eval_distill_val(model, distill_va, max_n=12)
    print(f"[Step 0 VAL4 ] { {k: round(v, 4) for k, v in v4_0['nll'].items()} }", flush=True)
    print(f"[Step 0 VAL16] { {k: round(v, 4) for k, v in v16_0['nll'].items()} }", flush=True)
    print(f"[Step 0 DISTV] KL(long||compact): Base/K1={dv_0['kl_k1']:.4f} -> K3={dv_0['kl_k3']:.4f}", flush=True)
    log_f.write(json.dumps({"step": 0, "val_4k": v4_0, "val_8k": v8_0, "val_16k": v16_0, "distill_val": dv_0}) + "\n")
    log_f.flush()

    s4 = ShuffledCyclicSampler(tr4["input_ids"].shape[0], a.seed + 1)
    s8 = ShuffledCyclicSampler(tr8["input_ids"].shape[0], a.seed + 2)
    s16 = ShuffledCyclicSampler(tr16["input_ids"].shape[0], a.seed + 3)
    sd_p = ShuffledCyclicSampler(len(distill_tr), a.seed + 4)

    has_4 = tr4["input_ids"].shape[0] > 0
    has_8 = tr8["input_ids"].shape[0] > 0
    has_16 = tr16["input_ids"].shape[0] > 0
    has_dp = len(distill_tr) > 0

    best_score = 1e9
    tokens_seen = 0
    eval_steps = set(range(a.eval_every, a.total_steps + 1, a.eval_every))
    eval_steps.add(a.total_steps)
    torch.cuda.reset_peak_memory_stats()

    for step in range(1, a.total_steps + 1):
        ts = time.time()
        opt.zero_grad(set_to_none=True)

        step_toks = 0
        acc_loss = acc_kl = acc_k1 = acc_k2 = acc_k3 = acc_dist = 0.0
        g_in_s = g_out_s = dr2_s = dr3_s = 0.0
        w_sft_sum = 0.0

        sft_specs = []
        if has_4:
            sft_specs.append(("4k", tr4, s4, 2, 0.20))
        if has_8:
            sft_specs.append(("8k", tr8, s8, 1, 0.25))
        if has_16:
            sft_specs.append(("16k", tr16, s16, 1, 0.30))

        use_dp = has_dp and (a.distill_weight > 0.0)
        dp_w = a.distill_weight if use_dp else 0.0
        sft_norm = sum(w for *_, w in sft_specs)
        sft_scale = (1.0 - dp_w) / max(sft_norm, 1e-6)

        for _, ds_t, sampler, bs, raw_w in sft_specs:
            mw = raw_w * sft_scale
            bidx = sampler.next_batch(bs)
            ids = ds_t["input_ids"][bidx].cuda(non_blocking=True)
            lbl = ds_t["labels"][bidx].cuda(non_blocking=True)
            step_toks += int(ids.numel())
            res = model.forward_train_v3_latent_sft(
                ids, lbl, num_loops=3,
                hard_frac=0.30, hard_boost=2.5,
                hard_nll_thresh=0.25, easy_nll_thresh=0.15,
                rel_margin_rho=a.rel_margin_rho, margin_coef=a.margin_coef,
                kl_coef=a.kl_coef, kl_sample_tokens=512, k2_weight=0.28,
            )
            (res["loss"] * mw).backward()
            acc_loss += res["loss"].item() * mw
            acc_kl += res["kl_loss"] * mw
            acc_k1 += res["step_losses"][1] * mw
            acc_k2 += res["step_losses"][2] * mw
            acc_k3 += res["step_losses"][3] * mw
            g_in_s += res["g_in_mean"] * mw
            g_out_s += res["g_out_mean"] * mw
            dr2_s += res["drift_stats"].get("drift_k2", 0.0) * mw
            dr3_s += res["drift_stats"].get("drift_k3", 0.0) * mw
            w_sft_sum += mw
            del ids, lbl, res

        if use_dp:
            dp = distill_tr[sd_p.next_batch(1)[0]]
            l_ids = torch.tensor([dp["long_ids"]], dtype=torch.long, device="cuda")
            c_ids = torch.tensor([dp["compact_ids"]], dtype=torch.long, device="cuda")
            c_lbl = torch.tensor([dp["compact_labels"]], dtype=torch.long, device="cuda")
            step_toks += int(c_ids.numel())
            res_d = model.forward_train_v3_distill_pair(
                long_ids=l_ids, long_ans_start=dp["long_ans_start"],
                compact_ids=c_ids, compact_labels=c_lbl, compact_ans_start=dp["compact_ans_start"],
                ans_len=dp["ans_len"], num_loops=3,
                distill_coef=a.distill_coef, distill_temp=1.5, kl_coef=0.08,
            )
            (res_d["loss"] * dp_w).backward()
            acc_loss += res_d["loss"].item() * dp_w
            acc_dist = res_d["distill_loss"]
            del l_ids, c_ids, c_lbl, res_d

        gn = torch.nn.utils.clip_grad_norm_(model.trainable_parameters(), 1.0).item()
        opt.step()
        sched.step()
        with torch.no_grad():
            model.step_embed.weight[0].zero_()

        tokens_seen += step_toks
        dt = time.time() - ts
        peak = torch.cuda.max_memory_allocated() / 1e9
        tok_s = step_toks / max(dt, 1e-6)
        k1_n = acc_k1 / max(w_sft_sum, 1e-6)
        k2_n = acc_k2 / max(w_sft_sum, 1e-6)
        k3_n = acc_k3 / max(w_sft_sum, 1e-6)
        gin_n = g_in_s / max(w_sft_sum, 1e-6)
        gout_n = g_out_s / max(w_sft_sum, 1e-6)

        if step % 10 == 0 or step == 1 or step in eval_steps:
            print(
                f"[Q4-v3 {step:3d}/{a.total_steps}] loss={acc_loss:.4f} "
                f"(Base/K1={k1_n:.4f} K2={k2_n:.4f} K3={k3_n:.4f} dK3={k3_n-k1_n:+.4f}) "
                f"distKL={acc_dist:.4f} gn={gn:.3f} g_in={gin_n:.3f} g_out={gout_n:.3f} "
                f"{dt:.1f}s ({tok_s:.0f} tok/s) peak={peak:.1f}GB seen={tokens_seen/1e6:.2f}M",
                flush=True,
            )

        rec = {
            "step": step, "tokens_seen": tokens_seen, "loss": acc_loss,
            "k1": k1_n, "k2": k2_n, "k3": k3_n, "dist_kl": acc_dist,
            "gn": gn, "g_in": gin_n, "g_out": gout_n, "dt": dt, "tok_s": tok_s, "peak_gb": peak,
        }

        if step in eval_steps:
            torch.cuda.empty_cache()
            v4 = eval_val_v3(model, va4["input_ids"], va4["labels"], max_n=12, max_k=4)
            v8 = eval_val_v3(model, va8["input_ids"], va8["labels"], max_n=10, max_k=4)
            v16 = eval_val_v3(model, va16["input_ids"], va16["labels"], max_n=8, max_k=4)
            dv = eval_distill_val(model, distill_va, max_n=12)
            for tag, vr in (("VAL4 ", v4), ("VAL8 ", v8), ("VAL16", v16)):
                n = vr["nll"]
                print(
                    f"  >>> [{tag} @ {step}] Base/K1={n[1]:.4f} | K2={n[2]:.4f}({n[2]-n[1]:+.4f}) "
                    f"K3={n[3]:.4f}({n[3]-n[1]:+.4f}) K4={n[4]:.4f}({n[4]-n[1]:+.4f})",
                    flush=True,
                )
            print(
                f"  >>> [DISTV @ {step}] KL(long||compact): Base/K1={dv['kl_k1']:.4f} -> K3={dv['kl_k3']:.4f} ({dv['kl_k3']-dv['kl_k1']:+.4f})",
                flush=True,
            )
            rec["val_4k"], rec["val_8k"], rec["val_16k"], rec["distill_val"] = v4, v8, v16, dv
            vals_present = [vr["nll"][3] for vr in (v4, v8, v16) if vr["nll"][3] > 0]
            score = sum(vals_present) / max(len(vals_present), 1)
            if score < best_score:
                best_score = score
                model.save_loopus_checkpoint(
                    os.path.join(a.output_dir, "loopus_adapter.pt"),
                    meta={"step": step, "tokens_seen": tokens_seen, "val_4k": v4, "val_8k": v8, "val_16k": v16, "distill_val": dv},
                )
                print(f"  >>> Saved new BEST v3 Stage2A checkpoint (avg K3 NLL={score:.4f})", flush=True)
            model.save_loopus_checkpoint(
                os.path.join(a.output_dir, f"loopus_step{step}.pt"),
                meta={"step": step, "tokens_seen": tokens_seen, "val_4k": v4, "val_8k": v8, "val_16k": v16, "distill_val": dv},
            )
            torch.cuda.empty_cache()

        log_f.write(json.dumps(rec) + "\n")
        log_f.flush()

    model.save_loopus_checkpoint(
        os.path.join(a.output_dir, "loopus_adapter_final.pt"),
        meta={"step": a.total_steps, "tokens_seen": tokens_seen, "wall_min": (time.time() - t_all) / 60.0},
    )
    log_f.close()
    print(f"\n[Qwen4-LoopUS-v3 Stage2A] DONE in {(time.time()-t_all)/60:.1f} min! Checkpoints in {a.output_dir}", flush=True)


if __name__ == "__main__":
    main()
