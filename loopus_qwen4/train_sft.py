"""Train LoopUS SFT on Qwen4-35B-A3B-FP8 (CPU-resident N-gram + GPU FP8 MoE + 4-stream mHC).

Key training recipe:
  - 20.48 GB PLE N-gram table stays 100% resident in host CPU RAM (0 MB GPU VRAM).
  - Routed MoE experts stay in native 128x128 blockwise FP8 on GPU (~37.9 GB total GPU weights).
  - Shared Core LoRA (share_lora_k1=True, r=16, alpha=32) + SelectiveGate (bottleneck=512).
  - Uniform Base-anchor KL(p_ref || p_k1) with kl_coef=0.08.
  - Top-25% hard-token 4x focusing + progressive depth margin (margin=0.03, margin_coef=0.40).
  - 4k -> 8k curriculum on a single 96 GB GPU (~64 GB peak VRAM, ~745 tok/s).
"""
import argparse
import json
import math
import os
import random
import time

import torch

from .fp8_cpu_ngram import load_qwen4_text_fp8_cpu_ngram
from .loopus_model import LoopUSQwen4, Qwen4LoopUSConfig, chunked_causal_lm_loss


@torch.no_grad()
def eval_val_nll(model: LoopUSQwen4, val_ids: torch.Tensor, val_lbl: torch.Tensor, max_n: int = 16, max_k: int = 4):
    model.eval()
    n = min(max_n, val_ids.shape[0])
    sums = {k: 0.0 for k in range(0, max_k + 1)}  # 0 = untouched Base_K1
    g_in_s = g_out_s = 0.0
    for idx in range(n):
        ids = val_ids[idx : idx + 1].cuda()
        lbl = val_lbl[idx : idx + 1].cuda()
        h, pos_emb, attn_mask, conv_mask, ple_ids = model._prepare_inputs(ids)
        for i in range(model.cfg.loop_start):
            h = model._run_layer(i, h, pos_emb, attn_mask, conv_mask, ple_ids, lora_enabled=False)
        h0 = h

        # Untouched Base_K1
        h_ref = model._run_core(h0, pos_emb, attn_mask, conv_mask, lora_enabled=False)
        dec_ref = model._run_decoder(h_ref, pos_emb, attn_mask, conv_mask)
        sums[0] += chunked_causal_lm_loss(dec_ref, model.base.lm_head.weight, lbl, use_checkpoint=False).item()
        del h_ref, dec_ref

        # Trained K=1..max_k
        step_e0 = model.step_embed.weight[0].to(h0.dtype).view(1, 1, -1)
        h_prev = model._run_core(h0 + step_e0, pos_emb, attn_mask, conv_mask, lora_enabled=True)
        dec1 = model._run_decoder(h_prev, pos_emb, attn_mask, conv_mask)
        sums[1] += chunked_causal_lm_loss(dec1, model.base.lm_head.weight, lbl, use_checkpoint=False).item()
        del dec1

        for k in range(2, max_k + 1):
            g_in = model.in_gate(h0, h_prev)
            step_e = model.step_embed.weight[k - 1].to(h0.dtype).view(1, 1, -1)
            h_in = h0 + g_in * (h_prev - h0) + step_e
            u_k = model._run_core(h_in, pos_emb, attn_mask, conv_mask, lora_enabled=True)
            g_out = model.out_gate(h_prev, u_k)
            h_prev = h_prev + g_out * (u_k - h_prev)
            if k == 2:
                g_in_s += g_in.mean().item()
                g_out_s += g_out.mean().item()
            dec_k = model._run_decoder(h_prev, pos_emb, attn_mask, conv_mask)
            sums[k] += chunked_causal_lm_loss(dec_k, model.base.lm_head.weight, lbl, use_checkpoint=False).item()
            del dec_k
    model.train()
    return {
        "nll": {k: sums[k] / n for k in range(0, max_k + 1)},
        "g_in_k2": g_in_s / n,
        "g_out_k2": g_out_s / n,
    }


def main():
    ap = argparse.ArgumentParser(description="Train LoopUS SFT adapter for Qwen4-35B-A3B-FP8 (CPU N-gram).")
    ap.add_argument("--model_dir", type=str, required=True, help="Path to Qwen4-35B-A3B-FP8 model directory")
    ap.add_argument("--data_dir", type=str, required=True, help="Directory containing train_4k.pt, val_4k.pt, train_8k.pt, val_8k.pt")
    ap.add_argument("--output_dir", type=str, required=True, help="Directory to save checkpoints and logs")
    ap.add_argument("--loop_start", type=int, default=12)
    ap.add_argument("--loop_end", type=int, default=27)
    ap.add_argument("--lora_r", type=int, default=16)
    ap.add_argument("--lora_alpha", type=float, default=32.0)
    ap.add_argument("--steps_4k", type=int, default=55)
    ap.add_argument("--bs_4k", type=int, default=2)
    ap.add_argument("--accum_4k", type=int, default=4)
    ap.add_argument("--steps_8k", type=int, default=25)
    ap.add_argument("--bs_8k", type=int, default=1)
    ap.add_argument("--accum_8k", type=int, default=4)
    ap.add_argument("--kl_coef", type=float, default=0.08)
    ap.add_argument("--margin_coef", type=float, default=0.40)
    ap.add_argument("--lr_gate", type=float, default=3.0e-4)
    ap.add_argument("--lr_lora", type=float, default=1.5e-4)
    ap.add_argument("--seed", type=int, default=2026)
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
        lora_r=a.lora_r,
        lora_alpha=a.lora_alpha,
        ce_chunk_size=1024,
        train_max_loops=3,
        share_lora_k1=True,
    )
    model = LoopUSQwen4(base, cfg)

    gate_params = [
        p for n, p in model.named_parameters()
        if p.requires_grad and n.startswith(("in_gate.", "out_gate.", "step_embed."))
    ]
    lora_params = [p for n, p in model.named_parameters() if p.requires_grad and "lora_" in n]
    assert len(gate_params) + len(lora_params) == len(model.trainable_parameters())
    print(
        f"[Qwen4-LoopUS] Trainable: gate/step={sum(p.numel() for p in gate_params)/1e6:.2f}M, "
        f"lora={sum(p.numel() for p in lora_params)/1e6:.2f}M",
        flush=True,
    )

    tr4 = torch.load(os.path.join(a.data_dir, "train_4k.pt"), weights_only=True)
    va4 = torch.load(os.path.join(a.data_dir, "val_4k.pt"), weights_only=True)
    tr8 = torch.load(os.path.join(a.data_dir, "train_8k.pt"), weights_only=True)
    va8 = torch.load(os.path.join(a.data_dir, "val_8k.pt"), weights_only=True)
    print(
        f"[Qwen4-LoopUS] Data: tr4={tuple(tr4['input_ids'].shape)} va4={tuple(va4['input_ids'].shape)} "
        f"tr8={tuple(tr8['input_ids'].shape)} va8={tuple(va8['input_ids'].shape)}",
        flush=True,
    )

    os.makedirs(a.output_dir, exist_ok=True)
    log_f = open(os.path.join(a.output_dir, "train_log.jsonl"), "w")
    t_all = time.time()

    total_steps = a.steps_4k + a.steps_8k
    opt = torch.optim.AdamW(
        [
            {"params": gate_params, "lr": a.lr_gate, "weight_decay": 0.01},
            {"params": lora_params, "lr": a.lr_lora, "weight_decay": 0.01},
        ],
        betas=(0.9, 0.95),
    )
    warm = max(4, int(0.10 * total_steps))

    def lr_fn(step):
        if step < warm:
            return float(step + 1) / warm
        prog = (step - warm) / max(1, total_steps - warm)
        return 0.1 + 0.9 * 0.5 * (1.0 + math.cos(math.pi * prog))

    sched = torch.optim.lr_scheduler.LambdaLR(opt, lr_fn)

    v4_0 = eval_val_nll(model, va4["input_ids"], va4["labels"], max_n=16, max_k=4)
    v8_0 = eval_val_nll(model, va8["input_ids"], va8["labels"], max_n=10, max_k=4)
    print(f"[Step 0 VAL 4k] { {k: round(v, 4) for k, v in v4_0['nll'].items()} }", flush=True)
    print(f"[Step 0 VAL 8k] { {k: round(v, 4) for k, v in v8_0['nll'].items()} }", flush=True)
    log_f.write(json.dumps({"step": 0, "val_4k": v4_0, "val_8k": v8_0}) + "\n")
    log_f.flush()

    best_score = 1e9
    g_step = 0
    tokens_seen = 0

    for pname, ids_all, lbl_all, n_steps, bs, accum in [
        ("4k", tr4["input_ids"], tr4["labels"], a.steps_4k, a.bs_4k, a.accum_4k),
        ("8k", tr8["input_ids"], tr8["labels"], a.steps_8k, a.bs_8k, a.accum_8k),
    ]:
        if n_steps <= 0:
            continue
        n_total = ids_all.shape[0]
        order = list(range(n_total))
        random.shuffle(order)
        ptr = 0
        seq_len = ids_all.shape[1]
        eff_tok = bs * accum * seq_len
        print(
            f"\n=== Qwen4-LoopUS Phase {pname}: {n_steps} steps x (B={bs} x accum={accum} = {eff_tok} tok/step) ===",
            flush=True,
        )
        torch.cuda.reset_peak_memory_stats()

        for _ in range(n_steps):
            ts = time.time()
            opt.zero_grad(set_to_none=True)
            acc_loss = acc_kl = acc_k1 = acc_k2 = acc_k3 = g_in = g_out = 0.0

            for _m in range(accum):
                if ptr + bs > n_total:
                    random.shuffle(order)
                    ptr = 0
                batch_idx = order[ptr : ptr + bs]
                ptr += bs
                ids = ids_all[batch_idx].cuda(non_blocking=True)
                lbl = lbl_all[batch_idx].cuda(non_blocking=True)
                res = model.forward_train_sft(
                    ids, lbl, num_loops=3, hard_frac=0.25, hard_boost=3.0,
                    margin=0.03, margin_coef=a.margin_coef, kl_coef=a.kl_coef,
                    kl_sample_tokens=256 * bs,
                )
                (res["loss"] / accum).backward()
                acc_loss += res["loss"].item() / accum
                acc_kl += res["kl_loss"] / accum
                acc_k1 += res["step_losses"][1] / accum
                acc_k2 += res["step_losses"][2] / accum
                acc_k3 += res["step_losses"][3] / accum
                g_in += res["g_in_mean"] / accum
                g_out += res["g_out_mean"] / accum
                del ids, lbl, res

            gn = torch.nn.utils.clip_grad_norm_(model.trainable_parameters(), 1.0).item()
            opt.step()
            sched.step()
            g_step += 1
            tokens_seen += eff_tok
            dt = time.time() - ts
            peak = torch.cuda.max_memory_allocated() / 1e9
            tok_s = eff_tok / max(dt, 1e-6)

            if g_step % 5 == 0 or g_step == 1 or g_step == a.steps_4k or g_step == total_steps:
                print(
                    f"[Q4-LoopUS {g_step:2d}/{total_steps} {pname}] loss={acc_loss:.4f} "
                    f"(K1={acc_k1:.4f} K2={acc_k2:.4f} K3={acc_k3:.4f} dK3={acc_k3-acc_k1:+.4f}) "
                    f"kl={acc_kl:.4f} gn={gn:.3f} g_in={g_in:.3f} g_out={g_out:.3f} "
                    f"{dt:.1f}s ({tok_s:.0f} tok/s) peak={peak:.1f}GB seen={tokens_seen/1e6:.2f}M",
                    flush=True,
                )

            rec = {
                "step": g_step, "phase": pname, "tokens_seen": tokens_seen,
                "loss": acc_loss, "k1": acc_k1, "k2": acc_k2, "k3": acc_k3,
                "kl": acc_kl, "gn": gn, "g_in": g_in, "g_out": g_out,
                "dt": dt, "tok_s": tok_s, "peak_gb": peak,
            }

            if (g_step % 15 == 0) or (g_step == a.steps_4k) or (g_step == total_steps):
                torch.cuda.empty_cache()
                v4 = eval_val_nll(model, va4["input_ids"], va4["labels"], max_n=16, max_k=4)
                v8 = eval_val_nll(model, va8["input_ids"], va8["labels"], max_n=10, max_k=4)
                n4, n8 = v4["nll"], v8["nll"]
                print(
                    f"  >>> [VAL4 @ {g_step}] Base={n4[0]:.4f} | K1={n4[1]:.4f} "
                    f"K2={n4[2]:.4f}({n4[2]-n4[1]:+.4f}) K3={n4[3]:.4f}({n4[3]-n4[1]:+.4f}) "
                    f"K4={n4[4]:.4f}({n4[4]-n4[1]:+.4f}) | g_in={v4['g_in_k2']:.3f} g_out={v4['g_out_k2']:.3f}",
                    flush=True,
                )
                print(
                    f"  >>> [VAL8 @ {g_step}] Base={n8[0]:.4f} | K1={n8[1]:.4f} "
                    f"K2={n8[2]:.4f}({n8[2]-n8[1]:+.4f}) K3={n8[3]:.4f}({n8[3]-n8[1]:+.4f}) "
                    f"K4={n8[4]:.4f}({n8[4]-n8[1]:+.4f})",
                    flush=True,
                )
                rec["val_4k"] = v4
                rec["val_8k"] = v8
                score = 0.5 * n4[3] + 0.5 * n8[3]
                if score < best_score:
                    best_score = score
                    model.save_loopus_checkpoint(
                        os.path.join(a.output_dir, "loopus_adapter.pt"),
                        meta={"step": g_step, "tokens_seen": tokens_seen, "val_4k": v4, "val_8k": v8},
                    )
                    print(f"  >>> Saved new BEST adapter (avg K3 NLL={score:.4f})", flush=True)
                torch.cuda.empty_cache()

            log_f.write(json.dumps(rec) + "\n")
            log_f.flush()

    model.save_loopus_checkpoint(
        os.path.join(a.output_dir, "loopus_adapter_final.pt"),
        meta={"step": g_step, "tokens_seen": tokens_seen, "wall_min": (time.time() - t_all) / 60.0},
    )
    log_f.close()
    print(f"\n[Qwen4-LoopUS] DONE in {(time.time()-t_all)/60:.1f} min! Saved to {a.output_dir}", flush=True)


if __name__ == "__main__":
    main()
