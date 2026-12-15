"""Stage 2B (RLTT-GRPO v2): Lossless High-Throughput Balanced Dr.GRPO + Stage 2A Ref KL + Distill Replay.

Portable trainer for `Qwen4-35B-A3B-FP8` decoupled LoopUS-v3 (`share_lora_k1=False`):
  1. Dr.GRPO Per-Trajectory Mean Normalization + Zero-Sum Group Recentering:
     Guarantees exact 1.000x Pos/Neg gradient mass balance regardless of truncated failure length.
  2. Dual-Anchor Trust-Region KL:
     - `kl_s2a_coef=0.03`: Schulman k3 KL to the frozen Stage 2A policy (preserves learned loop depth & gates).
     - `kl_easy_base_coef=0.01`: Base KL ONLY on easy syntax tokens (`-base_logp < 0.15`), never pulling hard
       reasoning tokens back toward K=1.
  3. Multi-Depth Credit Assignment (`0.75 * K=3 + 0.25 * K=2`) + Hard-Token Depth-Increment Guidance
     + optional lightweight Cross-Length Self-Distillation Replay Anchor (`1` pair every `4` RL steps).
  4. Lossless P0-P5 GPU Pipeline Optimizations (3.1x-3.7x end-to-end speedup, max|ΔNLL| <= 2e-4):
     - Auto-enabled Triton W8A16 Grouped MoE, Tiered Flash/Flex QSA, Triton GDN/RMSNorm, 1-Pass Fused LMHead
     - Merged RefLogP-cur + RefLogP-S2A sharing Frozen Encoder & Base K=1 via <0.5 ms GPU adapter swap
     - Pinned CPU RAM `(h0, h1)` cache + async CUDA copy-stream H2D prefetch (skips 28 frozen layers/traj)
     - QSA-first VRAM-bounded selective checkpointing (~64-68 GB peak on 96 GB GPU)
"""
import argparse
import json
import os

os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")

import random
import statistics
import time

import torch

from .fp8_cpu_ngram import load_qwen4_text_fp8_cpu_ngram
from .loopus_model import LoopUSQwen4, Qwen4LoopUSConfig
from .train_v3_latent import eval_distill_val, eval_val_v3


def main():
    ap = argparse.ArgumentParser(description="Stage 2B RLTT-GRPO v2 policy update for Qwen4-35B-A3B LoopUS-v3.")
    ap.add_argument("--model_dir", type=str, required=True, help="Path to Qwen4-35B-A3B-FP8 model directory")
    ap.add_argument("--rollouts", type=str, required=True, help="Verified rollouts JSONL from rltt_rollout.py")
    ap.add_argument("--init_ckpt", type=str, required=True, help="Starting LoopUS-v3 adapter checkpoint")
    ap.add_argument("--s2a_ref_ckpt", type=str, required=True, help="Frozen Stage 2A reference checkpoint for KL anchor")
    ap.add_argument("--out_ckpt", type=str, required=True, help="Output updated adapter checkpoint path")
    ap.add_argument("--latest_ckpt", type=str, default="", help="Optional latest adapter path")
    ap.add_argument("--log_path", type=str, required=True, help="JSONL telemetry log path")
    ap.add_argument("--pack_dir", type=str, default="", help="Optional packed v3 dir for VAL4/16 & distill replay")
    ap.add_argument("--rl_iter", type=int, default=1)
    ap.add_argument("--epochs", type=int, default=1)
    ap.add_argument("--groups_per_step", type=int, default=2)
    ap.add_argument("--lr_gate", type=float, default=1.0e-4)
    ap.add_argument("--lr_lora", type=float, default=2.0e-5)
    ap.add_argument("--lr_router", type=float, default=4.0e-5)
    ap.add_argument("--clip_low", type=float, default=0.20)
    ap.add_argument("--clip_high", type=float, default=0.28)
    ap.add_argument("--kl_s2a_coef", type=float, default=0.03)
    ap.add_argument("--kl_easy_base_coef", type=float, default=0.01)
    ap.add_argument("--depth_inc_coef", type=float, default=0.08)
    ap.add_argument("--k2_weight", type=float, default=0.25)
    ap.add_argument("--distill_replay_every", type=int, default=4)
    ap.add_argument("--distill_replay_weight", type=float, default=0.15)
    ap.add_argument("--seed", type=int, default=20261214)
    ap.add_argument("--no_cache_h01", action="store_true", help="Disable CPU pinned (h0, h1) cache")
    ap.add_argument("--max_cache_h01_gb", type=float, default=64.0, help="Max CPU pinned RAM (GB) for (h0, h1) cache")
    ap.add_argument("--no_selective_ckpt", action="store_true", help="Disable QSA-first VRAM-bounded selective checkpointing")
    ap.add_argument("--force_pre_val", action="store_true", help="Always run Pre-VAL even when rl_iter > 1")
    a = ap.parse_args()

    t_all = time.time()
    random.seed(a.seed + a.rl_iter * 131)
    torch.manual_seed(a.seed + a.rl_iter * 131)

    raw_groups = [json.loads(l) for l in open(a.rollouts, encoding="utf-8") if l.strip()]
    active_groups = []
    pos_mass = neg_mass = 0.0
    for g in raw_groups:
        if not g.get("active"):
            continue
        p_ids = g["prompt_ids"]
        trajs = []
        for r in g["rollouts"]:
            oids = r["output_ids"]
            adv = float(r["advantage"])
            if not oids or abs(adv) < 1e-5:
                continue
            full = (p_ids + oids)[:16384]
            if len(full) <= len(p_ids) + 4:
                continue
            trajs.append({
                "id": f"{g['id']}_g{r['g_idx']}",
                "domain": g.get("domain", ""),
                "full_ids": full,
                "resp_start": len(p_ids),
                "L_resp": len(full) - len(p_ids),
                "advantage": adv,
            })
        if len(trajs) >= 2:
            mean_a = statistics.mean(t["advantage"] for t in trajs)
            for t in trajs:
                t["advantage"] = round(t["advantage"] - mean_a, 6)
                if t["advantage"] > 0:
                    pos_mass += t["advantage"]
                else:
                    neg_mass += abs(t["advantage"])
            active_groups.append({"id": g["id"], "domain": g.get("domain", ""), "trajs": trajs})

    n_trajs = sum(len(g["trajs"]) for g in active_groups)
    tot_resp_toks = sum(t["L_resp"] for g in active_groups for t in g["trajs"])
    print(
        f"[RLTT-v2 Iter {a.rl_iter}] Loaded {len(active_groups)}/{len(raw_groups)} active groups "
        f"({n_trajs} trajs, {tot_resp_toks/1e6:.2f}M tok) | Dr.GRPO NEG/POS mass ratio = {neg_mass/max(1e-6,pos_mass):.4f}x",
        flush=True,
    )
    assert len(active_groups) > 0, "Zero active groups in rollout file!"

    ckpt_meta = torch.load(a.init_ckpt, map_location="cpu", weights_only=True)
    cfg = Qwen4LoopUSConfig(**ckpt_meta["config"])
    assert not cfg.share_lora_k1, "RLTT-GRPO requires decoupled LoopUS-v3 adapter (share_lora_k1=False)."
    base = load_qwen4_text_fp8_cpu_ngram(a.model_dir, device="cuda")
    model = LoopUSQwen4(base, cfg)
    model.load_loopus_checkpoint(a.init_ckpt)

    gate_params = [p for n, p in model.named_parameters() if p.requires_grad and n.startswith(("in_gate.", "out_gate.", "step_embed."))]
    router_params = [p for n, p in model.named_parameters() if p.requires_grad and ".mlp.gate.lora_" in n]
    lora_params = [p for n, p in model.named_parameters() if p.requires_grad and "lora_" in n and ".mlp.gate.lora_" not in n]

    va4 = va16 = dist_tr = dist_va = None
    v4_pre = v16_pre = dv_pre = None
    if a.pack_dir and os.path.isdir(a.pack_dir):
        va4 = torch.load(os.path.join(a.pack_dir, "val_4k.pt"), weights_only=True)
        va16 = torch.load(os.path.join(a.pack_dir, "val_16k.pt"), weights_only=True)
        dist_tr = torch.load(os.path.join(a.pack_dir, "distill_pairs_train.pt"), weights_only=False)
        dist_va = torch.load(os.path.join(a.pack_dir, "distill_pairs_val.pt"), weights_only=False)
        random.shuffle(dist_tr)

        if a.rl_iter <= 1 or a.force_pre_val:
            v4_pre = eval_val_v3(model, va4["input_ids"], va4["labels"], max_n=10, max_k=3)
            v16_pre = eval_val_v3(model, va16["input_ids"], va16["labels"], max_n=6, max_k=3)
            dv_pre = eval_distill_val(model, dist_va, max_n=10)
            print(
                f"  [Pre-Iter{a.rl_iter} VAL4 ] Base/K1={v4_pre['nll'][1]:.4f} K2={v4_pre['nll'][2]:.4f}({v4_pre['nll'][2]-v4_pre['nll'][1]:+.4f}) "
                f"K3={v4_pre['nll'][3]:.4f}({v4_pre['nll'][3]-v4_pre['nll'][1]:+.4f}) | g_in={v4_pre['g_in_k3']:.3f} g_out={v4_pre['g_out_k3']:.3f}",
                flush=True,
            )
            print(
                f"  [Pre-Iter{a.rl_iter} VAL16] Base/K1={v16_pre['nll'][1]:.4f} K2={v16_pre['nll'][2]:.4f}({v16_pre['nll'][2]-v16_pre['nll'][1]:+.4f}) "
                f"K3={v16_pre['nll'][3]:.4f}({v16_pre['nll'][3]-v16_pre['nll'][1]:+.4f}) | DISTV KL: K1={dv_pre['kl_k1']:.4f}->K3={dv_pre['kl_k3']:.4f}",
                flush=True,
            )
        else:
            print(f"  [Pre-Iter{a.rl_iter} VAL] Skipped (identical to Iter {a.rl_iter - 1} Post-VAL; pass --force_pre_val to run).", flush=True)

    # Merged RefLogP-cur + RefLogP-S2A (sharing Frozen Encoder + Base K=1 ONCE) + CPU Pinned (h0, h1) Cache
    t_ref = time.time()
    same_as_s2a = os.path.realpath(a.init_ckpt) == os.path.realpath(a.s2a_ref_ckpt)
    cur_sd_gpu = None
    s2a_sd_gpu = None
    if not same_as_s2a:
        cur_sd_gpu = model.get_trainable_state_gpu()
        model.load_loopus_checkpoint(a.s2a_ref_ckpt)
        s2a_sd_gpu = model.get_trainable_state_gpu()
        model.load_trainable_state_gpu(cur_sd_gpu)
        print(
            f"  [RefLogP-Merged] Loaded Stage 2A ref ({os.path.basename(a.s2a_ref_ckpt)}) into GPU snapshot (~150 MB) "
            f"for zero-duplicate Enc+BaseK1 RefLogP!",
            flush=True,
        )

    cache_h01_enabled = not a.no_cache_h01
    cached_h01_bytes = 0
    max_cache_bytes = int(a.max_cache_h01_gb * 1e9)
    n_h01_cached = 0

    model.eval()
    n_cached = 0
    for g in active_groups:
        for t in g["trajs"]:
            ids = torch.tensor([t["full_ids"]], dtype=torch.long, device="cuda")
            est_bytes = 2 * len(t["full_ids"]) * 8192 * 2
            do_cache_this = cache_h01_enabled and (cached_h01_bytes + est_bytes <= max_cache_bytes)
            refs = model.compute_rltt_ref_logps_and_cache(
                ids,
                resp_start=t["resp_start"],
                num_loops=3,
                s2a_sd_gpu=s2a_sd_gpu,
                cur_sd_gpu=cur_sd_gpu,
                cache_h01=do_cache_this,
            )
            t["base_logp"] = refs["base_logp"]
            t["old_logp_k2"] = refs["old_logp_k2"]
            t["old_logp_k3"] = refs["old_logp_k3"]
            if same_as_s2a:
                t["s2a_logp_k2"] = refs["old_logp_k2"]
                t["s2a_logp_k3"] = refs["old_logp_k3"]
            else:
                t["s2a_logp_k2"] = refs["s2a_logp_k2"]
                t["s2a_logp_k3"] = refs["s2a_logp_k3"]
            if do_cache_this and "h0_cpu" in refs:
                t["h0_cpu"] = refs["h0_cpu"]
                t["h1_cpu"] = refs["h1_cpu"]
                cached_h01_bytes += est_bytes
                n_h01_cached += 1
            del ids, refs
            n_cached += 1
            if n_cached % 50 == 0 or n_cached == n_trajs:
                print(
                    f"  [RefLogP-Merged] {n_cached}/{n_trajs} cached ({time.time()-t_ref:.1f}s) | "
                    f"(h0,h1) pinned RAM: {n_h01_cached}/{n_cached} ({cached_h01_bytes/1e9:.1f} GB)",
                    flush=True,
                )
    del cur_sd_gpu, s2a_sd_gpu
    torch.cuda.empty_cache()

    param_groups = [
        {"params": gate_params, "lr": a.lr_gate, "weight_decay": 0.01},
        {"params": lora_params, "lr": a.lr_lora, "weight_decay": 0.01},
    ]
    if router_params:
        param_groups.append({"params": router_params, "lr": a.lr_router, "weight_decay": 0.01})
    opt = torch.optim.AdamW(param_groups, betas=(0.9, 0.95))

    os.makedirs(os.path.dirname(os.path.abspath(a.log_path)), exist_ok=True)
    log_f = open(a.log_path, "a", encoding="utf-8")
    model.train()
    torch.cuda.reset_peak_memory_stats()

    global_step = dp_ptr = 0
    use_sel_ckpt = not a.no_selective_ckpt
    prefetch_stream = torch.cuda.Stream()

    for ep in range(1, a.epochs + 1):
        order = list(range(len(active_groups)))
        random.shuffle(order)
        for b_start in range(0, len(order), a.groups_per_step):
            b_indices = order[b_start : b_start + a.groups_per_step]
            batch_trajs = [t for gi in b_indices for t in active_groups[gi]["trajs"]]
            if not batch_trajs:
                continue

            ts = time.time()
            opt.zero_grad(set_to_none=True)
            step_loss = 0.0
            n_b = float(len(batch_trajs))
            ratios_k3, clips_k3, kls_s2a, kls_eb, gins, gouts, dgains = [], [], [], [], [], [], []
            batch_tot_toks = 0

            def _prefetch(traj):
                if "h0_cpu" not in traj:
                    return None, None, None
                with torch.cuda.stream(prefetch_stream):
                    h0_g = traj["h0_cpu"].to("cuda", non_blocking=True)
                    h1_g = traj["h1_cpu"].to("cuda", non_blocking=True)
                    ev = torch.cuda.Event()
                    ev.record(prefetch_stream)
                return h0_g, h1_g, ev

            next_pref = _prefetch(batch_trajs[0]) if batch_trajs else (None, None, None)
            for t_idx, t in enumerate(batch_trajs):
                cur_h0, cur_h1, cur_ev = next_pref
                if cur_ev is not None:
                    torch.cuda.current_stream().wait_event(cur_ev)
                if t_idx + 1 < len(batch_trajs):
                    next_pref = _prefetch(batch_trajs[t_idx + 1])
                else:
                    next_pref = (None, None, None)

                ids = torch.tensor([t["full_ids"]], dtype=torch.long, device="cuda")
                batch_tot_toks += t["L_resp"]
                st = model.forward_train_v3_rltt_grpo(
                    input_ids=ids,
                    resp_start=t["resp_start"],
                    advantage=t["advantage"],
                    base_logp=t["base_logp"],
                    old_logp_k2=t["old_logp_k2"],
                    old_logp_k3=t["old_logp_k3"],
                    s2a_logp_k2=t["s2a_logp_k2"],
                    s2a_logp_k3=t["s2a_logp_k3"],
                    num_loops=3,
                    clip_low=a.clip_low,
                    clip_high=a.clip_high,
                    kl_s2a_coef=a.kl_s2a_coef,
                    kl_easy_base_coef=a.kl_easy_base_coef,
                    depth_inc_coef=a.depth_inc_coef,
                    k2_weight=a.k2_weight,
                    cached_h0=cur_h0,
                    cached_h1=cur_h1,
                    selective_ckpt=use_sel_ckpt,
                )
                scaled_loss = st["loss_mean_tensor"] / n_b
                scaled_loss.backward()
                step_loss += float(scaled_loss.detach().item())
                ratios_k3.append(st["mean_ratio_k3"])
                clips_k3.append(st["clip_frac_k3"])
                kls_s2a.append(st["kl_s2a_k3"])
                kls_eb.append(st["kl_easy_base_k3"])
                gins.append(st["g_in_k3"])
                gouts.append(st["g_out_k3"])
                dgains.append(st["depth_gain_k23"])
                del ids, st, scaled_loss, cur_h0, cur_h1, cur_ev

            dist_kl_val = 0.0
            if a.distill_replay_every > 0 and ((global_step + 1) % a.distill_replay_every == 0) and dist_tr:
                dp = dist_tr[dp_ptr % len(dist_tr)]
                dp_ptr += 1
                l_ids = torch.tensor([dp["long_ids"]], dtype=torch.long, device="cuda")
                c_ids = torch.tensor([dp["compact_ids"]], dtype=torch.long, device="cuda")
                c_lbl = torch.tensor([dp["compact_labels"]], dtype=torch.long, device="cuda")
                res_d = model.forward_train_v3_distill_pair(
                    long_ids=l_ids, long_ans_start=dp["long_ans_start"],
                    compact_ids=c_ids, compact_labels=c_lbl, compact_ans_start=dp["compact_ans_start"],
                    ans_len=dp["ans_len"], num_loops=3,
                    distill_coef=0.35, distill_temp=1.5, kl_coef=0.05,
                )
                (res_d["loss"] * a.distill_replay_weight).backward()
                dist_kl_val = res_d["distill_loss"]
                del l_ids, c_ids, c_lbl, res_d

            gn = torch.nn.utils.clip_grad_norm_(model.trainable_parameters(), 1.0).item()
            opt.step()
            with torch.no_grad():
                model.step_embed.weight[0].zero_()

            global_step += 1
            dt = time.time() - ts
            peak = torch.cuda.max_memory_allocated() / 1e9
            rec = {
                "rl_iter": a.rl_iter, "epoch": ep, "step": global_step,
                "n_groups": len(b_indices), "n_trajs": len(batch_trajs),
                "resp_toks": batch_tot_toks,
                "loss": round(step_loss, 5), "ratio_k3": round(statistics.mean(ratios_k3), 4),
                "clip_k3": round(statistics.mean(clips_k3), 4), "kl_s2a": round(statistics.mean(kls_s2a), 5),
                "kl_easy_base": round(statistics.mean(kls_eb), 5),
                "dist_replay_kl": round(dist_kl_val, 4),
                "g_in": round(statistics.mean(gins), 4), "g_out": round(statistics.mean(gouts), 4),
                "depth_gain_k23": round(statistics.mean(dgains), 5),
                "gn": round(gn, 4), "peak_gb": round(peak, 2), "dt": round(dt, 1),
            }
            log_f.write(json.dumps(rec) + "\n")
            log_f.flush()
            d_str = f" distR={dist_kl_val:.3f}" if dist_kl_val > 0 else ""
            print(
                f"[RLTTv2-I{a.rl_iter} E{ep} S{global_step:2d}] loss={rec['loss']:+.4f} ratio={rec['ratio_k3']:.4f} "
                f"clip={100*rec['clip_k3']:4.1f}% klS2A={rec['kl_s2a']:.4f} klEB={rec['kl_easy_base']:.4f} "
                f"dK23={rec['depth_gain_k23']:+.4f} g=({rec['g_in']:.3f},{rec['g_out']:.3f}){d_str} "
                f"gn={rec['gn']:.3f} tok={batch_tot_toks:5d} {dt:4.1f}s peak={peak:.1f}GB",
                flush=True,
            )

    # Free pinned (h0, h1) cache before post-update VAL
    for g in active_groups:
        for t in g["trajs"]:
            t.pop("h0_cpu", None)
            t.pop("h1_cpu", None)

    meta = {
        "stage": "stage2b_rltt_grpo_v2",
        "rl_iter": a.rl_iter,
        "steps_in_iter": global_step,
        "active_groups": len(active_groups),
        "n_trajs": n_trajs,
        "val_4k_pre": v4_pre,
        "val_16k_pre": v16_pre,
        "distill_val_pre": dv_pre,
        "wall_min": round((time.time() - t_all) / 60.0, 2),
    }
    if va4 is not None and va16 is not None:
        torch.cuda.empty_cache()
        v4_post = eval_val_v3(model, va4["input_ids"], va4["labels"], max_n=10, max_k=3)
        v16_post = eval_val_v3(model, va16["input_ids"], va16["labels"], max_n=6, max_k=3)
        dv_post = eval_distill_val(model, dist_va, max_n=10) if dist_va else None
        meta["val_4k_post"] = v4_post
        meta["val_16k_post"] = v16_post
        meta["distill_val_post"] = dv_post
        print(
            f"  [Post-Iter{a.rl_iter} VAL4 ] Base/K1={v4_post['nll'][1]:.4f} K2={v4_post['nll'][2]:.4f}({v4_post['nll'][2]-v4_post['nll'][1]:+.4f}) "
            f"K3={v4_post['nll'][3]:.4f}({v4_post['nll'][3]-v4_post['nll'][1]:+.4f}) | g_in={v4_post['g_in_k3']:.3f} g_out={v4_post['g_out_k3']:.3f}",
            flush=True,
        )
        dv_s = f" | DISTV KL: K1={dv_post['kl_k1']:.4f}->K3={dv_post['kl_k3']:.4f}" if dv_post else ""
        print(
            f"  [Post-Iter{a.rl_iter} VAL16] Base/K1={v16_post['nll'][1]:.4f} K2={v16_post['nll'][2]:.4f}({v16_post['nll'][2]-v16_post['nll'][1]:+.4f}) "
            f"K3={v16_post['nll'][3]:.4f}({v16_post['nll'][3]-v16_post['nll'][1]:+.4f}){dv_s}",
            flush=True,
        )

    os.makedirs(os.path.dirname(os.path.abspath(a.out_ckpt)), exist_ok=True)
    model.save_loopus_checkpoint(a.out_ckpt, meta=meta)
    if a.latest_ckpt:
        model.save_loopus_checkpoint(a.latest_ckpt, meta=meta)
    log_f.write(json.dumps({"summary": meta}) + "\n")
    log_f.close()
    print(f"[RLTT-v2 Iter {a.rl_iter}] DONE in {(time.time()-t_all)/60:.1f} min -> {a.out_ckpt}", flush=True)


if __name__ == "__main__":
    main()
