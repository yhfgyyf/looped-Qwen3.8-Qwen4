"""Stage 2B (RLTT-GRPO v2): Balanced Dr.GRPO + Stage 2A Reference KL + Cross-Length Self-Distillation Replay.

Portable trainer for `Qwen4-35B-A3B-FP8` decoupled LoopUS-v3 (`share_lora_k1=False`):
  1. Dr.GRPO Per-Trajectory Mean Normalization + Zero-Sum Group Recentering:
     Guarantees exact 1.000x Pos/Neg gradient mass balance regardless of truncated failure length.
  2. Dual-Anchor Trust-Region KL:
     - `kl_s2a_coef=0.03`: Schulman k3 KL to the frozen Stage 2A policy (preserves learned loop depth & gates).
     - `kl_easy_base_coef=0.01`: Base KL ONLY on easy syntax tokens (`-base_logp < 0.15`), never pulling hard
       reasoning tokens back toward K=1.
  3. Multi-Depth Credit Assignment (`0.75 * K=3 + 0.25 * K=2`) + Hard-Token Depth-Increment Guidance
     + optional lightweight Cross-Length Self-Distillation Replay Anchor (`1` pair every `4` RL steps).
"""
import argparse
import json
import os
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
    ap.add_argument("--epochs", type=int, default=2)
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
            active_groups.append({"id": g["id"], "trajs": trajs})

    n_trajs = sum(len(g["trajs"]) for g in active_groups)
    print(
        f"[RLTT-v2 Iter {a.rl_iter}] Loaded {len(active_groups)}/{len(raw_groups)} active groups ({n_trajs} trajs) "
        f"| Dr.GRPO NEG/POS mass ratio = {neg_mass/max(1e-6,pos_mass):.4f}x",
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
    if a.pack_dir and os.path.isdir(a.pack_dir):
        va4 = torch.load(os.path.join(a.pack_dir, "val_4k.pt"), weights_only=True)
        va16 = torch.load(os.path.join(a.pack_dir, "val_16k.pt"), weights_only=True)
        dist_tr = torch.load(os.path.join(a.pack_dir, "distill_pairs_train.pt"), weights_only=False)
        dist_va = torch.load(os.path.join(a.pack_dir, "distill_pairs_val.pt"), weights_only=False)
        random.shuffle(dist_tr)

    # Pre-compute exact PyTorch reference logps (Base K=1, current theta_old, and frozen Stage 2A ref)
    same_as_s2a = os.path.realpath(a.init_ckpt) == os.path.realpath(a.s2a_ref_ckpt)
    model.eval()
    for g in active_groups:
        for t in g["trajs"]:
            ids = torch.tensor([t["full_ids"]], dtype=torch.long, device="cuda")
            refs = model.compute_rltt_ref_logps(ids, resp_start=t["resp_start"], num_loops=3)
            t["base_logp"] = refs["base_logp"]
            t["old_logp_k2"] = refs["old_logp_k2"]
            t["old_logp_k3"] = refs["old_logp_k3"]
            if same_as_s2a:
                t["s2a_logp_k2"] = refs["old_logp_k2"]
                t["s2a_logp_k3"] = refs["old_logp_k3"]
            del ids

    if not same_as_s2a:
        model.load_loopus_checkpoint(a.s2a_ref_ckpt)
        model.eval()
        for g in active_groups:
            for t in g["trajs"]:
                ids = torch.tensor([t["full_ids"]], dtype=torch.long, device="cuda")
                refs_s2a = model.compute_rltt_ref_logps(ids, resp_start=t["resp_start"], num_loops=3)
                t["s2a_logp_k2"] = refs_s2a["old_logp_k2"]
                t["s2a_logp_k3"] = refs_s2a["old_logp_k3"]
                del ids
        model.load_loopus_checkpoint(a.init_ckpt)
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
            ratios_k3, clips_k3, kls_s2a, kls_eb, gins, gouts = [], [], [], [], [], []
            batch_tot_toks = 0

            for t in batch_trajs:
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
                del ids, st, scaled_loss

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
                del l_ids, c_ids, c_lbl, res_d

            gn = torch.nn.utils.clip_grad_norm_(model.trainable_parameters(), 1.0).item()
            opt.step()
            with torch.no_grad():
                model.step_embed.weight[0].zero_()

            global_step += 1
            rec = {
                "rl_iter": a.rl_iter, "epoch": ep, "step": global_step,
                "loss": round(step_loss, 5), "ratio_k3": round(statistics.mean(ratios_k3), 4),
                "clip_k3": round(statistics.mean(clips_k3), 4), "kl_s2a": round(statistics.mean(kls_s2a), 5),
                "kl_easy_base": round(statistics.mean(kls_eb), 5),
                "g_in": round(statistics.mean(gins), 4), "g_out": round(statistics.mean(gouts), 4),
                "gn": round(gn, 4), "resp_toks": batch_tot_toks, "dt": round(time.time() - ts, 1),
            }
            log_f.write(json.dumps(rec) + "\n")
            log_f.flush()
            print(
                f"[RLTTv2-I{a.rl_iter} E{ep} S{global_step:2d}] loss={rec['loss']:+.4f} ratio={rec['ratio_k3']:.4f} "
                f"clip={100*rec['clip_k3']:4.1f}% klS2A={rec['kl_s2a']:.4f} g=({rec['g_in']:.3f},{rec['g_out']:.3f}) gn={rec['gn']:.3f}",
                flush=True,
            )

    meta = {"stage": "stage2b_rltt_grpo_v2", "rl_iter": a.rl_iter, "steps": global_step, "wall_min": round((time.time() - t_all) / 60.0, 2)}
    if va4 is not None and va16 is not None:
        torch.cuda.empty_cache()
        meta["val_4k"] = eval_val_v3(model, va4["input_ids"], va4["labels"], max_n=10, max_k=3)
        meta["val_16k"] = eval_val_v3(model, va16["input_ids"], va16["labels"], max_n=6, max_k=3)
        if dist_va:
            meta["distill_val"] = eval_distill_val(model, dist_va, max_n=10)

    os.makedirs(os.path.dirname(os.path.abspath(a.out_ckpt)), exist_ok=True)
    model.save_loopus_checkpoint(a.out_ckpt, meta=meta)
    if a.latest_ckpt:
        model.save_loopus_checkpoint(a.latest_ckpt, meta=meta)
    log_f.close()
    print(f"[RLTT-v2 Iter {a.rl_iter}] DONE -> {a.out_ckpt}", flush=True)


if __name__ == "__main__":
    main()
