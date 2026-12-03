"""Stage 2 Analytical Rao-Blackwellized GRPO (V2-RLVR) for LoopUS on multiple-choice STEM JSONL datasets."""
import argparse
import json
import math
import os
import random
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import torch
from transformers import AutoTokenizer
from fp8_linear import load_qwen35_text_fp8
from loopus_model import LoopUSConfig, LoopUSQwen35

DIRECT_SUFFIX = "\n\nRespond with ONLY the single capital option letter inside \\boxed{X}."
LETTERS = list("ABCDEFGHIJKLMNOPQRSTUVWXYZ")


def encode_rlvr_item(tok, item: dict, letter_ids: list[int]):
    msgs = [
        {"role": "user", "content": item["prompt"] + DIRECT_SUFFIX},
        {"role": "assistant", "content": "\\boxed{"},
    ]
    prompt = tok.apply_chat_template(
        msgs, tokenize=False, add_generation_prompt=False,
        continue_final_message=True, enable_thinking=False,
    )
    ids = tok.encode(prompt, add_special_tokens=False)
    n_opts = int(item.get("num_options", 10))
    opt_ids = letter_ids[:n_opts]
    gold_idx = LETTERS.index(item["answer"])
    return ids, opt_ids, gold_idx


@torch.no_grad()
def eval_rlvr_dev(model: LoopUSQwen35, dev_encoded: list, max_k: int = 4):
    model.eval()
    hits = {k: 0 for k in range(0, max_k + 1)}
    lps = {k: 0.0 for k in range(0, max_k + 1)}
    n = len(dev_encoded)
    for ids, opt_ids, gold_idx in dev_encoded:
        inp = torch.tensor([ids], device="cuda", dtype=torch.long)
        opt_t = torch.tensor(opt_ids, device="cuda", dtype=torch.long)
        logits = model.forward_eval_all_k(inp, max_k=max_k, include_base_ref=True)
        for k in range(0, max_k + 1):
            ol = logits[k][0, opt_t]
            lp = torch.log_softmax(ol, dim=-1)
            hits[k] += int(lp.argmax().item() == gold_idx)
            lps[k] += float(lp[gold_idx].item())
    model.train()
    return {
        "acc": {k: hits[k] / n for k in range(0, max_k + 1)},
        "lp": {k: lps[k] / n for k in range(0, max_k + 1)},
        "n": n,
    }


def main():
    ap = argparse.ArgumentParser(description="Stage 2 Analytical GRPO (V2-RLVR) for LoopUS")
    ap.add_argument("--model_dir", type=str, required=True)
    ap.add_argument("--init_ckpt", type=str, required=True, help="Stage 1 LoopUS SFT checkpoint (.pt)")
    ap.add_argument("--rlvr_jsonl", type=str, required=True, help="JSONL with keys `prompt`, `answer`, optional `num_options`")
    ap.add_argument("--replay_4k_pt", type=str, default="", help="Optional 4k SFT tensor (.pt) for interleaved CoT replay")
    ap.add_argument("--output_dir", type=str, default="./outputs/loopus_v2_rlvr")
    ap.add_argument("--steps", type=int, default=200)
    ap.add_argument("--batch_size", type=int, default=8)
    ap.add_argument("--replay_every", type=int, default=5)
    ap.add_argument("--dev_size", type=int, default=200)
    ap.add_argument("--lr_gate", type=float, default=1.0e-4)
    ap.add_argument("--lr_lora", type=float, default=5.0e-5)
    ap.add_argument("--kl_coef", type=float, default=0.05)
    ap.add_argument("--seed", type=int, default=42)
    a = ap.parse_args()

    random.seed(a.seed)
    torch.manual_seed(a.seed)

    tok = AutoTokenizer.from_pretrained(a.model_dir)
    letter_ids = [tok.encode(ch, add_special_tokens=False)[0] for ch in LETTERS]

    base = load_qwen35_text_fp8(a.model_dir, device="cuda")
    ckpt_cfg = torch.load(a.init_ckpt, map_location="cpu", weights_only=True)["config"]
    model = LoopUSQwen35(base, LoopUSConfig(**ckpt_cfg))
    model.load_loopus_checkpoint(a.init_ckpt)

    gate_params = [p for n, p in model.named_parameters() if p.requires_grad and n.startswith(("in_gate.", "out_gate.", "step_embed."))]
    lora_params = [p for n, p in model.named_parameters() if p.requires_grad and "lora_" in n]

    raw = [json.loads(l) for l in open(a.rlvr_jsonl, encoding="utf-8")]
    dev_n = min(a.dev_size, max(20, len(raw) // 10))
    tr_enc = [encode_rlvr_item(tok, it, letter_ids) for it in raw[:-dev_n]]
    dv_enc = [encode_rlvr_item(tok, it, letter_ids) for it in raw[-dev_n:]]
    tr_enc = [x for x in tr_enc if len(x[0]) <= 2048]
    dv_enc = [x for x in dv_enc if len(x[0]) <= 2048]
    print(f"[V2-RLVR] Encoded train={len(tr_enc)}, internal_dev={len(dv_enc)}", flush=True)

    tr4 = torch.load(a.replay_4k_pt, weights_only=True) if (a.replay_4k_pt and os.path.exists(a.replay_4k_pt)) else None
    os.makedirs(a.output_dir, exist_ok=True)
    log_f = open(os.path.join(a.output_dir, "rlvr_log.jsonl"), "w")

    opt = torch.optim.AdamW(
        [
            {"params": gate_params, "lr": a.lr_gate, "weight_decay": 0.01},
            {"params": lora_params, "lr": a.lr_lora, "weight_decay": 0.01},
        ],
        betas=(0.9, 0.95),
    )
    warm = max(5, int(0.08 * a.steps))

    def lr_fn(step):
        if step < warm:
            return float(step + 1) / warm
        prog = (step - warm) / max(1, a.steps - warm)
        return 0.1 + 0.9 * 0.5 * (1.0 + math.cos(math.pi * prog))

    sched = torch.optim.lr_scheduler.LambdaLR(opt, lr_fn)
    dev0 = eval_rlvr_dev(model, dv_enc, max_k=4)
    print(f"[RLVR Step 0 DEV n={dev0['n']}] Base={100*dev0['acc'][0]:.2f}% K1={100*dev0['acc'][1]:.2f}% K3={100*dev0['acc'][3]:.2f}%", flush=True)
    best_score = dev0["acc"][3] + 0.05 * dev0["lp"][3]

    ptr = 0
    rep_ptr = 0
    t_all = time.time()
    for step in range(1, a.steps + 1):
        ts = time.time()
        opt.zero_grad(set_to_none=True)
        acc_loss = ref_hit = k1_hit = k3_hit = 0.0
        for _ in range(a.batch_size):
            if ptr >= len(tr_enc):
                random.shuffle(tr_enc)
                ptr = 0
            ids, opt_ids, gold_idx = tr_enc[ptr]
            ptr += 1
            res = model.forward_train_v2_rlvr(
                torch.tensor([ids], device="cuda", dtype=torch.long),
                torch.tensor(opt_ids, device="cuda", dtype=torch.long),
                gold_idx, num_loops=3, kl_coef=a.kl_coef, prog_coef=0.40, rank_coef=0.30,
            )
            (res["loss"] / a.batch_size).backward()
            acc_loss += res["loss"].item() / a.batch_size
            ref_hit += res["ref_correct"] / a.batch_size
            k1_hit += res["step_acc"][1] / a.batch_size
            k3_hit += res["step_acc"][3] / a.batch_size

        if tr4 is not None and step % a.replay_every == 0:
            ri = rep_ptr % tr4["input_ids"].shape[0]
            rep_ptr += 1
            r_res = model.forward_train_v2_sft(
                tr4["input_ids"][ri : ri + 1].cuda(),
                tr4["labels"][ri : ri + 1].cuda(),
                num_loops=3, hard_frac=0.25, hard_boost=3.0, margin=0.03, margin_coef=0.4, kl_coef=0.08,
            )
            (0.25 * r_res["loss"]).backward()

        gn = torch.nn.utils.clip_grad_norm_(model.trainable_parameters(), 1.0).item()
        opt.step()
        sched.step()

        if step % 10 == 0 or step == 1:
            print(
                f"[V2-RLVR {step:3d}/{a.steps}] loss={acc_loss:.4f} "
                f"acc(Ref={100*ref_hit:.0f}% K1={100*k1_hit:.0f}% K3={100*k3_hit:.0f}%) "
                f"gn={gn:.3f} {time.time()-ts:.1f}s",
                flush=True,
            )
        rec = {"step": step, "loss": acc_loss, "ref_hit": ref_hit, "k1_hit": k1_hit, "k3_hit": k3_hit}
        if step % 40 == 0 or step == a.steps:
            dv = eval_rlvr_dev(model, dv_enc, max_k=4)
            print(
                f"  >>> [DEV @ {step}] Base={100*dv['acc'][0]:.2f}% K1={100*dv['acc'][1]:.2f}% "
                f"K3={100*dv['acc'][3]:.2f}% K4={100*dv['acc'][4]:.2f}%",
                flush=True,
            )
            rec["dev"] = dv
            score = dv["acc"][3] + 0.05 * dv["lp"][3]
            if score > best_score:
                best_score = score
                model.save_loopus_checkpoint(os.path.join(a.output_dir, "v2_rlvr_best.pt"), meta={"step": step, "dev": dv})
        log_f.write(json.dumps(rec) + "\n")
        log_f.flush()

    model.save_loopus_checkpoint(os.path.join(a.output_dir, "v2_rlvr_final.pt"), meta={"steps": a.steps, "wall_min": (time.time() - t_all) / 60.0})
    log_f.close()
    print(f"[V2-RLVR] Finished in {(time.time()-t_all)/60:.1f} min! Saved to {a.output_dir}")


if __name__ == "__main__":
    main()
