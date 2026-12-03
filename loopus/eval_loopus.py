"""Evaluate LoopUS checkpoints across Base_K1, K=1..max_k, and LoopCD-Logits on MC JSONL benchmarks."""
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


def mcnemar_exact(b: int, c: int) -> float:
    n = b + c
    if n == 0:
        return 1.0
    k = min(b, c)
    return min(1.0, sum(math.comb(n, i) for i in range(k + 1)) * (0.5 ** n) * 2.0)


def paired_ci(base_ok, arm_ok, n_boot=2000):
    rng = random.Random(0)
    n = len(base_ok)
    diffs = [a - b for b, a in zip(base_ok, arm_ok)]
    samples = sorted(sum(diffs[rng.randrange(n)] for _ in range(n)) / n for _ in range(n_boot))
    return samples[int(0.025 * n_boot)], samples[int(0.975 * n_boot)]


@torch.no_grad()
def score_dataset(model: LoopUSQwen35, tok, data_path: str, name: str, max_k: int = 4, limit: int = 0):
    items = [json.loads(l) for l in open(data_path, encoding="utf-8")]
    if limit > 0:
        items = items[:limit]
    letter_ids = [tok.encode(ch, add_special_tokens=False)[0] for ch in LETTERS]
    letter_ids_t = torch.tensor(letter_ids, device="cuda", dtype=torch.long)
    ch_to_idx = {ch: i for i, ch in enumerate(LETTERS)}

    include_base = model.cfg.share_lora_k1
    variants = (["Base_K1"] if include_base else []) + [f"K{k}" for k in range(1, max_k + 1)] + [
        f"LoopCD_K{k}_w{w}" for k in (2, 3, 4) if k <= max_k for w in (0.5, 1.0)
    ]
    ref_key = "Base_K1" if include_base else "K1"
    per_var = {v: {"ok": [], "lp": []} for v in variants}

    t0 = time.time()
    for idx, it in enumerate(items):
        msgs = [
            {"role": "user", "content": it["prompt"] + DIRECT_SUFFIX},
            {"role": "assistant", "content": "\\boxed{"},
        ]
        prompt = tok.apply_chat_template(
            msgs, tokenize=False, add_generation_prompt=False,
            continue_final_message=True, enable_thinking=False,
        )
        inp = tok(prompt, return_tensors="pt").input_ids.cuda()
        logits_by_k = model.forward_eval_all_k(inp, max_k=max_k, include_base_ref=include_base)
        gold_idx = ch_to_idx[it["answer"]]

        opt_l = {k: logits_by_k[k][0, letter_ids_t] for k in logits_by_k}
        eval_logits = {}
        if include_base:
            eval_logits["Base_K1"] = opt_l[0]
        for k in range(1, max_k + 1):
            eval_logits[f"K{k}"] = opt_l[k]
        for k in (2, 3, 4):
            if k <= max_k:
                for w in (0.5, 1.0):
                    eval_logits[f"LoopCD_K{k}_w{w}"] = opt_l[k] + w * (opt_l[k] - opt_l[1])

        for v, lvec in eval_logits.items():
            logp = torch.log_softmax(lvec, dim=-1)
            pred_idx = int(logp.argmax().item())
            per_var[v]["ok"].append(int(pred_idx == gold_idx))
            per_var[v]["lp"].append(float(logp[gold_idx].item()))

        if (idx + 1) % 100 == 0 or idx + 1 == len(items):
            dt = time.time() - t0
            r_acc = 100 * sum(per_var[ref_key]["ok"]) / (idx + 1)
            k1_acc = 100 * sum(per_var["K1"]["ok"]) / (idx + 1)
            k3_acc = 100 * sum(per_var[f"K{min(3, max_k)}"]["ok"]) / (idx + 1)
            print(f"[{name}] {idx+1}/{len(items)} ({dt:.1f}s) {ref_key}={r_acc:.2f}% K1={k1_acc:.2f}% K3={k3_acc:.2f}%", flush=True)

    def _summarize(per_var_dict, n_items, ref_k, label):
        r_ok = per_var_dict[ref_k]["ok"]
        r_lp = sum(per_var_dict[ref_k]["lp"]) / n_items
        print(f"\n=== {label} (n={n_items}, ref={ref_k}) ===")
        print(f"{'Variant':>16} | {'Acc':>15} | {'Δ vs Ref':>8} | {'95% CI':>15} | {'B/A':>7} | {'p':>6} | {'Δlp':>8}")
        print("-" * 92)
        summary = {}
        for v in per_var_dict:
            ok = per_var_dict[v]["ok"]
            acc = sum(ok) / n_items
            lp = sum(per_var_dict[v]["lp"]) / n_items
            acc_s = f"{sum(ok):4d}/{n_items:4d} ({100*acc:5.2f}%)"
            if v == ref_k:
                print(f"{v:>16} | {acc_s} | {'—':>8} | {'—':>15} | {'—':>7} | {'—':>6} | {lp:8.4f}")
                summary[v] = {"correct": sum(ok), "n": n_items, "acc": acc, "gold_lp": lp}
            else:
                b_only = sum(1 for b, a in zip(r_ok, ok) if b == 1 and a == 0)
                a_only = sum(1 for b, a in zip(r_ok, ok) if b == 0 and a == 1)
                delta = (sum(ok) - sum(r_ok)) / n_items
                lo, hi = paired_ci(r_ok, ok)
                pv = mcnemar_exact(b_only, a_only)
                print(
                    f"{v:>16} | {acc_s} | {100*delta:+7.2f}% | [{100*lo:+5.2f}%, {100*hi:+5.2f}%] | "
                    f"{b_only:3d}/{a_only:<3d} | {pv:6.3f} | {lp - r_lp:+8.4f}"
                )
                summary[v] = {
                    "correct": sum(ok), "n": n_items, "acc": acc, "delta": delta,
                    "ci95": [lo, hi], "b_only": b_only, "a_only": a_only,
                    "mcnemar_p": pv, "gold_lp": lp, "delta_lp": lp - r_lp,
                }
        return summary

    n = len(items)
    out_summary = _summarize(per_var, n, ref_key, name)
    out_vs_k1 = _summarize({k: v for k, v in per_var.items() if k != "Base_K1"}, n, "K1", f"{name} [Pure Depth vs K1]") if ref_key == "Base_K1" else None
    return out_summary, out_vs_k1


def main():
    ap = argparse.ArgumentParser(description="Evaluate LoopUS checkpoint on multiple-choice JSONL benchmarks")
    ap.add_argument("--model_dir", type=str, required=True)
    ap.add_argument("--ckpt", type=str, required=True)
    ap.add_argument("--datasets", type=str, nargs="+", required=True, help="JSONL files with keys `prompt` and `answer` (A..Z)")
    ap.add_argument("--out", type=str, required=True)
    ap.add_argument("--max_k", type=int, default=4)
    ap.add_argument("--limit", type=int, default=0)
    a = ap.parse_args()

    tok = AutoTokenizer.from_pretrained(a.model_dir)
    base = load_qwen35_text_fp8(a.model_dir, device="cuda")
    ckpt_meta = torch.load(a.ckpt, map_location="cpu", weights_only=True)["config"]
    model = LoopUSQwen35(base, LoopUSConfig(**ckpt_meta))
    model.load_loopus_checkpoint(a.ckpt)
    model.eval()

    results = {}
    for dp in a.datasets:
        name = Path(dp).stem
        s_base, s_k1 = score_dataset(model, tok, dp, name, max_k=a.max_k, limit=a.limit)
        results[name] = {"vs_ref": s_base, "pure_depth_vs_k1": s_k1}

    os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
    with open(a.out, "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2)
    print(f"Saved evaluation results to {a.out}")


if __name__ == "__main__":
    main()
