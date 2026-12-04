"""Evaluate Qwen4-35B-A3B-FP8 LoopUS across Base_K1 and K=1..max_k on multiple-choice JSONL benchmarks."""
import argparse
import json
import math
import os
import random
import time

import torch
from transformers import AutoTokenizer

from .fp8_cpu_ngram import load_qwen4_text_fp8_cpu_ngram
from .loopus_model import LoopUSQwen4, Qwen4LoopUSConfig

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


def _to_id_list(x):
    return x["input_ids"] if isinstance(x, dict) else list(x)


@torch.no_grad()
def score_dataset(model: LoopUSQwen4, tok, data_path: str, name: str, max_k: int = 4, limit: int = 0):
    items = [json.loads(l) for l in open(data_path, encoding="utf-8")]
    if limit > 0:
        items = items[:limit]
    letter_ids = [tok.encode(ch, add_special_tokens=False)[0] for ch in LETTERS]
    letter_ids_t = torch.tensor(letter_ids, device="cuda", dtype=torch.long)
    ch_to_idx = {ch: i for i, ch in enumerate(LETTERS)}
    boxed_ids = tok.encode("\\boxed{", add_special_tokens=False)

    variants = ["Base_K1"] + [f"K{k}" for k in range(1, max_k + 1)]
    per_var = {v: {"ok": [], "lp": []} for v in variants}

    t0 = time.time()
    for idx, it in enumerate(items):
        msgs = [{"role": "user", "content": it["prompt"] + DIRECT_SUFFIX}]
        p_ids = _to_id_list(tok.apply_chat_template(msgs, tokenize=True, add_generation_prompt=True, enable_thinking=False))
        inp = torch.tensor([p_ids + boxed_ids], device="cuda", dtype=torch.long)
        logits_by_k = model.forward_eval_all_k(inp, max_k=max_k, include_base_ref=True)
        gold_idx = ch_to_idx[it["answer"]]

        opt_l = {k: logits_by_k[k][0, letter_ids_t] for k in logits_by_k}
        eval_logits = {"Base_K1": opt_l[0]}
        for k in range(1, max_k + 1):
            eval_logits[f"K{k}"] = opt_l[k]

        for v, lvec in eval_logits.items():
            logp = torch.log_softmax(lvec, dim=-1)
            pred_idx = int(logp.argmax().item())
            per_var[v]["ok"].append(int(pred_idx == gold_idx))
            per_var[v]["lp"].append(float(logp[gold_idx].item()))

        if (idx + 1) % 100 == 0 or (idx + 1) == len(items):
            dt = time.time() - t0
            b_acc = 100 * sum(per_var["Base_K1"]["ok"]) / (idx + 1)
            k1_acc = 100 * sum(per_var["K1"]["ok"]) / (idx + 1)
            k3_acc = 100 * sum(per_var.get("K3", per_var["K1"])["ok"]) / (idx + 1)
            print(f"[{name}] {idx+1}/{len(items)} ({dt:.1f}s) Base={b_acc:.2f}% K1={k1_acc:.2f}% K3={k3_acc:.2f}%", flush=True)

    def _summarize(pv, ref_key, label):
        n = len(items)
        ref_ok = pv[ref_key]["ok"]
        ref_lp = sum(pv[ref_key]["lp"]) / n
        print(f"\n=== {label} (n={n}, ref={ref_key}) ===")
        print(f"{'Variant':>12} | {'Acc':>15} | {'Δ vs Ref':>8} | {'95% CI':>15} | {'B/A':>7} | {'p':>6} | {'Δlp':>8}")
        print("-" * 86)
        out = {}
        for v in pv:
            ok = pv[v]["ok"]
            acc = sum(ok) / n
            lp = sum(pv[v]["lp"]) / n
            acc_s = f"{sum(ok):4d}/{n:4d} ({100*acc:5.2f}%)"
            if v == ref_key:
                print(f"{v:>12} | {acc_s} | {'—':>8} | {'—':>15} | {'—':>7} | {'—':>6} | {lp:8.4f}")
                out[v] = {"correct": sum(ok), "n": n, "acc": acc, "gold_lp": lp}
            else:
                b_only = sum(1 for b, a in zip(ref_ok, ok) if b == 1 and a == 0)
                a_only = sum(1 for b, a in zip(ref_ok, ok) if b == 0 and a == 1)
                delta = (sum(ok) - sum(ref_ok)) / n
                lo, hi = paired_ci(ref_ok, ok)
                pv_m = mcnemar_exact(b_only, a_only)
                print(f"{v:>12} | {acc_s} | {100*delta:+7.2f}% | [{100*lo:+5.2f}%, {100*hi:+5.2f}%] | {b_only:3d}/{a_only:<3d} | {pv_m:6.3f} | {lp - ref_lp:+8.4f}")
                out[v] = {
                    "correct": sum(ok), "n": n, "acc": acc, "delta": delta,
                    "ci95": [lo, hi], "b_only": b_only, "a_only": a_only,
                    "mcnemar_p": pv_m, "gold_lp": lp, "delta_lp": lp - ref_lp,
                }
        return out

    s_base = _summarize(per_var, "Base_K1", name)
    s_k1 = _summarize({k: v for k, v in per_var.items() if k != "Base_K1"}, "K1", f"{name} [Pure Depth vs K1]")
    return s_base, s_k1


def main():
    ap = argparse.ArgumentParser(description="Evaluate Qwen4-35B-A3B-FP8 LoopUS on multiple-choice JSONL datasets.")
    ap.add_argument("--model_dir", type=str, required=True)
    ap.add_argument("--ckpt", type=str, required=True)
    ap.add_argument("--data_jsonl", type=str, required=True, help="JSONL file with {prompt, answer} records")
    ap.add_argument("--name", type=str, default="MC-Benchmark")
    ap.add_argument("--max_k", type=int, default=4)
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--out", type=str, default="")
    a = ap.parse_args()

    tok = AutoTokenizer.from_pretrained(a.model_dir, trust_remote_code=True)
    base = load_qwen4_text_fp8_cpu_ngram(a.model_dir, device="cuda")
    cfg = Qwen4LoopUSConfig(**torch.load(a.ckpt, map_location="cpu", weights_only=True)["config"])
    model = LoopUSQwen4(base, cfg)
    model.load_loopus_checkpoint(a.ckpt)
    model.eval()

    s_base, s_k1 = score_dataset(model, tok, a.data_jsonl, a.name, max_k=a.max_k, limit=a.limit)
    if a.out:
        os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
        json.dump({"vs_base": s_base, "vs_k1": s_k1}, open(a.out, "w"), indent=2)
        print(f"Saved results to {a.out}")


if __name__ == "__main__":
    main()
