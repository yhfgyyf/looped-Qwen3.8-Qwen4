"""Pack LoopUS-v3 Latent-CoT & Cross-Length Self-Distillation dataset into non-truncating 4k/8k/16k tensors.

Loads directly from:
  - HuggingFace Hub (`--dataset_repo yhfgyyf/loop-Qwen4-35B-A3B-LatentCoT-v3 --hub huggingface`)
  - ModelScope Hub  (`--dataset_repo yhfgyyf/loop-Qwen4-35B-A3B-LatentCoT-v3 --hub modelscope`)
  - Local Parquet directory (`--local_dir /path/to/release_dataset/data`) or JSONL (`--local_jsonl ...`)

Outputs inside `--output_dir`:
  - `train_4k.pt`, `val_4k.pt`
  - `train_8k.pt`, `val_8k.pt`
  - `train_16k.pt`, `val_16k.pt`
  - `distill_pairs_train.pt`, `distill_pairs_val.pt`
"""
import argparse
import json
import os
import random

import torch
from transformers import AutoTokenizer


def pack_sequences_no_trunc(encoded_list, seq_len: int, pad_id: int, min_sup: int = 128, min_fill: float = 0.65):
    cur_i, cur_l = [], []
    out_i, out_l = [], []
    for ids, lbl in encoded_list:
        if len(ids) > seq_len:
            continue
        if sum(1 for x in lbl if x != -100) < min_sup:
            continue
        if len(cur_i) + len(ids) > seq_len:
            if len(cur_i) >= int(min_fill * seq_len) and sum(1 for x in cur_l if x != -100) >= min_sup:
                pad = seq_len - len(cur_i)
                out_i.append(cur_i + [pad_id] * pad)
                out_l.append(cur_l + [-100] * pad)
            cur_i, cur_l = list(ids), list(lbl)
        else:
            cur_i.extend(ids)
            cur_l.extend(lbl)
    if len(cur_i) >= int(0.45 * seq_len) and sum(1 for x in cur_l if x != -100) >= min_sup:
        pad = seq_len - len(cur_i)
        out_i.append(cur_i + [pad_id] * pad)
        out_l.append(cur_l + [-100] * pad)
    return {
        "input_ids": torch.tensor(out_i, dtype=torch.long) if out_i else torch.empty((0, seq_len), dtype=torch.long),
        "labels": torch.tensor(out_l, dtype=torch.long) if out_l else torch.empty((0, seq_len), dtype=torch.long),
    }


def load_rows(args) -> tuple[list[dict], list[dict]]:
    if args.local_jsonl:
        all_rows = [json.loads(l) for l in open(args.local_jsonl, encoding="utf-8") if l.strip()]
        rng = random.Random(args.seed)
        rng.shuffle(all_rows)
        n_val = max(120, int(0.05 * len(all_rows)))
        return all_rows[n_val:], all_rows[:n_val]

    if args.local_dir:
        from datasets import load_dataset
        ds = load_dataset(
            "parquet",
            data_files={
                "train": os.path.join(args.local_dir, "train-*.parquet"),
                "validation": os.path.join(args.local_dir, "validation-*.parquet"),
            },
        )
        return list(ds["train"]), list(ds["validation"])

    if args.hub == "modelscope":
        from modelscope.msdatasets import MsDataset
        ds = MsDataset.load(args.dataset_repo)
        return list(ds["train"]), list(ds["validation"])

    from datasets import load_dataset
    ds = load_dataset(args.dataset_repo)
    return list(ds["train"]), list(ds["validation"])


def encode_split(rows: list[dict], tok, close_think_id: int):
    eos_str = "<|im_end|>\n"
    encoded = []
    skipped = 0
    for r in rows:
        msgs = [
            {"role": "system", "content": r["sys_prompt"]},
            {"role": "user", "content": r["user_prompt"]},
        ]
        p_str = tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True, enable_thinking=True)
        r_str = r["response_text"].rstrip() + eos_str
        if "</think>" not in r_str:
            skipped += 1
            continue
        p_ids = tok.encode(p_str, add_special_tokens=False)
        r_ids = tok.encode(r_str, add_special_tokens=False)
        if close_think_id not in r_ids:
            skipped += 1
            continue
        full_ids = p_ids + r_ids
        full_lbl = [-100] * len(p_ids) + list(r_ids)

        distill_pair = None
        if r.get("has_distill_pair") and r.get("long_think_text") and r.get("compact_post"):
            ct_idx = r_ids.index(close_think_id)
            ans_ids = r_ids[ct_idx + 1 :]
            if 16 <= len(ans_ids) <= 4096:
                long_pref = tok.encode(r["long_think_text"].strip() + "\n</think>\n", add_special_tokens=False)
                long_full = p_ids + long_pref + ans_ids
                if len(long_full) <= 15360 and len(full_ids) <= 12288:
                    distill_pair = {
                        "id": r["id"],
                        "domain": r["domain"],
                        "long_ids": long_full,
                        "long_ans_start": len(p_ids) + len(long_pref),
                        "compact_ids": full_ids,
                        "compact_labels": full_lbl,
                        "compact_ans_start": len(p_ids) + ct_idx + 1,
                        "ans_len": len(ans_ids),
                        "long_think_toks": len(long_pref),
                        "compact_think_toks": ct_idx,
                    }
        encoded.append((full_ids, full_lbl, distill_pair))
    return encoded, skipped


def main():
    ap = argparse.ArgumentParser(description="Pack LoopUS-v3 Latent-CoT dataset into 4k/8k/16k & distillation tensors.")
    ap.add_argument("--model_dir", type=str, required=True, help="Path to Qwen4-35B-A3B-FP8 tokenizer/model dir")
    ap.add_argument("--output_dir", type=str, required=True, help="Output directory for packed .pt files")
    ap.add_argument("--dataset_repo", type=str, default="yhfgyyf/loop-Qwen4-35B-A3B-LatentCoT-v3")
    ap.add_argument("--hub", type=str, default="huggingface", choices=["huggingface", "modelscope"])
    ap.add_argument("--local_dir", type=str, default="", help="Optional local folder containing train-*.parquet & validation-*.parquet")
    ap.add_argument("--local_jsonl", type=str, default="", help="Optional local JSONL file")
    ap.add_argument("--seed", type=int, default=20261210)
    args = ap.parse_args()

    tok = AutoTokenizer.from_pretrained(args.model_dir, trust_remote_code=True)
    pad_id = tok.pad_token_id if tok.pad_token_id is not None else tok.eos_token_id
    ct_ids = tok.encode("</think>", add_special_tokens=False)
    assert len(ct_ids) == 1, f"Expected single token for </think>, got {ct_ids}"
    close_think_id = ct_ids[0]

    tr_rows, va_rows = load_rows(args)
    print(f"[PrepareV3] Loaded {len(tr_rows)} train + {len(va_rows)} validation rows.", flush=True)

    tr_items, sk_tr = encode_split(tr_rows, tok, close_think_id)
    va_items, sk_va = encode_split(va_rows, tok, close_think_id)
    print(f"[PrepareV3] Encoded {len(tr_items)} train (skipped={sk_tr}), {len(va_items)} val (skipped={sk_va}).", flush=True)

    rng = random.Random(args.seed)
    tr_enc = [(i, l) for i, l, _ in tr_items]
    va_enc = [(i, l) for i, l, _ in va_items]

    tr_4k_pool = [(i, l) for i, l in tr_enc if len(i) <= 4096]
    tr_8k_pool = [x for x in tr_enc if 1536 < len(x[0]) <= 8192]
    tr_8k_shuf = list(tr_8k_pool)
    rng.shuffle(tr_8k_shuf)
    tr_16k_long = [x for x in tr_enc if 4096 < len(x[0]) <= 16384]
    tr_16k_all = [x for x in tr_enc if len(x[0]) <= 16384]
    rng.shuffle(tr_16k_all)
    tr_16k_pool = sorted(tr_16k_long, key=lambda x: -len(x[0])) + tr_16k_all

    os.makedirs(args.output_dir, exist_ok=True)
    packs = {
        "train_4k.pt": pack_sequences_no_trunc(tr_4k_pool, 4096, pad_id),
        "val_4k.pt": pack_sequences_no_trunc([x for x in va_enc if len(x[0]) <= 4096], 4096, pad_id, min_fill=0.45),
        "train_8k.pt": pack_sequences_no_trunc(tr_8k_pool + tr_8k_shuf, 8192, pad_id, min_fill=0.60),
        "val_8k.pt": pack_sequences_no_trunc([x for x in va_enc if len(x[0]) <= 8192], 8192, pad_id, min_fill=0.45),
        "train_16k.pt": pack_sequences_no_trunc(tr_16k_pool, 16384, pad_id, min_fill=0.55),
        "val_16k.pt": pack_sequences_no_trunc([x for x in va_enc if len(x[0]) <= 16384], 16384, pad_id, min_fill=0.40),
    }
    for fn, obj in packs.items():
        torch.save(obj, os.path.join(args.output_dir, fn))
        sh = tuple(obj["input_ids"].shape)
        sr = (obj["labels"] != -100).float().mean().item() if obj["input_ids"].numel() > 0 else 0.0
        print(f"  -> {fn:16s} shape={str(sh):14s} sup={100*sr:.1f}%", flush=True)

    distill_tr = [dp for _, _, dp in tr_items if dp is not None]
    distill_va = [dp for _, _, dp in va_items if dp is not None]
    torch.save(distill_tr, os.path.join(args.output_dir, "distill_pairs_train.pt"))
    torch.save(distill_va, os.path.join(args.output_dir, "distill_pairs_val.pt"))
    print(f"  -> distill_pairs: train={len(distill_tr)}, val={len(distill_va)}", flush=True)
    print(f"[PrepareV3] Saved all packed tensors to {args.output_dir}", flush=True)


if __name__ == "__main__":
    main()
