"""Clean, template-hygienic 4k/8k SFT data packer for Qwen4-35B-A3B-FP8 LoopUS.

Supports standard JSONL inputs containing OpenAI `messages` (single-turn or multi-turn,
with optional `<think>...</think>` or `reasoning_content` and `tool_calls`).

Enforces strict Qwen4 chat template hygiene:
  - Uses `trust_remote_code=True` for Qwen4 custom tokenizer.
  - Thinking turn: `<|im_start|>assistant\n<think>{reasoning}</think>{answer}<|im_end|>\n`
  - Non-thinking turn: `<|im_start|>assistant\n<think></think>{answer}<|im_end|>\n`
  - Masks all system/user/tool prompts and assistant headers with `-100`.
  - Runs a mandatory post-pack audit asserting `bad_nonthink == 0`.
"""
import argparse
import json
import os
import random
import re

import torch
from transformers import AutoTokenizer


def split_think_and_answer(text: str):
    m = re.search(r"<think>\s*(.*?)\s*</think>\s*(.*)", text or "", flags=re.DOTALL)
    if m:
        return m.group(1).strip(), m.group(2).strip()
    return None, (text or "").strip()


def encode_messages(tok, messages: list[dict], min_nonthink_chars: int = 120):
    """Encode a single-turn or multi-turn conversation with strict Qwen4 thinking hygiene."""
    if not messages or len(messages) < 2:
        return None
    asst_turns = [m for m in messages if m.get("role") == "assistant"]
    if not asst_turns:
        return None

    if len(asst_turns) == 1 and len(messages) <= 3 and not asst_turns[0].get("tool_calls"):
        sys_p = next((str(m.get("content") or "") for m in messages if m.get("role") == "system"), "")
        user_p = next((str(m.get("content") or "") for m in messages if m.get("role") == "user"), "")
        a_msg = asst_turns[0]
        rc = str(a_msg.get("reasoning_content") or a_msg.get("thinking") or "").strip()
        raw_c = str(a_msg.get("content") or "").strip()
        if not rc and "</think>" in raw_c:
            th, ans = split_think_and_answer(raw_c)
            rc = th or ""
            raw_c = ans

        msgs = ([{"role": "system", "content": sys_p}] if sys_p.strip() else []) + [{"role": "user", "content": user_p}]
        if rc:
            if len(rc) < 100 or len(raw_c) < 20 or "<think>" in rc or "</think>" in rc or "</think>" in raw_c:
                return None
            p_str = tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True, enable_thinking=True)
            r_str = rc + "</think>" + raw_c + "<|im_end|>\n"
        else:
            if "<think>" in raw_c or "</think>" in raw_c or len(raw_c) < min_nonthink_chars:
                return None
            p_str = tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True, enable_thinking=False)
            r_str = raw_c + "<|im_end|>\n"

        p_ids = tok.encode(p_str, add_special_tokens=False)
        r_ids = tok.encode(r_str, add_special_tokens=False)
        return p_ids + r_ids, [-100] * len(p_ids) + r_ids

    # Multi-turn (including tool_calls)
    ids, labels = [], []
    n_asst = 0
    for m in messages:
        role = m.get("role", "user")
        content = m.get("content") or ""
        if not isinstance(content, str):
            content = json.dumps(content, ensure_ascii=False)
        rc = str(m.get("reasoning_content") or m.get("thinking") or "").strip()
        if not rc and "</think>" in content and role == "assistant":
            th, ans = split_think_and_answer(content)
            rc = th or ""
            content = ans

        tc_raw = m.get("tool_calls")
        if tc_raw:
            tc_list = json.loads(tc_raw) if isinstance(tc_raw, str) else tc_raw
            if tc_list:
                tc_str = "\n".join(
                    f"<tool_call>\n{json.dumps(tc.get('function', tc), ensure_ascii=False)}\n</tool_call>"
                    for tc in tc_list
                )
                content = (content + "\n" + tc_str).strip() if content else tc_str

        if role == "assistant":
            if not content.strip():
                continue
            if "<think>" in content or "</think>" in content or "<think>" in rc or "</think>" in rc:
                return None
            n_asst += 1
            if rc:
                hdr = "<|im_start|>assistant\n<think>"
                body = rc + "</think>" + content + "<|im_end|>\n"
            else:
                hdr = "<|im_start|>assistant\n<think></think>"
                body = content + "<|im_end|>\n"
            h_ids = tok.encode(hdr, add_special_tokens=False)
            b_ids = tok.encode(body, add_special_tokens=False)
            ids.extend(h_ids + b_ids)
            labels.extend([-100] * len(h_ids) + b_ids)
        else:
            r_name = "user" if role not in ("system", "user", "tool") else role
            seg = f"<|im_start|>{r_name}\n{content}<|im_end|>\n"
            s_ids = tok.encode(seg, add_special_tokens=False)
            ids.extend(s_ids)
            labels.extend([-100] * len(s_ids))

    if n_asst == 0:
        return None
    return ids, labels


def pack_sequences(encoded_list, seq_len: int, max_seqs: int, pad_id: int, min_sup: int = 128):
    cur_i, cur_l = [], []
    out_i, out_l = [], []
    for ids, lbl in encoded_list:
        if len(ids) > seq_len:
            ids, lbl = ids[:seq_len], lbl[:seq_len]
        if sum(1 for x in lbl if x != -100) < min_sup:
            continue
        if len(cur_i) + len(ids) > seq_len:
            if len(cur_i) >= int(0.8 * seq_len) and sum(1 for x in cur_l if x != -100) >= min_sup:
                pad = seq_len - len(cur_i)
                out_i.append(cur_i + [pad_id] * pad)
                out_l.append(cur_l + [-100] * pad)
                if len(out_i) >= max_seqs:
                    break
            cur_i, cur_l = list(ids), list(lbl)
        else:
            cur_i.extend(ids)
            cur_l.extend(lbl)
    if len(out_i) < max_seqs and len(cur_i) >= int(0.8 * seq_len):
        pad = seq_len - len(cur_i)
        out_i.append(cur_i + [pad_id] * pad)
        out_l.append(cur_l + [-100] * pad)
    return {
        "input_ids": torch.tensor(out_i, dtype=torch.long),
        "labels": torch.tensor(out_l, dtype=torch.long),
    }


def audit_packed(tok, data: dict, name: str):
    ids, lbl = data["input_ids"], data["labels"]
    sup_ratio = (lbl != -100).float().mean().item()
    bad_nonthink = 0
    for i in range(min(ids.shape[0], 64)):
        txt = tok.decode(ids[i].tolist(), skip_special_tokens=False)
        for seg in txt.split("<|im_start|>assistant\n")[1:]:
            if seg.startswith("<think></think>"):
                ans = seg[len("<think></think>") :].split("<|im_end|>")[0]
                if "<think>" in ans or "</think>" in ans:
                    bad_nonthink += 1
    print(f"[Audit {name}] shape={tuple(ids.shape)} sup={100*sup_ratio:.1f}% bad_nonthink={bad_nonthink}")
    assert bad_nonthink == 0, f"Detected {bad_nonthink} malformed non-think assistant turns in {name}!"


def main():
    ap = argparse.ArgumentParser(description="Pack JSONL datasets into Qwen4 4k/8k LoopUS SFT tensors.")
    ap.add_argument("--model_dir", type=str, required=True, help="Path to Qwen4-35B-A3B-FP8 directory")
    ap.add_argument("--input_jsonl", type=str, nargs="+", required=True, help="One or more JSONL files with `messages`")
    ap.add_argument("--output_dir", type=str, required=True, help="Output directory for packed .pt files")
    ap.add_argument("--max_train_4k", type=int, default=800)
    ap.add_argument("--max_val_4k", type=int, default=24)
    ap.add_argument("--max_train_8k", type=int, default=240)
    ap.add_argument("--max_val_8k", type=int, default=16)
    ap.add_argument("--seed", type=int, default=2026)
    args = ap.parse_args()

    random.seed(args.seed)
    tok = AutoTokenizer.from_pretrained(args.model_dir, trust_remote_code=True)
    pad_id = tok.pad_token_id if tok.pad_token_id is not None else tok.eos_token_id

    encoded = []
    for path in args.input_jsonl:
        with open(path, "r", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                rec = json.loads(line)
                msgs = rec.get("messages")
                if not msgs and "prompt" in rec and "response" in rec:
                    msgs = [
                        {"role": "user", "content": rec["prompt"]},
                        {"role": "assistant", "content": rec["response"]},
                    ]
                out = encode_messages(tok, msgs)
                if out is not None:
                    encoded.append(out)

    print(f"Loaded & validated {len(encoded)} Qwen4 conversations from {len(args.input_jsonl)} file(s).")
    random.shuffle(encoded)

    n_val = max(64, int(0.05 * len(encoded)))
    val_enc, tr_enc = encoded[:n_val], encoded[n_val:]

    os.makedirs(args.output_dir, exist_ok=True)
    for name, src, seq_len, max_seqs in [
        ("train_4k", tr_enc, 4096, args.max_train_4k),
        ("val_4k", val_enc, 4096, args.max_val_4k),
        ("train_8k", tr_enc, 8192, args.max_train_8k),
        ("val_8k", val_enc, 8192, args.max_val_8k),
    ]:
        packed = pack_sequences(src, seq_len=seq_len, max_seqs=max_seqs, pad_id=pad_id)
        audit_packed(tok, packed, name)
        torch.save(packed, os.path.join(args.output_dir, f"{name}.pt"))

    print(f"Saved packed Qwen4 tensors to {args.output_dir}")


if __name__ == "__main__":
    main()
