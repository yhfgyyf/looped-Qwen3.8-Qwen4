"""Clean, template-hygienic 4k/8k SFT data packer for Qwen3.5 / Qwen3.8 LoopUS.

Supports standard JSONL inputs containing OpenAI `messages` (single-turn or multi-turn,
with optional `<think>...</think>` or `reasoning_content` and `tool_calls`).

Enforces strict data hygiene:
  1. Never strips `<think>` to fabricate bare answers under `enable_thinking=False`.
  2. Uses exact Qwen3.8 `<|im_start|>assistant\n<think>\n\n</think>\n\n` template for non-thinking turns.
  3. Masks all system/user/tool prompts and assistant headers with `-100`.
  4. Runs a mandatory post-pack audit asserting `bad_nonthink_turns == 0`.
"""
import argparse
import json
import os
import random
import re
from typing import Optional

import torch
from transformers import AutoTokenizer


def split_think_and_answer(text: str):
    m = re.search(r"<think>\s*(.*?)\s*</think>\s*(.*)", text or "", flags=re.DOTALL)
    if m:
        return m.group(1).strip(), m.group(2).strip()
    return None, (text or "").strip()


def encode_messages(tok, messages: list[dict], min_nonthink_chars: int = 120):
    """Encode a single-turn or multi-turn conversation with strict Qwen3.8 thinking hygiene."""
    if not messages or len(messages) < 2:
        return None

    # Detect single-turn vs multi-turn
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
            r_str = rc + "\n</think>\n\n" + raw_c + "<|im_end|>\n"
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
                hdr = "<|im_start|>assistant\n<think>\n"
                body = rc + "\n</think>\n\n" + content + "<|im_end|>\n"
            else:
                hdr = "<|im_start|>assistant\n<think>\n\n</think>\n\n"
                body = content + "<|im_end|>\n"
            h_ids = tok.encode(hdr, add_special_tokens=False)
            b_ids = tok.encode(body, add_special_tokens=False)
            ids.extend(h_ids + b_ids)
            labels.extend([-100] * len(h_ids) + b_ids)
        else:
            r_name = role if role in ("system", "user") else "user"
            chunk = f"<|im_start|>{r_name}\n{content}<|im_end|>\n"
            c_ids = tok.encode(chunk, add_special_tokens=False)
            ids.extend(c_ids)
            labels.extend([-100] * len(c_ids))
    return (ids, labels) if n_asst > 0 else None


def pack_to_tensor(stream, seq_len: int, max_seqs: int, pad_id: int):
    packed_ids, packed_lbl = [], []
    cur_i, cur_l = [], []
    for ids, lbl in stream:
        if len(ids) > seq_len:
            s_i, s_l = ids[:seq_len], lbl[:seq_len]
            if sum(1 for x in s_l if x != -100) >= 256:
                packed_ids.append(s_i)
                packed_lbl.append(s_l)
            if len(packed_ids) >= max_seqs:
                break
            continue
        if len(cur_i) + len(ids) > seq_len:
            if len(cur_i) >= seq_len // 2 and sum(1 for x in cur_l if x != -100) >= 256:
                pad = seq_len - len(cur_i)
                packed_ids.append(cur_i + [pad_id] * pad)
                packed_lbl.append(cur_l + [-100] * pad)
                if len(packed_ids) >= max_seqs:
                    break
            cur_i, cur_l = list(ids), list(lbl)
        else:
            cur_i.extend(ids)
            cur_l.extend(lbl)
    return {
        "input_ids": torch.tensor(packed_ids, dtype=torch.long),
        "labels": torch.tensor(packed_lbl, dtype=torch.long),
    }


def verify_zero_contamination(tok, dataset: dict, name: str):
    ids_t, lbl_t = dataset["input_ids"], dataset["labels"]
    bad_nonthink = 0
    think_turns = nonthink_turns = 0
    for i in range(ids_t.shape[0]):
        txt = tok.decode(ids_t[i].tolist(), skip_special_tokens=False)
        for p in txt.split("<|im_start|>assistant\n")[1:]:
            body = p.split("<|im_end|>")[0]
            if body.startswith("<think>\n\n</think>\n\n"):
                nonthink_turns += 1
                rest = body[len("<think>\n\n</think>\n\n") :]
                if "<think>" in rest or "</think>" in rest:
                    bad_nonthink += 1
            elif body.startswith("<think>\n"):
                think_turns += 1
    sup = float((lbl_t != -100).float().mean().item())
    print(
        f"[AUDIT {name:10s}] shape={tuple(ids_t.shape)} tokens={ids_t.numel()/1e6:.2f}M "
        f"sup={100*sup:.1f}% think_turns={think_turns} nonthink_turns={nonthink_turns} bad_nonthink={bad_nonthink}"
    )
    assert bad_nonthink == 0, f"Template contamination detected in {name}!"


def main():
    ap = argparse.ArgumentParser(description="Pack JSONL chat/CoT datasets into 4k & 8k LoopUS training tensors")
    ap.add_argument("--model_dir", type=str, required=True)
    ap.add_argument("--input_jsonl", type=str, nargs="+", required=True, help="One or more JSONL files with `messages`")
    ap.add_argument("--output_dir", type=str, required=True)
    ap.add_argument("--max_4k_seqs", type=int, default=800)
    ap.add_argument("--max_8k_seqs", type=int, default=240)
    ap.add_argument("--val_ratio", type=float, default=0.05)
    ap.add_argument("--seed", type=int, default=2026)
    a = ap.parse_args()

    os.makedirs(a.output_dir, exist_ok=True)
    tok = AutoTokenizer.from_pretrained(a.model_dir)
    pad_id = int(tok.pad_token_id if tok.pad_token_id is not None else tok.eos_token_id)

    encoded = []
    for path in a.input_jsonl:
        n_ok = 0
        with open(path, encoding="utf-8") as f:
            for line in f:
                if not line.strip():
                    continue
                r = json.loads(line)
                msgs = r.get("messages")
                if not msgs and "prompt" in r and "response" in r:
                    msgs = [{"role": "user", "content": r["prompt"]}, {"role": "assistant", "content": r["response"]}]
                enc = encode_messages(tok, msgs)
                if enc is not None and 128 <= len(enc[0]) <= 8192 and sum(1 for x in enc[1] if x != -100) >= 64:
                    encoded.append(enc)
                    n_ok += 1
        print(f"Loaded {n_ok} clean examples from {path}", flush=True)

    rng = random.Random(a.seed)
    rng.shuffle(encoded)
    n_val = max(32, int(a.val_ratio * len(encoded)))
    va_enc, tr_enc = encoded[:n_val], encoded[n_val:]

    d_tr4 = pack_to_tensor(tr_enc, 4096, a.max_4k_seqs, pad_id)
    d_va4 = pack_to_tensor(va_enc, 4096, max(16, int(a.max_4k_seqs * 0.04)), pad_id)
    d_tr8 = pack_to_tensor(tr_enc, 8192, a.max_8k_seqs, pad_id)
    d_va8 = pack_to_tensor(va_enc, 8192, max(12, int(a.max_8k_seqs * 0.08)), pad_id)

    for name, d in [("train_4k", d_tr4), ("val_4k", d_va4), ("train_8k", d_tr8), ("val_8k", d_va8)]:
        if d["input_ids"].numel() == 0:
            print(f"[WARN] {name} is empty — supply more data or reduce sequence length.")
            continue
        verify_zero_contamination(tok, d, name)
        torch.save(d, os.path.join(a.output_dir, f"{name}.pt"))

    print(f"Saved packed datasets to {a.output_dir}")


if __name__ == "__main__":
    main()
