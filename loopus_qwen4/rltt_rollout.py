"""Stage 2B (RLTT-GRPO) Step 1+2: Zero-Quant Lossless SGLang K=3 (MTP NEXTN) Rollouts + Async Parallel Verification.

Portable, self-contained rollout & verification runner for `looped-Qwen3.8-Qwen4`:
  - Launches zero-quant lossless SGLang `Loop K=3` (`--mem-fraction-static 0.90 --mamba-full-memory-ratio 0.85`
    + native lossless MTP speculative decoding `NEXTN 3/4`, toggleable via `--disable_mtp`) with the current
    decoupled LoopUS-v3 adapter (`share_lora_k1=False`).
  - Uses LPT Longest-First domain scheduling (`code_comp`/`math` 14k first, `code_eng` 6k last as tail-fillers)
    to eliminate straggler concurrency bubbles.
  - Decouples generation from CPU verification: submits finished rollouts immediately to a non-blocking
    ProcessPoolExecutor and releases SGLang GPU VRAM the instant the last generation finishes!
  - Computes Accuracy-First + Relative Compression rewards with hard anti-reward-hacking filters:
      * Verified PASS (no loop, not truncated): R = 1.0 + alpha * clip((L_ref - think_toks) / max(L_ref, 256), -0.30, +0.50)
      * Truncated OR repetition loop:           R = -0.20
      * Finished cleanly but WRONG:             R =  0.00
    Zero-pass groups are strictly skipped (never reinforcing wrong answers over truncated rollouts).
"""
import argparse
import concurrent.futures
import json
import os
import re
import statistics
import subprocess
import sys
import tempfile
import time
import urllib.request

from transformers import AutoTokenizer

MAX_NEW_BY_DOMAIN = {
    "code_comp": 14336,
    "math": 14336,
    "code_algo": 10240,
    "science": 10240,
    "code_eng": 6144,
}


def sgl_post(port: int, payload: dict, timeout: int = 1800) -> dict | list:
    opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
    req = urllib.request.Request(
        f"http://127.0.0.1:{port}/generate",
        data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json"},
    )
    with opener.open(req, timeout=timeout) as r:
        return json.loads(r.read().decode("utf-8"))


def detect_repetition_loop(text: str, n_toks: int = 0) -> tuple[bool, str]:
    """Detect degenerate line, paragraph, or trailing n-gram repetition cycles."""
    if not text or len(text) < 400:
        return False, ""
    tail = text[-6000:]
    # 1. Exact trailing block repeat (length 48..240 repeated >= 5x)
    for blen in (48, 80, 140, 240):
        if len(tail) >= blen * 4:
            blk = tail[-blen:]
            if blk.strip() and tail.count(blk) >= 5:
                return True, f"tail_block_repeat(len={blen})"
    # 2. Repeated non-trivial lines
    lines = [ln.strip() for ln in tail.splitlines() if len(ln.strip()) >= 24]
    if len(lines) >= 12:
        counts: dict[str, int] = {}
        for ln in lines:
            counts[ln] = counts.get(ln, 0) + 1
            if counts[ln] >= 8:
                return True, f"line_repeat(x{counts[ln]})"
    # 3. Trailing 12-word n-gram cycle
    words = tail.split()
    if len(words) >= 120:
        ngrams: dict[tuple[str, ...], int] = {}
        for i in range(len(words) - 11):
            g = tuple(words[i : i + 12])
            ngrams[g] = ngrams.get(g, 0) + 1
            if ngrams[g] >= 6:
                return True, f"word12_repeat(x{ngrams[g]})"
    return False, ""


def extract_python_code(text: str) -> str:
    blocks = re.findall(r"```(?:python|py)?\s*\n(.*?)```", text, flags=re.DOTALL | re.IGNORECASE)
    if blocks:
        return blocks[-1].strip()
    return ""


def extract_boxed(text: str) -> str:
    idx = text.rfind("\\boxed{")
    if idx < 0:
        return ""
    i = idx + len("\\boxed{")
    depth = 1
    out = []
    while i < len(text) and depth > 0:
        ch = text[i]
        if ch == "{":
            depth += 1
        elif ch == "}":
            depth -= 1
            if depth == 0:
                break
        out.append(ch)
        i += 1
    return "".join(out).strip()


def _norm_math(s: str) -> str:
    s = (s or "").strip()
    s = s.replace("\\$", "").replace("$", "").replace(",", "").replace("\\ ", "").replace(" ", "")
    s = re.sub(r"^\\text\{(.*)\}$", r"\1", s)
    return s.strip()


def verify_rollout(item: dict, raw_text: str, resp_toks: int) -> tuple[bool, str]:
    """Deterministic verifier supporting math_boxed, mc_letter, kodcode_pytest, and bcb_unittest."""
    is_loop, lreason = detect_repetition_loop(raw_text, resp_toks)
    if is_loop:
        return False, f"loop:{lreason}"
    if "</think>" not in raw_text:
        return False, "fmt:missing_close_think"
    post = raw_text.split("</think>", 1)[1].replace("<|im_end|>", "").strip()
    if not post:
        return False, "fmt:empty_post"

    vtype = item.get("verifier_type", "")
    payload = item.get("verifier_payload") or {}

    if vtype == "mc_letter":
        gold = str(payload.get("answer", "")).strip().upper()
        pred = extract_boxed(post).strip().upper()
        if not pred:
            m = re.findall(r"\b([A-J])\b", post[-120:])
            pred = m[-1].upper() if m else ""
        if len(pred) > 1:
            m = re.search(r"[A-J]", pred)
            pred = m.group(0) if m else pred
        return bool(pred == gold), f"pred={pred} gold={gold}"

    if vtype == "math_boxed":
        gold = str(payload.get("answer", "")).strip()
        pred = extract_boxed(post)
        if not pred:
            return False, "no_boxed"
        if _norm_math(pred) == _norm_math(gold):
            return True, f"pred={pred} gold={gold}"
        try:
            if abs(float(_norm_math(pred)) - float(_norm_math(gold))) <= 1e-6:
                return True, f"pred={pred} gold={gold}"
        except Exception:
            pass
        return False, f"pred={pred[:32]} gold={gold[:32]}"

    if vtype in ("kodcode_pytest", "bcb_unittest"):
        code = extract_python_code(post)
        if not code:
            return False, "no_code"
        test_src = str(payload.get("test", ""))
        if not test_src:
            return False, "no_test"
        with tempfile.TemporaryDirectory() as td:
            if vtype == "kodcode_pytest":
                open(os.path.join(td, "solution.py"), "w", encoding="utf-8").write(code + "\n")
                open(os.path.join(td, "test_solution.py"), "w", encoding="utf-8").write(
                    "from solution import *\n" + test_src + "\n"
                )
                cmd = [sys.executable, "-m", "pytest", "-q", "--tb=no", "test_solution.py"]
            else:
                open(os.path.join(td, "run_test.py"), "w", encoding="utf-8").write(
                    code + "\n\n" + test_src + "\n\nif __name__ == '__main__':\n    import unittest\n    unittest.main()\n"
                )
                cmd = [sys.executable, "run_test.py"]
            try:
                p = subprocess.run(cmd, cwd=td, stdout=subprocess.PIPE, stderr=subprocess.PIPE, timeout=10)
                return (p.returncode == 0), ("pass" if p.returncode == 0 else f"rc={p.returncode}")
            except subprocess.TimeoutExpired:
                return False, "timeout"

    return False, f"unsupported_verifier:{vtype}"


def compute_group_rewards_and_advantages(
    rollouts: list[dict],
    alpha_len: float = 0.40,
    std_floor: float = 0.15,
    min_allpass_spread: int = 250,
) -> tuple[bool, float, list[dict]]:
    """Accuracy-First + Relative Compression Reward & DAPO/Dr.GRPO active-group filter."""
    G = len(rollouts)
    pass_thinks = [r["think_toks"] for r in rollouts if r["ok"] and not r["trunc"] and not r["loop"]]
    pass_count = len(pass_thinks)

    if pass_count > 0:
        l_ref = max(256.0, float(statistics.mean(pass_thinks)))
    else:
        non_tr = [r["think_toks"] for r in rollouts if not r["trunc"]]
        l_ref = max(256.0, float(statistics.mean(non_tr)) if non_tr else 2048.0)

    for r in rollouts:
        if r["ok"] and not r["trunc"] and not r["loop"]:
            rel = max(-0.30, min(0.50, (l_ref - r["think_toks"]) / l_ref))
            r["reward"] = round(1.0 + alpha_len * rel, 5)
        elif r["trunc"] or r["loop"]:
            r["reward"] = -0.20
        else:
            r["reward"] = 0.00

    active = (0 < pass_count < G) or (pass_count == G and (max(pass_thinks) - min(pass_thinks)) >= min_allpass_spread)

    rews = [r["reward"] for r in rollouts]
    mean_r = statistics.mean(rews)
    denom = max(statistics.pstdev(rews), std_floor)
    for r in rollouts:
        r["advantage"] = round(max(-3.0, min(3.0, (r["reward"] - mean_r) / denom)), 5) if active else 0.0
    return active, l_ref, rollouts


def launch_sglang_k3(
    sglang_python: str,
    virtual_k3_dir: str,
    ckpt_path: str,
    port: int,
    log_path: str,
    mem_fraction: float = 0.90,
    mamba_full_memory_ratio: float = 0.85,
    enable_mtp: bool = True,
):
    env = os.environ.copy()
    for k in ("http_proxy", "https_proxy", "HTTP_PROXY", "HTTPS_PROXY", "all_proxy", "ALL_PROXY"):
        env.pop(k, None)
    env["SGLANG_QWEN4_LOOPUS_CKPT"] = os.path.abspath(ckpt_path)

    # 100% Zero-Quantization Lossless SGLang K=3 (native BF16 KV + FP32 SSM + BF16 QSA + lossless Native MTP NEXTN)
    cmd = [
        sglang_python, "-m", "sglang.launch_server",
        "--model-path", virtual_k3_dir, "--trust-remote-code",
        "--host", "127.0.0.1", "--port", str(port),
        "--context-length", "20480",
        "--mem-fraction-static", str(mem_fraction),
        "--mamba-full-memory-ratio", str(mamba_full_memory_ratio),
    ]
    if enable_mtp:
        cmd.extend([
            "--speculative-algorithm", "NEXTN",
            "--speculative-num-steps", "3",
            "--speculative-eagle-topk", "1",
            "--speculative-num-draft-tokens", "4",
        ])

    lf = open(log_path, "w")
    proc = subprocess.Popen(cmd, env=env, stdout=lf, stderr=subprocess.STDOUT)
    opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
    for i in range(180):
        if proc.poll() is not None:
            lf.close()
            raise RuntimeError("SGLang died on startup!\n" + open(log_path).read()[-1500:])
        try:
            if opener.open(f"http://127.0.0.1:{port}/health", timeout=2).status == 200:
                mtp_tag = "MTP-NEXTN(3/4)" if enable_mtp else "no-MTP"
                print(
                    f"[RLTT-Rollout] SGLang K=3 ({mtp_tag}, zero-quant) healthy after {i*2}s "
                    f"(ckpt={os.path.basename(ckpt_path)})!",
                    flush=True,
                )
                return proc, lf
        except Exception:
            time.sleep(2)
    proc.kill()
    lf.close()
    raise RuntimeError("SGLang startup timeout!")


def _verify_worker(args):
    return verify_rollout(*args)


def main():
    ap = argparse.ArgumentParser(description="Stage 2B RLTT-GRPO SGLang K=3 online rollout & async verification.")
    ap.add_argument("--model_dir", type=str, required=True, help="Path to Qwen4-35B-A3B-FP8 tokenizer/base dir")
    ap.add_argument("--virtual_k3_dir", type=str, required=True, help="Prepared SGLang virtual K=3 model dir")
    ap.add_argument("--prompts", type=str, required=True, help="Verifiable prompts JSONL")
    ap.add_argument("--ckpt", type=str, required=True, help="Current LoopUS-v3 decoupled adapter .pt")
    ap.add_argument("--out", type=str, required=True, help="Output rollouts JSONL (resumable)")
    ap.add_argument("--sglang_python", type=str, default=sys.executable, help="Python executable for SGLang server")
    ap.add_argument("--rl_iter", type=int, default=1)
    ap.add_argument("--group_size", type=int, default=8)
    ap.add_argument("--temp", type=float, default=0.80)
    ap.add_argument("--port", type=int, default=30033)
    ap.add_argument("--gen_workers", type=int, default=10)
    ap.add_argument("--ver_workers", type=int, default=20)
    ap.add_argument("--mem_fraction", type=float, default=0.90)
    ap.add_argument("--mamba_full_memory_ratio", type=float, default=0.85)
    ap.add_argument("--disable_mtp", action="store_true", help="Disable lossless native MTP speculative decoding")
    args = ap.parse_args()

    tok = AutoTokenizer.from_pretrained(args.model_dir, trust_remote_code=True)
    eos_id = tok.eos_token_id
    close_think_id = tok.encode("</think>", add_special_tokens=False)[0]

    all_prompts = [json.loads(l) for l in open(args.prompts, encoding="utf-8") if l.strip()]
    items = [x for x in all_prompts if x.get("rl_iter", args.rl_iter) == args.rl_iter]
    assert items, f"No prompts found for rl_iter={args.rl_iter}"

    done_ids, existing = set(), []
    if os.path.isfile(args.out):
        for l in open(args.out, encoding="utf-8"):
            if l.strip():
                r = json.loads(l)
                done_ids.add(r["id"])
                existing.append(r)
        print(f"[RLTT-Rollout iter={args.rl_iter}] Resuming: {len(done_ids)}/{len(items)} done.", flush=True)

    todo = [it for it in items if it["id"] not in done_ids]
    if not todo:
        print(f"[RLTT-Rollout iter={args.rl_iter}] Already 100% complete ({len(existing)} prompts).", flush=True)
        return

    # LPT Longest-First Domain Scheduling: submit longest-budget prompts (code_comp/math 14k) first,
    # and shortest-budget prompts (code_eng 6k) last as tail-fillers to eliminate straggler bubbles!
    todo.sort(key=lambda it: (-MAX_NEW_BY_DOMAIN.get(it.get("domain", ""), 10240), -len(it.get("user_prompt", ""))))

    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    proc, lf = launch_sglang_k3(
        args.sglang_python,
        args.virtual_k3_dir,
        args.ckpt,
        args.port,
        args.out + ".sglang.log",
        mem_fraction=args.mem_fraction,
        mamba_full_memory_ratio=args.mamba_full_memory_ratio,
        enable_mtp=not args.disable_mtp,
    )
    t0 = time.time()
    n_done, total_toks = len(existing), 0

    try:
        with concurrent.futures.ProcessPoolExecutor(max_workers=args.ver_workers) as ver_pool:
            def _gen_one(it):
                msgs = [
                    {"role": "system", "content": it["sys_prompt"]},
                    {"role": "user", "content": it["user_prompt"]},
                ]
                p_str = tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True, enable_thinking=True)
                p_ids = tok.encode(p_str, add_special_tokens=False)
                max_new = min(MAX_NEW_BY_DOMAIN.get(it.get("domain", ""), 10240), 16320 - len(p_ids))
                seed = 20261214 + args.rl_iter * 10000 + int(it.get("rl_idx", 0)) * 31
                res = sgl_post(
                    args.port,
                    {
                        "input_ids": p_ids,
                        "sampling_params": {
                            "n": args.group_size,
                            "temperature": args.temp,
                            "top_p": 0.95,
                            "top_k": 20,
                            "sampling_seed": seed,
                            "max_new_tokens": max_new,
                            "skip_special_tokens": False,
                            "stop_token_ids": [eos_id],
                        },
                    },
                )
                outs = res if isinstance(res, list) else [res]
                raw = []
                for g_idx, r in enumerate(outs):
                    txt = r.get("text") or ""
                    oids = r.get("output_ids") or []
                    fr = r.get("meta_info", {}).get("finish_reason", {})
                    trunc = (fr.get("type") == "length") or (len(oids) >= max_new - 8)
                    is_loop, _ = detect_repetition_loop(txt, len(oids))
                    th_toks = oids.index(close_think_id) if close_think_id in oids else len(oids)
                    raw.append({
                        "g_idx": g_idx, "output_ids": oids, "text": txt,
                        "resp_toks": len(oids), "think_toks": th_toks,
                        "trunc": bool(trunc), "loop": bool(is_loop),
                    })
                return it, p_ids, raw

            def _write_verified_group(fout, it, p_ids, raw_rollouts, ver_res):
                nonlocal total_toks, n_done
                cleaned = []
                for rr, (ok, vmsg) in zip(raw_rollouts, ver_res):
                    if rr["trunc"] or rr["loop"] or not rr["output_ids"]:
                        ok = False
                    if vmsg.startswith("loop:"):
                        rr["loop"] = True
                    total_toks += rr["resp_toks"]
                    cleaned.append({
                        "g_idx": rr["g_idx"], "output_ids": rr["output_ids"],
                        "resp_toks": rr["resp_toks"], "think_toks": rr["think_toks"],
                        "ok": bool(ok), "trunc": rr["trunc"], "loop": rr["loop"], "verify_msg": vmsg[:80],
                    })
                active, l_ref, scored = compute_group_rewards_and_advantages(cleaned)
                pass_cnt = sum(1 for r in scored if r["ok"])
                trunc_cnt = sum(1 for r in scored if r["trunc"])
                loop_cnt = sum(1 for r in scored if r["loop"])
                rec = {
                    "id": it["id"], "rl_iter": args.rl_iter, "domain": it.get("domain", ""),
                    "prompt_ids": p_ids,
                    "pass_count": pass_cnt,
                    "group_size": len(scored),
                    "trunc_count": trunc_cnt,
                    "loop_count": loop_cnt,
                    "l_ref_think": round(l_ref, 1),
                    "active": bool(active),
                    "rollouts": scored,
                }
                fout.write(json.dumps(rec, ensure_ascii=False) + "\n")
                fout.flush()
                existing.append(rec)
                n_done += 1
                dt = time.time() - t0
                print(
                    f"[RLTT-I{args.rl_iter} {n_done:3d}/{len(items)}] {it['id']:22s} ({it.get('domain', ''):9s}) "
                    f"pass={pass_cnt}/{len(scored)} tr={trunc_cnt} lp={loop_cnt} "
                    f"L_ref={l_ref:5.0f} active={int(active)} ({total_toks/max(1e-6,dt):.0f} tok/s, {dt/60:.1f}m)",
                    flush=True,
                )

            pending_ver = []
            with open(args.out, "a", encoding="utf-8") as fout:
                with concurrent.futures.ThreadPoolExecutor(max_workers=args.gen_workers) as gen_pool:
                    futs = [gen_pool.submit(_gen_one, it) for it in todo]
                    for fut in concurrent.futures.as_completed(futs):
                        it, p_ids, raw = fut.result()
                        vfuts = [ver_pool.submit(_verify_worker, (it, rr["text"], rr["resp_toks"])) for rr in raw]
                        pending_ver.append((it, p_ids, raw, vfuts))
                        still_pending = []
                        for item_tuple in pending_ver:
                            if all(vf.done() for vf in item_tuple[3]):
                                _write_verified_group(
                                    fout, item_tuple[0], item_tuple[1], item_tuple[2],
                                    [vf.result() for vf in item_tuple[3]],
                                )
                            else:
                                still_pending.append(item_tuple)
                        pending_ver = still_pending

                # Release SGLang GPU immediately while remaining CPU verifications drain!
                proc.terminate()
                for item_tuple in pending_ver:
                    _write_verified_group(
                        fout, item_tuple[0], item_tuple[1], item_tuple[2],
                        [vf.result() for vf in item_tuple[3]],
                    )
    finally:
        proc.terminate()
        try:
            proc.wait(timeout=15)
        except subprocess.TimeoutExpired:
            proc.kill()
        lf.close()

    # Iteration summary
    tot_r = sum(x["group_size"] for x in existing)
    tot_p = sum(x["pass_count"] for x in existing)
    tot_tr = sum(x["trunc_count"] for x in existing)
    tot_lp = sum(x["loop_count"] for x in existing)
    n_act = sum(1 for x in existing if x["active"])
    n_zero = sum(1 for x in existing if x["pass_count"] == 0)
    n_full = sum(1 for x in existing if x["pass_count"] == x["group_size"])
    all_th = [r["think_toks"] for x in existing for r in x["rollouts"]]
    pass_th = [r["think_toks"] for x in existing for r in x["rollouts"] if r["ok"]]
    print(f"\n=== [RLTT-Rollout Iter {args.rl_iter} SUMMARY] ({len(existing)} prompts, {tot_r} rollouts) ===", flush=True)
    print(f"  Overall Pass@1(avg): {tot_p}/{tot_r} ({100*tot_p/max(1,tot_r):.2f}%) | Pass@G: {len(existing)-n_zero}/{len(existing)} ({100*(len(existing)-n_zero)/max(1,len(existing)):.1f}%)", flush=True)
    print(f"  Groups: active={n_act}/{len(existing)} (mixed={len(existing)-n_zero-n_full}, all_pass={n_full}, zero_pass={n_zero})", flush=True)
    print(f"  Health: trunc={tot_tr}/{tot_r} ({100*tot_tr/max(1,tot_r):.1f}%), loops={tot_lp}/{tot_r} ({100*tot_lp/max(1,tot_r):.1f}%)", flush=True)
    print(f"  Think Toks: all_mean={statistics.mean(all_th) if all_th else 0:.1f}, pass_mean={statistics.mean(pass_th) if pass_th else 0:.1f}", flush=True)


if __name__ == "__main__":
    main()
