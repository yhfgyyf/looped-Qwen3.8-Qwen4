"""Verify parity between an SGLang native LoopUS server and PyTorch LoopUSQwen35."""
import argparse
import json
import urllib.request


def query_completion(url: str, prompt: str, max_tokens: int = 1, logprobs: int | None = 5):
    payload = {
        "model": "default",
        "prompt": prompt,
        "max_tokens": max_tokens,
        "temperature": 0.0,
        "logprobs": logprobs,
    }
    opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
    req = urllib.request.Request(
        f"{url.rstrip('/')}/v1/completions",
        data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json"},
    )
    with opener.open(req, timeout=120) as resp:
        return json.loads(resp.read().decode("utf-8"))


def main():
    ap = argparse.ArgumentParser(description="Verify SGLang LoopUS server parity against PyTorch reference JSON")
    ap.add_argument("--url", type=str, default="http://127.0.0.1:30028")
    ap.add_argument("--ref_json", type=str, required=True, help="Path to PyTorch reference outputs JSON")
    ap.add_argument("--arm", type=str, default="LoopUS_K3", choices=["Base_K1", "LoopUS_K1", "LoopUS_K3"])
    a = ap.parse_args()

    ref = json.load(open(a.ref_json, encoding="utf-8"))
    matches = 0
    max_diff = 0.0
    for i in range(min(5, len(ref))):
        r = query_completion(a.url, ref[i]["prompt"], max_tokens=1, logprobs=5)
        ch = r["choices"][0]
        sg_tok = ch["text"]
        top_lp_dict = ch["logprobs"]["top_logprobs"][0]
        pt_ref = ref[i][a.arm]
        pt_tok = pt_ref["top_toks"][0]
        pt_lp = pt_ref["top_lps"][0]
        sg_lp = top_lp_dict.get(pt_tok)
        diff = abs(sg_lp - pt_lp) if sg_lp is not None else 999.0
        max_diff = max(max_diff, diff)
        ok = sg_tok == pt_tok
        matches += int(ok)
        print(
            f"Prompt {i}: PT={pt_tok!r} ({pt_lp:.4f}) | SGLang={sg_tok!r} (lp_pt_tok={sg_lp}) | diff={diff:.4f} | match={ok}"
        )

    print(f"==> [{a.arm}] Argmax matches: {matches}/5, max |Δlogp| on PT top1: {max_diff:.4f}")
    if a.arm == "LoopUS_K3" and "code_prompt" in ref[-1]:
        r = query_completion(a.url, ref[-1]["code_prompt"], max_tokens=32, logprobs=None)
        sg_gen = r["choices"][0]["text"]
        pt_gen = ref[-1]["LoopUS_K3_gen32"]
        print(f"Code 32-tok PT    : {pt_gen!r}")
        print(f"Code 32-tok SGLang: {sg_gen!r}")
        print(f"Exact 32-tok match: {sg_gen == pt_gen}")


if __name__ == "__main__":
    main()
