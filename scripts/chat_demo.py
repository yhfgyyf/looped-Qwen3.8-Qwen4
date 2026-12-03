"""Quick zero-dependency OpenAI chat client for testing a running SGLang LoopUS server."""
import argparse
import json
import time
import urllib.request


def main():
    ap = argparse.ArgumentParser(description="Query SGLang LoopUS OpenAI-compatible server")
    ap.add_argument("--url", type=str, default="http://127.0.0.1:30028")
    ap.add_argument("--prompt", type=str, default="Prove that there are infinitely many primes congruent to 3 mod 4.")
    ap.add_argument("--system", type=str, default="You are a helpful expert assistant.")
    ap.add_argument("--max_tokens", type=int, default=2048)
    ap.add_argument("--temperature", type=float, default=0.0)
    ap.add_argument("--thinking", action="store_true", help="Enable <think> reasoning mode")
    a = ap.parse_args()

    payload = {
        "model": "default",
        "messages": [
            {"role": "system", "content": a.system},
            {"role": "user", "content": a.prompt},
        ],
        "max_tokens": a.max_tokens,
        "temperature": a.temperature,
        "chat_template_kwargs": {"enable_thinking": a.thinking},
    }
    opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
    req = urllib.request.Request(
        f"{a.url.rstrip('/')}/v1/chat/completions",
        data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json"},
    )
    t0 = time.time()
    with opener.open(req, timeout=300) as resp:
        data = json.loads(resp.read().decode("utf-8"))
    dt = time.time() - t0
    msg = data["choices"][0]["message"]
    usage = data.get("usage", {})
    ctok = usage.get("completion_tokens", 0)
    print(f"=== Response ({ctok} tokens in {dt:.2f}s = {ctok/max(dt,1e-6):.1f} tok/s) ===")
    if msg.get("reasoning_content"):
        print("<think>\n" + msg["reasoning_content"] + "\n</think>\n")
    print(msg.get("content", ""))


if __name__ == "__main__":
    main()
