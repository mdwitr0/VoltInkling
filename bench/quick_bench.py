#!/usr/bin/env python3
"""Zero-dependency speed benchmark for VoltInkling (code + quote decode tok/s and TTFT)."""
import argparse, json, time, urllib.request

CODE_PROMPT = (
    "Write a complete, production-ready Go HTTP server package with graceful shutdown, "
    "token-bucket per-IP rate limiting, structured JSON logging, health/readiness probes, "
    "and comprehensive table-driven unit tests. Reply with complete Go source files only."
)

QUOTE_BASE = (
    "Service reliability requires deterministic timeouts, bounded retries with jitter, "
    "structured observability, idempotency keys on mutating endpoints, and strict backpressure "
    "across every queue boundary. "
) * 140

QUOTE_PROMPT = (
    "Repeat the following text verbatim without skipping or summarizing any sentence:\n\n"
    + QUOTE_BASE
)


def run_case(url: str, model: str, name: str, prompt: str, max_tokens: int) -> None:
    body = {
        "model": model,
        "messages": [{"role": "user", "content": prompt}],
        "max_tokens": max_tokens,
        "temperature": 0.0,
        "stream": True,
        "stream_options": {"include_usage": True},
        "chat_template_kwargs": {"enable_thinking": False},
    }
    req = urllib.request.Request(
        url + "/v1/chat/completions",
        data=json.dumps(body).encode(),
        headers={"Content-Type": "application/json"},
    )
    t0 = time.perf_counter()
    t_first = t_last = None
    chunks = 0
    usage = None
    with urllib.request.urlopen(req, timeout=600) as r:
        for raw in r:
            line = raw.decode().strip()
            if not line.startswith("data:"):
                continue
            d = line[5:].strip()
            if d == "[DONE]":
                break
            j = json.loads(d)
            if j.get("usage"):
                usage = j["usage"]
            choices = j.get("choices") or []
            if choices:
                delta = choices[0].get("delta", {})
                tok = delta.get("content") or delta.get("reasoning") or delta.get("reasoning_content") or ""
                if tok:
                    now = time.perf_counter()
                    if t_first is None:
                        t_first = now
                    t_last = now
                    chunks += 1

    ttft = (t_first - t0) if t_first else 0.0
    gen_s = (t_last - t_first) if (t_first and t_last and t_last > t_first) else 0.001
    p_toks = usage["prompt_tokens"] if usage else 0
    c_toks = usage["completion_tokens"] if usage else chunks
    tps = max(c_toks - 1, 1) / gen_s
    print(f"{name:8s} decode={tps:6.1f} tok/s  ttft={ttft:5.3f}s  prompt={p_toks:5d}  gen={c_toks:4d}")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--url", default="http://127.0.0.1:5840")
    ap.add_argument("--model", default="inkling-2-mini")
    args = ap.parse_args()

    # Warmup
    run_case(args.url, args.model, "warmup", "Say hello in Go.", 32)
    run_case(args.url, args.model, "code", CODE_PROMPT, 1200)
    run_case(args.url, args.model, "quote", QUOTE_PROMPT, 2000)


if __name__ == "__main__":
    main()
