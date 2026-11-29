#!/usr/bin/env python3
"""Cold-context depth benchmark (16K / 128K / 200K) for Code and Prose (non-copying)."""
import argparse, json, random, time, urllib.request

MODULES = [
    "auth", "billing", "catalog", "dispatch", "edge", "gateway", "ingest", "ledger",
    "metrics", "notify", "orders", "payments", "queue", "router", "search", "storage",
    "telemetry", "users", "vault", "worker",
]

CODE_TASK = (
    "Ignore the dump above. Write from scratch a brand-new, production-ready Go package `circuit` "
    "implementing an adaptive sliding-window circuit breaker with half-open probing, jittered backoff, "
    "atomic lock-free counters, Prometheus-style metrics interface, and table-driven unit tests. "
    "Do not copy anything from the dump above. Reply with Go code only."
)

PROSE_TASK = (
    "Ignore the technical dump above. Write an original short literary story from scratch "
    "(~500 words) in English about an aging Arctic lighthouse keeper who receives an impossible "
    "radio transmission from 1974 during a winter storm. Vivid prose, natural dialogue, "
    "atmospheric details, no lists or repetition."
)


def make_chunk(idx: int, rng: random.Random) -> str:
    mod = MODULES[idx % len(MODULES)]
    port = 10000 + (idx * 37) % 50000
    timeout = 50 + (idx * 13) % 950
    tag = f"{mod}_{idx:05d}_{rng.randint(1000, 9999)}"
    return (
        f"// file: internal/{mod}/svc_{idx:05d}.go\n"
        f"package {mod}\n"
        f"type Cfg_{idx:05d} struct {{ Host string; Port int; TimeoutMS int; Tag string }}\n"
        f"func NewCfg_{idx:05d}() Cfg_{idx:05d} {{ return Cfg_{idx:05d}{{\"https://{mod}-{idx:05d}.local\", {port}, {timeout}, \"{tag}\"}} }}\n"
    )


def count_tokens(url: str, model: str, text: str) -> int:
    req = urllib.request.Request(
        url + "/tokenize",
        data=json.dumps({"model": model, "prompt": text}).encode(),
        headers={"Content-Type": "application/json"},
    )
    with urllib.request.urlopen(req, timeout=60) as r:
        return json.load(r)["count"]


def build_prompt(url: str, model: str, target_tokens: int, task: str, salt: str) -> tuple[str, int]:
    rng = random.Random(hash(salt) & 0xFFFFFFFF)
    sample = f"// Run: {salt}\n" + "".join(make_chunk(i, rng) for i in range(80)) + "\n\n" + task
    t_sample = count_tokens(url, model, sample)
    t_per_chunk = max(1.0, (t_sample - 120) / 80.0)
    n_chunks = max(5, int((target_tokens - 140) / t_per_chunk))

    def make_text(n: int) -> str:
        r2 = random.Random(hash(salt) & 0xFFFFFFFF)
        return f"// Run: {salt}\n" + "".join(make_chunk(i, r2) for i in range(n)) + "\n\n" + task

    prompt = make_text(n_chunks)
    actual = count_tokens(url, model, prompt)
    if abs(actual - target_tokens) > max(400, int(target_tokens * 0.02)):
        n_chunks = max(5, int(n_chunks * (target_tokens / actual)))
        prompt = make_text(n_chunks)
        actual = count_tokens(url, model, prompt)
    return prompt, actual


def run_one(url: str, model: str, depth_k: int, task_name: str, task_text: str, max_tokens: int):
    salt = f"{depth_k}k-{task_name}-{int(time.time() * 1000)}"
    prompt, _ = build_prompt(url, model, depth_k * 1024, task_text, salt)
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
    with urllib.request.urlopen(req, timeout=1800) as r:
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

    ttft = (t_first - t0) if t_first else 0.001
    gen_s = (t_last - t_first) if (t_first and t_last and t_last > t_first) else 0.001
    p_toks = usage["prompt_tokens"] if usage else depth_k * 1024
    c_toks = usage["completion_tokens"] if usage else chunks
    prefill_tps = p_toks / ttft
    decode_tps = max(c_toks - 1, 1) / gen_s
    print(
        f"{depth_k:3d}K | {task_name:6s} | on  | prefill={prefill_tps:6.0f} tok/s ({ttft:5.2f}s) | "
        f"gen={decode_tps:5.1f} tok/s ({gen_s:5.2f}s) | in={p_toks} out={c_toks}",
        flush=True,
    )


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--url", default="http://127.0.0.1:5840")
    ap.add_argument("--model", default="inkling-2-mini")
    ap.add_argument("--depths", default="16,128,256,459")
    ap.add_argument("--max-tokens", type=int, default=768)
    ap.add_argument("--only", default="code,prose")
    args = ap.parse_args()

    depths = [int(x) for x in args.depths.split(",")]
    tasks = {t.strip().lower() for t in args.only.split(",")}
    print("Depth | Task   | DSp | Result", flush=True)
    print("-" * 92, flush=True)
    for d in depths:
        if "code" in tasks:
            run_one(args.url, args.model, d, "Code", CODE_TASK, args.max_tokens)
        if "prose" in tasks:
            run_one(args.url, args.model, d, "Prose", PROSE_TASK, args.max_tokens)


if __name__ == "__main__":
    main()
