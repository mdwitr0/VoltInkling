#!/usr/bin/env python3
"""200K Needle-In-A-Haystack (3 needles) benchmark for Inkling-2-Mini on vLLM."""
import argparse, json, random, time, urllib.request

NEEDLES = [
    ("ALPHA", "amber-falcon-9421", '// Audit note [ALPHA]: секретный ключ шлюза — "amber-falcon-9421"'),
    ("BETA", "port-58419-north", '// Ops memo [BETA]: порт резервного репликатора — "port-58419-north"'),
    ("GAMMA", "cobalt-river-7730", '// Security tag [GAMMA]: контрольная фраза аудита — "cobalt-river-7730"'),
]

MODULES = [
    "auth", "billing", "catalog", "dispatch", "edge", "gateway", "ingest", "ledger",
    "metrics", "notify", "orders", "payments", "queue", "router", "search", "storage",
    "telemetry", "users", "vault", "worker",
]

def make_go_chunk(idx: int, rng: random.Random) -> str:
    mod = MODULES[idx % len(MODULES)]
    port = 10000 + (idx * 37) % 50000
    timeout = 50 + (idx * 13) % 950
    retries = 1 + idx % 5
    tag = f"{mod}_{idx:05d}_{rng.randint(1000, 9999)}"
    return (
        f"// file: internal/{mod}/handler_{idx:05d}.go\n"
        f"package {mod}\n\n"
        f"// Config_{idx:05d} holds runtime parameters for shard {tag}.\n"
        f"type Config_{idx:05d} struct {{\n"
        f"\tEndpoint   string\n"
        f"\tPort       int\n"
        f"\tTimeoutMS  int\n"
        f"\tMaxRetries int\n"
        f"\tShardTag   string\n"
        f"}}\n\n"
        f"func DefaultConfig_{idx:05d}() Config_{idx:05d} {{\n"
        f"\treturn Config_{idx:05d}{{\n"
        f"\t\tEndpoint:   \"https://{mod}-{idx:05d}.internal.local\",\n"
        f"\t\tPort:       {port},\n"
        f"\t\tTimeoutMS:  {timeout},\n"
        f"\t\tMaxRetries: {retries},\n"
        f"\t\tShardTag:   \"{tag}\",\n"
        f"\t}}\n"
        f"}}\n\n"
    )

def build_prompt(num_chunks: int, run_salt: str = "") -> str:
    rng = random.Random(20261129)
    positions = [int(num_chunks * 0.15), int(num_chunks * 0.50), int(num_chunks * 0.85)]
    salt_line = f"// Run ID: {run_salt}\n" if run_salt else ""
    parts = [f"{salt_line}Ниже приведён большой дамп Go-кода проекта. Внутри него в комментариях спрятаны 3 специальные метки (ALPHA, BETA, GAMMA).\n\n```go\n"]
    for i in range(num_chunks):
        if i == positions[0]:
            parts.append(NEEDLES[0][2] + "\n")
        elif i == positions[1]:
            parts.append(NEEDLES[1][2] + "\n")
        elif i == positions[2]:
            parts.append(NEEDLES[2][2] + "\n")
        parts.append(make_go_chunk(i, rng))
    parts.append(
        "```\n\n"
        "Задача:\n"
        "1. Найди все 3 спрятанные метки (ALPHA, BETA, GAMMA) и точно выпиши их значения.\n"
        "2. Напиши небольшой Go-файл (package audit, ~250-350 токенов) со структурой AuditSecrets, "
        "хранящей эти 3 найденных значения, функцией Validate() и табличным unit-тестом.\n"
        "Отвечай сразу по делу, без лишней воды."
    )
    return "".join(parts)

def count_tokens(url: str, model: str, text: str) -> int:
    req = urllib.request.Request(
        url + "/tokenize",
        data=json.dumps({"model": model, "prompt": text}).encode(),
        headers={"Content-Type": "application/json"},
    )
    with urllib.request.urlopen(req, timeout=60) as r:
        return json.load(r)["count"]

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--url", default="http://127.0.0.1:5840")
    ap.add_argument("--model", default="inkling-2-mini")
    ap.add_argument("--target-tokens", type=int, default=200000)
    ap.add_argument("--max-tokens", type=int, default=1024)
    ap.add_argument("--salt", default="")
    args = ap.parse_args()

    salt = args.salt or f"niah-{int(time.time())}"
    # Calibrate tokens per chunk using 100 chunks
    sample_toks = count_tokens(args.url, args.model, build_prompt(100, salt))
    toks_per_chunk = sample_toks / 100.0
    num_chunks = max(10, int((args.target_tokens - 150) / toks_per_chunk))
    prompt = build_prompt(num_chunks, salt)
    actual_toks = count_tokens(args.url, args.model, prompt)
    # Fine-tune once
    if abs(actual_toks - args.target_tokens) > 1500:
        num_chunks = int(num_chunks * (args.target_tokens / actual_toks))
        prompt = build_prompt(num_chunks, salt)
        actual_toks = count_tokens(args.url, args.model, prompt)

    print(f"Prepared NIAH prompt: chunks={num_chunks}, tokenized_len={actual_toks} tokens")

    body = {
        "model": args.model,
        "messages": [{"role": "user", "content": prompt}],
        "max_tokens": args.max_tokens,
        "temperature": 0.0,
        "stream": True,
        "stream_options": {"include_usage": True},
        "chat_template_kwargs": {"enable_thinking": False},
    }
    req = urllib.request.Request(
        args.url + "/v1/chat/completions",
        data=json.dumps(body).encode(),
        headers={"Content-Type": "application/json"},
    )

    t0 = time.perf_counter()
    t_first = None
    t_last = None
    out = []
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
                    out.append(tok)

    text = "".join(out)
    ttft = (t_first - t0) if t_first else 0.0
    gen_s = (t_last - t_first) if (t_first and t_last and t_last > t_first) else 0.001
    p_toks = usage["prompt_tokens"] if usage else actual_toks
    c_toks = usage["completion_tokens"] if usage else len(out)
    prefill_tps = p_toks / ttft if ttft > 0 else 0.0
    decode_tps = max(c_toks - 1, 1) / gen_s

    found = []
    for name, val, _ in NEEDLES:
        ok = val in text
        found.append((name, val, ok))

    print("\n=== NIAH 200K RESULT ===")
    print(f"prompt_tokens     : {p_toks}")
    print(f"completion_tokens : {c_toks}")
    print(f"TTFT (prefill)    : {ttft:.2f} s ({prefill_tps:.1f} tok/s)")
    print(f"decode_time       : {gen_s:.2f} s")
    print(f"decode_speed      : {decode_tps:.1f} tok/s")
    print(f"needles_found     : {sum(1 for _, _, ok in found if ok)}/{len(found)}")
    for name, val, ok in found:
        print(f"  - {name:5s} ({val}): {'FOUND' if ok else 'MISS'}")
    print("\n--- Model Output (first 1000 chars) ---")
    print(text[:1000])

if __name__ == "__main__":
    main()
