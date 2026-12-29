#!/usr/bin/env python3
"""Concurrency sweep simulating 1 main agent + up to 2 subagents.

Direct equivalent of ../vllm/scripts/agent_sweep.py, adapted for llama-server
(default http://localhost:8080/v1, auto-detected model id).

c=1: main only; c=2: main + sub1; c=3: main + sub1 + sub2. All requests in a
level start together. Each prompt is real Python stdlib source as "code
context" with a unique nonce prefix (defeats prefix caching across runs).
Fixed output length via ignore_eos so levels are comparable.

Usage:
  python3 benchmarks/agent_sweep.py --out benchmarks/sweep-qwen4-35b-a3b.json
  # For PARALLEL=2 servers (default in run-qwen4-35b-a3b.sh), test c=1,2:
  python3 benchmarks/agent_sweep.py --levels 1 2 --out benchmarks/sweep-qwen4-35b-a3b.json
"""
import argparse
import glob
import json
import os
import sys
import threading
import time
import urllib.parse
import urllib.request
import uuid
from pathlib import Path

DEFAULT_BASE = "http://localhost:8080/v1"

srcs = sorted(glob.glob("/usr/lib/python3*/**/*.py", recursive=True))
srcs = [s for s in srcs if os.path.getsize(s) > 4000]


def corpus(start, chars):
    buf, i = [], start
    while sum(map(len, buf)) < chars:
        with open(srcs[i % len(srcs)], errors="ignore") as f:
            buf.append(f"\n# ===== {srcs[i % len(srcs)]} =====\n" + f.read())
        i += 1
    return "".join(buf)[:chars]


# ~3.6 chars/token for Python source (identical to ../vllm/scripts/agent_sweep.py)
ROLES = {
    "main": (0,   58000, "You are the lead coding agent. Review the codebase below and write a detailed refactoring plan."),
    "sub1": (400, 22000, "You are a subagent. Find every function in the code below that handles errors and explain each."),
    "sub2": (800, 22000, "You are a subagent. Summarize the public API of the modules below in detail."),
}

LEVEL_ROLES = {
    1: ["main"],
    2: ["main", "sub1"],
    3: ["main", "sub1", "sub2"],
}


def detect_model_and_slots(base_url: str) -> tuple[str, int | None]:
    url = base_url.rstrip("/") + "/models"
    with urllib.request.urlopen(url, timeout=15) as r:
        model = json.loads(r.read())["data"][0]["id"]
    slots = None
    parsed = urllib.parse.urlparse(base_url)
    try:
        with urllib.request.urlopen(f"{parsed.scheme}://{parsed.netloc}/props", timeout=5) as r:
            props = json.loads(r.read())
            if isinstance(props.get("total_slots"), int):
                slots = props["total_slots"]
    except Exception:
        pass
    return model, slots


def run_one(chat_url, model, out_tokens, role, res):
    start, chars, task = ROLES[role]
    body = {
        "model": model,
        "stream": True,
        "temperature": 0,
        "max_tokens": out_tokens,
        "ignore_eos": True,
        "stream_options": {"include_usage": True},
        "messages": [{
            "role": "user",
            "content": f"[session {uuid.uuid4()}]\n{task}\n\n```python\n{corpus(start, chars)}\n```",
        }],
    }
    req = urllib.request.Request(chat_url, json.dumps(body).encode(), {"Content-Type": "application/json"})
    t0 = time.perf_counter()
    stamps = []
    usage = None
    timings = None
    with urllib.request.urlopen(req, timeout=1800) as r:
        for line in r:
            line = line.strip()
            if not line.startswith(b"data: ") or line == b"data: [DONE]":
                continue
            d = json.loads(line[6:])
            if d.get("usage"):
                usage = d["usage"]
            if d.get("timings"):
                timings = d["timings"]
            for ch in d.get("choices", []):
                dl = ch.get("delta", {})
                if dl.get("content") or dl.get("reasoning") or dl.get("reasoning_content"):
                    stamps.append(time.perf_counter())
    usage = usage or {}
    if not usage.get("completion_tokens") and timings and timings.get("predicted_n"):
        usage["completion_tokens"] = int(timings["predicted_n"])
    if not usage.get("prompt_tokens") and timings and timings.get("prompt_n"):
        usage["prompt_tokens"] = int(timings["prompt_n"])
    res[role] = dict(t0=t0, stamps=stamps, usage=usage)


def run_level(chat_url, model, out_tokens, roles):
    res = {}
    th = [threading.Thread(target=run_one, args=(chat_url, model, out_tokens, r, res)) for r in roles]
    for t in th:
        t.start()
    for t in th:
        t.join()
    out = {}
    for r in roles:
        x = res[r]
        s = x["stamps"]
        n = x["usage"].get("completion_tokens", len(s))
        ttft = (s[0] - x["t0"]) if s else float("nan")
        dec = ((n - 1) / (s[-1] - s[0])) if len(s) >= 2 and s[-1] > s[0] else float("nan")
        e2e = (s[-1] - x["t0"]) if s else float("nan")
        out[r] = dict(prompt=x["usage"].get("prompt_tokens", 0), ttft=ttft, decode=dec, e2e=e2e, n=n)
    # aggregate decode while ALL streams decode simultaneously
    if all(res[r]["stamps"] for r in roles):
        lo = max(res[r]["stamps"][0] for r in roles)
        hi = min(res[r]["stamps"][-1] for r in roles)
        cnt = sum(sum(1 for t in res[r]["stamps"] if lo <= t <= hi) for r in roles)
        agg = cnt / (hi - lo) if hi > lo else float("nan")
        window = hi - lo
    else:
        agg, window = float("nan"), 0.0
    out["_overlap"] = dict(
        agg=agg,
        window=window,
        wall=max(o["e2e"] for k, o in out.items() if not k.startswith("_")),
        total_tokens=sum(out[r]["n"] for r in roles),
    )
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("out_pos", nargs="?", default=None, help="Optional positional output JSON path")
    ap.add_argument("--base-url", default=None, help="OpenAI-compatible base URL (default: http://localhost:8080/v1)")
    ap.add_argument("--model", default=os.environ.get("MODEL"), help="Model ID (default: auto-detect from /v1/models)")
    ap.add_argument("--out-tokens", type=int, default=int(os.environ.get("OUT_TOKENS", 400)))
    ap.add_argument("--reps", type=int, default=int(os.environ.get("REPS", 2)))
    ap.add_argument("--levels", nargs="+", type=int, choices=[1, 2, 3], default=[1, 2, 3],
                    help="Concurrency levels to sweep (default: 1 2 3)")
    ap.add_argument("--out", default=None, help="Output JSON path (default: sweep.json)")
    ap.add_argument("--dry-run", action="store_true", help="Print resolved config without calling the server")
    args = ap.parse_args()

    env_url = os.environ.get("URL")
    if args.base_url:
        base_url = args.base_url.rstrip("/")
        chat_url = base_url + "/chat/completions"
    elif env_url:
        chat_url = env_url
        base_url = env_url.removesuffix("/chat/completions")
    else:
        base_url = DEFAULT_BASE
        chat_url = base_url + "/chat/completions"

    out_path = Path(args.out or args.out_pos or "sweep.json")

    if args.dry_run:
        print(f"[dry-run] chat_url={chat_url} model={args.model or '(auto-detect)'} "
              f"levels={args.levels} out_tokens={args.out_tokens} reps={args.reps} "
              f"corpus_files={len(srcs)} out={out_path}")
        for lvl in args.levels:
            roles = LEVEL_ROLES[lvl]
            sizes = ", ".join(f"{r}:{len(corpus(ROLES[r][0], ROLES[r][1]))}ch" for r in roles)
            print(f"  c={lvl}: {sizes}")
        return

    model, slots = (args.model, None) if args.model else detect_model_and_slots(base_url)
    if slots is not None and max(args.levels) > slots:
        print(f"WARNING: max level c={max(args.levels)} exceeds llama-server total_slots={slots}; "
              f"higher concurrency will queue.", file=sys.stderr)

    print(f"# chat_url={chat_url}  model={model}  levels={args.levels}  out_tokens={args.out_tokens}  reps={args.reps}", flush=True)
    print("warm-up...", flush=True)
    run_level(chat_url, model, args.out_tokens, ["sub1"])

    allres = {}
    for c in args.levels:
        roles = LEVEL_ROLES[c]
        allres[c] = []
        for rep in range(args.reps):
            o = run_level(chat_url, model, args.out_tokens, roles)
            allres[c].append(o)
            print(
                f"c={c} rep={rep}: "
                + "  ".join(
                    f"{r}: pp={o[r]['prompt']} ttft={o[r]['ttft']:.1f}s dec={o[r]['decode']:.1f}t/s"
                    for r in roles
                )
                + f"  | overlap agg={o['_overlap']['agg']:.1f}t/s over {o['_overlap']['window']:.1f}s"
                + f"  wall={o['_overlap']['wall']:.1f}s",
                flush=True,
            )

    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(allres, indent=1) + "\n")
    print(f"wrote {out_path}")


if __name__ == "__main__":
    main()
