#!/usr/bin/env python3
"""Repeatable single-device Terminal-Bench 2.1 benchmark runner for local LLMs.

Direct equivalent of ../vllm/benchmarks/terminalbench.py, adapted for
llama-server (http://localhost:8080/v1) while remaining 100% compatible with
vLLM and other OpenAI-compatible servers so JSON reports can be compared
side-by-side across repos.

Runs the fixed, 100%-arm64-oracle-verified 10-task subset of Terminal-Bench 2.1
via Harbor (`terminus-2` agent) and records:

  * Pass rate (overall + per-task breakdown)
  * Overall tokens/sec:
      - API tok/s           : total output tokens / total LLM API request time
      - Server decode tok/s : Δtokens / Δdecode_time from /metrics
                              (llamacpp:* when started with --metrics, or vllm:*)
      - Wall-clock tok/s    : total output tokens / total benchmark wall time
  * Token & latency totals (prompt, output, episodes/turns)

All 10 tasks are unmodified Terminal-Bench 2.1 tasks verified to build natively
on aarch64 (`--force-build`) and pass Harbor's `oracle` agent (10/10) with
<= 2 GB container RAM and 0 GPU requirements.

Usage:
  # Benchmark whichever model is currently served on http://localhost:8080/v1
  python3 benchmarks/terminalbench.py --out benchmarks/results-tb21-qwen4-35b-a3b-ud-q8.json

  # Compare llama.cpp and vLLM runs side-by-side (including per-task matrix)
  python3 benchmarks/terminalbench.py --per-task --compare \\
    benchmarks/results-tb21-*.json ../vllm/benchmarks/results-tb21-*.json
"""
import argparse
import datetime
import json
import os
import re
import shutil
import subprocess
import sys
import time
import urllib.error
import urllib.parse
import urllib.request
from pathlib import Path

DATASET = "terminal-bench/terminal-bench-2-1"

# 10 unmodified Terminal-Bench 2.1 tasks verified on DGX Spark (aarch64):
# 7 medium + 3 hard across 5 domains, all <=2 GiB RAM, 0 GPU, <=900s timeout,
# all verified 1.0 with `harbor run -a oracle --force-build`.
SPARK_TASKS = [
    ("terminal-bench/cancel-async-tasks",       "hard",   "software-engineering"),
    ("terminal-bench/configure-git-webserver",  "hard",   "system-administration"),
    ("terminal-bench/db-wal-recovery",          "medium", "file-operations"),
    ("terminal-bench/fix-code-vulnerability",   "hard",   "security"),
    ("terminal-bench/log-summary-date-ranges",  "medium", "data-processing"),
    ("terminal-bench/nginx-request-logging",    "medium", "system-administration"),
    ("terminal-bench/openssl-selfsigned-cert",  "medium", "security"),
    ("terminal-bench/polyglot-c-py",            "medium", "software-engineering"),
    ("terminal-bench/regex-log",                "medium", "data-processing"),
    ("terminal-bench/sqlite-with-gcov",         "medium", "system-administration"),
]

TASK_META = {name: {"difficulty": diff, "category": cat} for name, diff, cat in SPARK_TASKS}

VLLM_PROM_METRICS = (
    "vllm:generation_tokens_total",
    "vllm:prompt_tokens_total",
    "vllm:prompt_tokens_cached_total",
    "vllm:request_decode_time_seconds_sum",
    "vllm:request_decode_time_seconds_count",
    "vllm:request_prefill_time_seconds_sum",
    "vllm:request_prefill_time_seconds_count",
    "vllm:e2e_request_latency_seconds_sum",
    "vllm:e2e_request_latency_seconds_count",
)

LLAMACPP_PROM_METRICS = (
    "llamacpp:tokens_predicted_total",
    "llamacpp:tokens_predicted_seconds_total",
    "llamacpp:prompt_tokens_total",
    "llamacpp:prompt_seconds_total",
    "llamacpp:n_decode_total",
)


def _origin(base_url: str) -> str:
    parsed = urllib.parse.urlparse(base_url)
    return f"{parsed.scheme}://{parsed.netloc}"


def detect_server_props(base_url: str) -> dict:
    """Query llama-server's /props endpoint if available (returns {} on vLLM)."""
    url = _origin(base_url) + "/props"
    try:
        req = urllib.request.Request(url, headers={"Authorization": "Bearer local-llama"})
        with urllib.request.urlopen(req, timeout=5) as resp:
            data = json.loads(resp.read().decode("utf-8"))
        return data if isinstance(data, dict) else {}
    except Exception:
        return {}


def detect_server_model(base_url: str) -> tuple[str, int, int | None]:
    """Query /v1/models (and llama-server /props) and return (model_id, max_model_len, total_slots)."""
    url = base_url.rstrip("/") + "/models"
    req = urllib.request.Request(url, headers={"Authorization": "Bearer local-llama"})
    with urllib.request.urlopen(req, timeout=15) as resp:
        data = json.loads(resp.read().decode("utf-8"))
    models = data.get("data") or []
    if not models:
        raise RuntimeError(f"No models returned by {url}")
    m = models[0]
    model_id = m["id"]

    props = detect_server_props(base_url)
    total_slots = None
    if isinstance(props.get("total_slots"), int):
        total_slots = props["total_slots"]

    # Prefer vLLM's explicit max_model_len, then llama-server's per-slot n_ctx from /props,
    # then llama-server's meta.n_ctx_train, else fallback to 131072.
    max_len = m.get("max_model_len")
    if not max_len:
        dgs = props.get("default_generation_settings") or {}
        if dgs.get("n_ctx"):
            max_len = dgs["n_ctx"]
    if not max_len:
        meta = m.get("meta") or {}
        if meta.get("n_ctx_train"):
            max_len = meta["n_ctx_train"]
    return model_id, int(max_len or 131072), total_slots


def scrape_server_metrics(base_url: str) -> tuple[str | None, dict[str, float] | None]:
    """Scrape cumulative Prometheus counters from <origin>/metrics (llamacpp:* or vllm:*)."""
    metrics_url = _origin(base_url) + "/metrics"
    try:
        with urllib.request.urlopen(metrics_url, timeout=5) as resp:
            text = resp.read().decode("utf-8", errors="ignore")
    except Exception:
        return None, None

    all_metrics = VLLM_PROM_METRICS + LLAMACPP_PROM_METRICS
    totals: dict[str, float] = {}
    for line in text.splitlines():
        if not line or line.startswith("#"):
            continue
        for metric in all_metrics:
            if line.startswith(metric) and (
                len(line) == len(metric) or line[len(metric)] in ("{", " ")
            ):
                parts = line.rsplit(" ", 1)
                if len(parts) == 2:
                    try:
                        val = float(parts[1])
                        totals[metric] = totals.get(metric, 0.0) + val
                    except ValueError:
                        pass
                break

    if not totals:
        return None, None
    if any(k.startswith("llamacpp:") for k in totals):
        return "llamacpp", totals
    if any(k.startswith("vllm:") for k in totals):
        return "vllm", totals
    return None, None


def find_harbor_bin() -> str:
    found = shutil.which("harbor")
    if found:
        return found
    candidate = Path.home() / ".local" / "bin" / "harbor"
    if candidate.exists():
        return str(candidate)
    raise FileNotFoundError(
        "harbor CLI not found. Install with: uv tool install harbor"
    )


def slugify(text: str) -> str:
    return re.sub(r"[^a-zA-Z0-9._-]+", "-", text).strip("-").lower()


def parse_iso_duration(block: dict | None) -> float | None:
    if not block or not block.get("started_at") or not block.get("finished_at"):
        return None
    t0 = datetime.datetime.fromisoformat(block["started_at"].replace("Z", "+00:00"))
    t1 = datetime.datetime.fromisoformat(block["finished_at"].replace("Z", "+00:00"))
    return max(0.0, (t1 - t0).total_seconds())


def parse_harbor_job(
    job_dir: Path,
    model_id: str,
    max_model_len: int,
    base_url: str,
    concurrency: int,
    wall_sec: float,
    metrics_backend: str | None,
    m_before: dict[str, float] | None,
    m_after: dict[str, float] | None,
    reasoning_effort: str | None,
    temperature: float | None,
    selected_tasks: list[str],
    label: str | None = None,
    total_slots: int | None = None,
) -> dict:
    trials = []
    total_input = 0
    total_output = 0
    total_cache = 0
    total_api_sec = 0.0
    total_agent_exec_sec = 0.0
    total_episodes = 0
    n_passed = 0
    n_errored = 0

    for trial_result_path in sorted(job_dir.glob("*/result.json")):
        d = json.loads(trial_result_path.read_text())
        task_name = d.get("task_name", trial_result_path.parent.name)
        meta = TASK_META.get(task_name, {})

        verifier_res = d.get("verifier_result") or {}
        rewards = verifier_res.get("rewards") or {}
        reward = rewards.get("reward")
        passed = bool(reward is not None and float(reward) >= 1.0)
        exc_info = d.get("exception_info")
        exc_type = exc_info.get("exception_type") if exc_info else None
        if exc_type:
            n_errored += 1
        if passed:
            n_passed += 1

        ar = d.get("agent_result") or {}
        in_tok = int(ar.get("n_input_tokens") or 0)
        out_tok = int(ar.get("n_output_tokens") or 0)
        cache_tok = int(ar.get("n_cache_tokens") or 0)
        ar_meta = ar.get("metadata") or {}
        episodes = int(ar_meta.get("n_episodes") or 0)
        api_times_ms = ar_meta.get("api_request_times_msec") or []
        api_sec = sum(float(x) for x in api_times_ms) / 1000.0
        exec_sec = parse_iso_duration(d.get("agent_execution"))
        trial_sec = parse_iso_duration(d)

        total_input += in_tok
        total_output += out_tok
        total_cache += cache_tok
        total_api_sec += api_sec
        total_episodes += episodes
        if exec_sec is not None:
            total_agent_exec_sec += exec_sec

        trials.append({
            "task": task_name,
            "difficulty": meta.get("difficulty", ""),
            "category": meta.get("category", ""),
            "passed": passed,
            "reward": float(reward) if reward is not None else None,
            "exception": exc_type,
            "episodes": episodes,
            "input_tokens": in_tok,
            "output_tokens": out_tok,
            "api_time_sec": round(api_sec, 2),
            "api_tok_s": round(out_tok / api_sec, 2) if api_sec > 0 else None,
            "agent_exec_sec": round(exec_sec, 2) if exec_sec is not None else None,
            "trial_wall_sec": round(trial_sec, 2) if trial_sec is not None else None,
        })

    n_total = len(trials)
    pass_rate = (n_passed / n_total) if n_total else 0.0
    api_tok_s = (total_output / total_api_sec) if total_api_sec > 0 else None
    wall_tok_s = (total_output / wall_sec) if wall_sec > 0 else None

    vllm_metrics = None
    llamacpp_metrics = None
    server_decode_tok_s = None
    server_e2e_tok_s = None

    if m_before and m_after and metrics_backend == "vllm":
        delta = {k: max(0.0, m_after.get(k, 0.0) - m_before.get(k, 0.0)) for k in VLLM_PROM_METRICS}
        gen_tok = delta["vllm:generation_tokens_total"]
        prompt_tok = delta["vllm:prompt_tokens_total"]
        cached_tok = delta["vllm:prompt_tokens_cached_total"]
        dec_sec = delta["vllm:request_decode_time_seconds_sum"]
        prefill_sec = delta["vllm:request_prefill_time_seconds_sum"]
        e2e_sec = delta["vllm:e2e_request_latency_seconds_sum"]
        vllm_metrics = {
            "generation_tokens": int(round(gen_tok)),
            "prompt_tokens": int(round(prompt_tok)),
            "prompt_tokens_cached": int(round(cached_tok)),
            "prefix_cache_hit_rate": round(cached_tok / prompt_tok, 4) if prompt_tok > 0 else None,
            "decode_time_sum_sec": round(dec_sec, 2),
            "prefill_time_sum_sec": round(prefill_sec, 2),
            "e2e_latency_sum_sec": round(e2e_sec, 2),
            "decode_tok_s": round(gen_tok / dec_sec, 2) if dec_sec > 0 else None,
            "e2e_tok_s": round(gen_tok / e2e_sec, 2) if e2e_sec > 0 else None,
            "aggregate_wall_tok_s": round(gen_tok / wall_sec, 2) if wall_sec > 0 else None,
        }
        server_decode_tok_s = vllm_metrics["decode_tok_s"]
        server_e2e_tok_s = vllm_metrics["e2e_tok_s"]
    elif m_before and m_after and metrics_backend == "llamacpp":
        delta = {k: max(0.0, m_after.get(k, 0.0) - m_before.get(k, 0.0)) for k in LLAMACPP_PROM_METRICS}
        gen_tok = delta["llamacpp:tokens_predicted_total"]
        prompt_tok = delta["llamacpp:prompt_tokens_total"]
        dec_sec = delta["llamacpp:tokens_predicted_seconds_total"]
        prefill_sec = delta["llamacpp:prompt_seconds_total"]
        e2e_sec = dec_sec + prefill_sec
        llamacpp_metrics = {
            "generation_tokens": int(round(gen_tok)),
            "prompt_tokens": int(round(prompt_tok)),
            "decode_calls": int(round(delta["llamacpp:n_decode_total"])),
            "decode_time_sum_sec": round(dec_sec, 2),
            "prefill_time_sum_sec": round(prefill_sec, 2),
            "e2e_latency_sum_sec": round(e2e_sec, 2),
            "decode_tok_s": round(gen_tok / dec_sec, 2) if dec_sec > 0 else None,
            "prefill_tok_s": round(prompt_tok / prefill_sec, 2) if prefill_sec > 0 else None,
            "e2e_tok_s": round(gen_tok / e2e_sec, 2) if e2e_sec > 0 else None,
            "aggregate_wall_tok_s": round(gen_tok / wall_sec, 2) if wall_sec > 0 else None,
        }
        server_decode_tok_s = llamacpp_metrics["decode_tok_s"]
        server_e2e_tok_s = llamacpp_metrics["e2e_tok_s"]

    return {
        "benchmark": "terminal-bench-2.1-spark10",
        "dataset": DATASET,
        "agent": "terminus-2",
        "timestamp": datetime.datetime.now(datetime.timezone.utc).isoformat(),
        "label": label,
        "model": model_id,
        "max_model_len": max_model_len,
        "server_slots": total_slots,
        "base_url": base_url,
        "concurrency": concurrency,
        "reasoning_effort": reasoning_effort,
        "temperature": temperature,
        "tasks_requested": selected_tasks,
        "harbor_job_dir": str(job_dir),
        "summary": {
            "passed": n_passed,
            "total": n_total,
            "errored": n_errored,
            "pass_rate": round(pass_rate, 4),
            "pass_rate_pct": round(pass_rate * 100.0, 1),
            "total_input_tokens": total_input,
            "total_output_tokens": total_output,
            "total_episodes": total_episodes,
            "total_api_time_sec": round(total_api_sec, 2),
            "total_agent_exec_sec": round(total_agent_exec_sec, 2),
            "wall_time_sec": round(wall_sec, 2),
            "overall_api_tok_s": round(api_tok_s, 2) if api_tok_s is not None else None,
            "overall_wall_tok_s": round(wall_tok_s, 2) if wall_tok_s is not None else None,
            "server_decode_tok_s": server_decode_tok_s,
            "server_e2e_tok_s": server_e2e_tok_s,
            "vllm_decode_tok_s": vllm_metrics["decode_tok_s"] if vllm_metrics else None,
            "vllm_e2e_tok_s": vllm_metrics["e2e_tok_s"] if vllm_metrics else None,
        },
        "vllm_metrics": vllm_metrics,
        "llamacpp_metrics": llamacpp_metrics,
        "trials": trials,
    }


def print_summary(res: dict) -> None:
    s = res["summary"]
    vm = res.get("vllm_metrics")
    lm = res.get("llamacpp_metrics")
    title = res.get("label") or res["model"]
    print("\n" + "=" * 78)
    print(f"Terminal-Bench 2.1 (Spark 10-Task Suite) — {title}")
    print("=" * 78)
    print(f"  Pass rate            : {s['passed']}/{s['total']} ({s['pass_rate_pct']:.1f}%)"
          + (f"  [{s['errored']} errored]" if s["errored"] else ""))
    print(f"  Overall API tok/s    : {s['overall_api_tok_s']} tok/s  "
          f"({s['total_output_tokens']:,} out tokens / {s['total_api_time_sec']:.1f}s API time)")
    if vm and vm.get("decode_tok_s") is not None:
        print(f"  vLLM Decode tok/s    : {vm['decode_tok_s']} tok/s  "
              f"(e2e: {vm['e2e_tok_s']} tok/s, prefix cache hit: "
              f"{(vm['prefix_cache_hit_rate'] or 0)*100:.1f}%)")
    if lm and lm.get("decode_tok_s") is not None:
        print(f"  llama.cpp Decode t/s : {lm['decode_tok_s']} tok/s  "
              f"(e2e: {lm['e2e_tok_s']} tok/s, prefill: {lm.get('prefill_tok_s')} tok/s)")
    print(f"  Wall-clock tok/s     : {s['overall_wall_tok_s']} tok/s  "
          f"(wall time: {s['wall_time_sec']:.1f}s, concurrency={res['concurrency']})")
    print(f"  Total prompt tokens  : {s['total_input_tokens']:,}  |  Total turns: {s['total_episodes']}")
    print("-" * 78)
    print(f"  {'Task':34s} {'Diff':6s} {'Pass':5s} {'Turns':5s} {'OutTok':8s} {'API t/s':8s} {'Wall':7s}")
    print("-" * 78)
    for t in res["trials"]:
        short = t["task"].replace("terminal-bench/", "")
        status = "PASS" if t["passed"] else ("ERR" if t["exception"] else "FAIL")
        tok_s = f"{t['api_tok_s']:.1f}" if t["api_tok_s"] is not None else "-"
        wall = f"{t['trial_wall_sec']:.0f}s" if t["trial_wall_sec"] is not None else "-"
        print(f"  {short:34s} {t['difficulty']:6s} {status:5s} {t['episodes']:5d} "
              f"{t['output_tokens']:8d} {tok_s:>8s} {wall:>7s}")
    print("=" * 78)


def compare_results(paths: list[str], per_task: bool = False) -> None:
    rows = [json.loads(Path(p).read_text()) for p in paths]
    print("\n" + "=" * 104)
    print("Terminal-Bench 2.1 (Spark 10-Task Suite) — Model Comparison")
    print("=" * 104)
    header = (
        f"{'Model':40s} {'Pass':11s} {'API t/s':9s} {'Srv Dec':9s} "
        f"{'Wall t/s':9s} {'OutTok':9s} {'Wall':8s} {'c':>2s}"
    )
    print(header)
    print("-" * 104)
    for r in rows:
        s = r["summary"]
        name = (r.get("label") or r["model"])[:40]
        pr = f"{s['passed']}/{s['total']} ({s['pass_rate_pct']:.0f}%)"
        api_ts = f"{s['overall_api_tok_s']:.1f}" if s.get("overall_api_tok_s") else "-"
        dec_val = s.get("server_decode_tok_s") or s.get("vllm_decode_tok_s")
        dec_ts = f"{dec_val:.1f}" if dec_val else "-"
        wall_ts = f"{s['overall_wall_tok_s']:.1f}" if s.get("overall_wall_tok_s") else "-"
        wall = f"{s['wall_time_sec']/60:.1f}m"
        print(
            f"{name:40s} {pr:11s} {api_ts:>9s} {dec_ts:>9s} "
            f"{wall_ts:>9s} {s['total_output_tokens']:9d} {wall:>8s} {r['concurrency']:2d}"
        )
    print("=" * 104)

    if per_task:
        col_w = 18
        names = [((r.get("label") or r["model"]).split("/")[-1])[:col_w] for r in rows]
        trial_maps = [{t["task"]: t for t in r.get("trials", [])} for r in rows]
        all_tasks = [t for t, _, _ in SPARK_TASKS]
        for tm in trial_maps:
            for t in tm:
                if t not in all_tasks:
                    all_tasks.append(t)
        width = 30 + len(names) * (col_w + 1)
        print("\n" + "-" * width)
        print(f"{'Task':30s}" + "".join(f" {n:>{col_w}s}" for n in names))
        print("-" * width)
        for task in all_tasks:
            short = task.replace("terminal-bench/", "")[:30]
            cells = []
            for tm in trial_maps:
                t = tm.get(task)
                if not t:
                    cells.append(f"{'-':>{col_w}s}")
                else:
                    st = "PASS" if t["passed"] else ("ERR" if t.get("exception") else "FAIL")
                    ts = f"{t['api_tok_s']:.1f}t/s" if t.get("api_tok_s") else "-"
                    cells.append(f"{st + ' ' + ts:>{col_w}s}")
            print(f"{short:30s}" + "".join(f" {c}" for c in cells))
        print("-" * width)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--base-url", default="http://localhost:8080/v1",
                    help="OpenAI-compatible base URL (default: http://localhost:8080/v1)")
    ap.add_argument("--model", default=None,
                    help="Served model ID (default: auto-detect from /v1/models)")
    ap.add_argument("--label", default=None,
                    help="Optional human label stored in JSON & shown in --compare (e.g. 'Qwen4-35B-A3B UD-Q8_K_XL')")
    ap.add_argument("--max-model-len", type=int, default=None,
                    help="Override detected per-slot max_model_len")
    ap.add_argument("--max-output-tokens", type=int, default=None,
                    help="Per-turn max output tokens (default: min(32768, max_model_len//2))")
    ap.add_argument("--concurrency", "-n", type=int, default=2,
                    help="Concurrent Harbor trials (default: 2, matching PARALLEL=2)")
    ap.add_argument("--effort", default=None,
                    help="Optional reasoning effort passed to terminus-2")
    ap.add_argument("--temperature", type=float, default=None,
                    help="Optional temperature override (default: server default)")
    ap.add_argument("--tasks", nargs="+", default=None,
                    help="Subset of task names to run (default: all 10 Spark suite tasks)")
    ap.add_argument("--jobs-dir", default="logs/harbor-jobs",
                    help="Directory for raw Harbor job outputs")
    ap.add_argument("--out", default=None,
                    help="Path to write JSON summary report")
    ap.add_argument("--compare", nargs="+", default=None,
                    help="Compare two or more saved JSON result files and exit")
    ap.add_argument("--per-task", action="store_true",
                    help="With --compare, also print a per-task PASS/FAIL + API tok/s table")
    ap.add_argument("--dry-run", action="store_true",
                    help="Print resolved Harbor command and run harbor --dry-run")
    args = ap.parse_args()

    if args.compare:
        compare_results(args.compare, per_task=args.per_task)
        return 0

    harbor_bin = find_harbor_bin()
    total_slots = None
    try:
        detected_model, detected_max_len, total_slots = detect_server_model(args.base_url)
    except Exception as exc:
        if args.dry_run and args.model:
            detected_model = args.model
            detected_max_len = args.max_model_len or 262144
            print(f">>> [dry-run] Server unreachable ({exc}); using --model={detected_model}, "
                  f"max_model_len={detected_max_len}", file=sys.stderr)
        else:
            raise

    model_id = args.model or detected_model
    max_model_len = args.max_model_len or detected_max_len
    max_output_tokens = args.max_output_tokens or min(32768, max_model_len // 2)

    if total_slots is not None and args.concurrency > total_slots:
        print(f"WARNING: --concurrency={args.concurrency} exceeds llama-server total_slots={total_slots}; "
              f"extra trials will queue behind busy slots.", file=sys.stderr)

    selected_tasks = []
    if args.tasks:
        for t in args.tasks:
            selected_tasks.append(t if "/" in t else f"terminal-bench/{t}")
    else:
        selected_tasks = [t for t, _, _ in SPARK_TASKS]

    stamp = datetime.datetime.now().strftime("%Y%m%d-%H%M%S")
    model_slug = slugify((args.label or model_id).split("/")[-1])
    job_name = f"tb21-{model_slug}-{stamp}"
    jobs_dir = Path(args.jobs_dir).resolve()
    jobs_dir.mkdir(parents=True, exist_ok=True)

    out_path = Path(args.out) if args.out else Path("benchmarks") / f"results-tb21-{model_slug}.json"
    out_path.parent.mkdir(parents=True, exist_ok=True)

    model_info = {
        "max_input_tokens": max_model_len,
        "max_output_tokens": max_output_tokens,
        "input_cost_per_token": 0,
        "output_cost_per_token": 0,
        "cache_read_input_token_cost": 0,
        "cache_creation_input_token_cost": 0,
    }

    cmd = [
        harbor_bin, "run",
        "-d", DATASET,
        "-a", "terminus-2",
        "-m", f"openai/{model_id}",
        "--base-url", args.base_url,
        "--api-key-name", "OPENAI_API_KEY",
        "--force-build",
        "-n", str(args.concurrency),
        "-o", str(jobs_dir),
        "--job-name", job_name,
        "--ak", f"model_info={json.dumps(model_info, separators=(',', ':'))}",
        "-y",
    ]
    for task in selected_tasks:
        cmd.extend(["-i", task])
    if args.effort:
        cmd.extend(["--effort", args.effort])
    if args.temperature is not None:
        cmd.extend(["--ak", f"temperature={args.temperature}"])
    if args.dry_run:
        cmd.append("--dry-run")

    env = os.environ.copy()
    env.setdefault("OPENAI_API_KEY", "local-llama")

    print(f">>> Model       : {model_id} (per-slot max_model_len={max_model_len}"
          + (f", slots={total_slots}" if total_slots is not None else "") + ")")
    if args.label:
        print(f">>> Label       : {args.label}")
    print(f">>> Endpoint    : {args.base_url}")
    print(f">>> Tasks       : {len(selected_tasks)} tasks from {DATASET}")
    print(f">>> Concurrency : {args.concurrency}")
    print(f">>> Job dir     : {jobs_dir / job_name}")
    print(f">>> Result JSON : {out_path}")

    if args.dry_run:
        return subprocess.call(cmd, env=env)

    metrics_backend, m_before = scrape_server_metrics(args.base_url)
    if metrics_backend:
        print(f">>> Metrics     : {metrics_backend} Prometheus /metrics detected")
    else:
        print(">>> Metrics     : /metrics unavailable (start llama-server with --metrics for server decode tok/s)")

    t0 = time.perf_counter()
    rc = subprocess.call(cmd, env=env)
    wall_sec = time.perf_counter() - t0
    _, m_after = scrape_server_metrics(args.base_url)

    job_dir = jobs_dir / job_name
    if not job_dir.exists():
        print(f"ERROR: Harbor job directory not found: {job_dir}", file=sys.stderr)
        return rc or 1

    report = parse_harbor_job(
        job_dir=job_dir,
        model_id=model_id,
        max_model_len=max_model_len,
        base_url=args.base_url,
        concurrency=args.concurrency,
        wall_sec=wall_sec,
        metrics_backend=metrics_backend,
        m_before=m_before,
        m_after=m_after,
        reasoning_effort=args.effort,
        temperature=args.temperature,
        selected_tasks=selected_tasks,
        label=args.label,
        total_slots=total_slots,
    )
    out_path.write_text(json.dumps(report, indent=2) + "\n")
    print_summary(report)
    print(f"Saved JSON report to: {out_path}")
    return rc


if __name__ == "__main__":
    raise SystemExit(main())
