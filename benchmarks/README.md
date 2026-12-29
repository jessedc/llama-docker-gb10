# Benchmarks for `llama-docker` (DGX Spark / GB10)

Apples-to-apples equivalents of the benchmark harness in `../vllm/benchmarks`
(and `../vllm/scripts/agent_sweep.py`), targeting `llama-server` on
`http://localhost:8080/v1` with identical workloads, grading, and JSON output
schemas so results can be compared directly across `llama.cpp` and `vLLM`.

## Suites

| Script | Workload | Metrics | Default Endpoint |
|--------|----------|---------|------------------|
| [`terminalbench.py`](./terminalbench.py) | Fixed 10-task arm64-verified subset of **Terminal-Bench 2.1** (`terminus-2` agent via Harbor, `c=2`) | Pass rate (10 tasks), API tok/s, server decode tok/s (if `--metrics`), wall-clock tok/s, turns & token totals | `http://localhost:8080/v1` |
| [`toolbench.py`](./toolbench.py) | 8 deterministic tools × 5 multi-turn/parallel tasks × 3 trials (15 runs) | Final-answer accuracy, tool-selection accuracy, malformed-JSON count, e2e wall-clock tok/s, TTFT | `http://localhost:8080/v1` |
| [`agent_sweep.py`](./agent_sweep.py) | 1/2/3-stream concurrency sweep (1 main coding agent + up to 2 subagents, fixed 400 output tokens) | Per-stream TTFT & decode tok/s, simultaneous overlap aggregate tok/s | `http://localhost:8080/v1` |

## Running against `Qwen4-35B-A3B` (`UD-Q8_K_XL` or `UD-Q4_K_XL`)

Start `run-qwen4-35b-a3b.sh` (`--metrics` is enabled by default via
`METRICS=1`, so `terminalbench.py` automatically captures server-side
`llamacpp:*` Prometheus decode throughput alongside Harbor's API tok/s):

```bash
DETACH=1 ./run-qwen4-35b-a3b.sh                       # default: UD-Q8_K_XL (59.06 GiB)
DETACH=1 QUANT=UD-Q4_K_XL ./run-qwen4-35b-a3b.sh      # faster/smaller: UD-Q4_K_XL (34.10 GiB)
```

### 1. Terminal-Bench 2.1 (Spark 10-Task Suite)

```bash
python3 benchmarks/terminalbench.py \
  --label "Qwen4-35B-A3B (UD-Q8_K_XL, mtp)" \
  --out benchmarks/results-tb21-qwen4-35b-a3b-ud-q8-mtp.json
```

Compare directly against the saved vLLM baselines:

```bash
python3 benchmarks/terminalbench.py --per-task --compare \
  benchmarks/results-tb21-*.json \
  ../vllm/benchmarks/results-tb21-*.json
```

### 2. Multi-Turn Tool Calling (`toolbench.py`)

```bash
python3 benchmarks/toolbench.py \
  --trials 3 \
  --label "Qwen4-35B-A3B (UD-Q8_K_XL, mtp)" \
  --out benchmarks/results-toolbench-qwen4-35b-a3b-ud-q8-mtp.json

python3 benchmarks/toolbench.py --compare \
  benchmarks/results-toolbench-*.json \
  ../vllm/benchmarks/results-unsloth-nvfp4-mtp.json \
  ../vllm/benchmarks/results-prismascout-dflash-2396a611-n10.json
```

### 3. Agent Concurrency Sweep (`agent_sweep.py`)

`run-qwen4-35b-a3b.sh` defaults to `PARALLEL=2` (2 × 512K slots). Use
`--levels 1 2` to match the 2-slot default (or `PARALLEL=3 CTX=1572864` to test
`c=3` without slot queuing):

```bash
python3 benchmarks/agent_sweep.py --levels 1 2 \
  --out benchmarks/sweep-qwen4-35b-a3b-ud-q8-mtp.json
```

## vLLM Reference Baselines (`../vllm/benchmarks`)

### Terminal-Bench 2.1 (Spark 10-Task Suite, `c=2`, `terminus-2`)

| Model (vLLM) | Pass Rate | Errored | API tok/s | vLLM Decode tok/s | Wall tok/s | Out Tokens | Wall Time |
|---|---:|---:|---:|---:|---:|---:|---:|
| `thinkingmachines/Inkling-2-Mini` (262K ctx) | 5/10 (50%) | 2 | 25.3 | 27.0 | 33.4 | 96,689 | 48.3m |
| `meta-models/Muse-Glimmer-1.5-30B-NVFP4` (1M ctx, DFlash2) | 7/10 (70%) | 2 | 32.1 | 36.2 | 44.6 | 108,900 | 40.7m |

### ToolBench (5 tasks × 3 trials = 15 runs)

| Model (vLLM) | Final Acc | Tool Sel | Bad JSON | e2e tok/s | Mean Wall | Out Tokens |
|---|---:|---:|---:|---:|---:|---:|
| `unsloth/Qwen3.6-27B-NVFP4` (MTP) | 15/15 (100%) | 100% | 0/36 | 21.6 | 20.4s | 6,628 |
| `PrismaSCOUT` NVFP4 (DFlash, original) | 14/15 (93%) | 93% | 0/34 | 41.1 | 17.9s | 11,040 |
| `PrismaSCOUT` NVFP4 (DFlash `2396a611`, n=5) | 15/15 (100%) | 100% | 0/36 | 31.6 | 13.1s | 6,198 |
| `PrismaSCOUT` NVFP4 (DFlash `2396a611`, n=10) | 14/15 (93%) | 100% | 0/36 | 34.4 | 10.2s | 5,249 |

## Qwen4-35B-A3B Results (2 quants × 3 reasoning levels, `llama.cpp` `b13792`, MTP `DRAFT_MAX=2`)

All 18 result JSONs are saved in this directory (`results-tb21-qwen4-35b-a3b-*.json`,
`results-toolbench-qwen4-35b-a3b-*.json`, `sweep-qwen4-35b-a3b-*.json`).

### Terminal-Bench 2.1 (Spark 10-Task Suite, `c=2`, `terminus-2`)

| Quant | Effort | Pass | Err | API t/s | Srv Dec | Wall t/s | Out Tokens | Wall Time |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| **`UD-Q4_K_XL`** | **`low`** | **9/10 (90%)** | **0** | **59.3** | **61.8** | 67.1 | **132,358** | **32.9m** |
| `UD-Q4_K_XL` | `high` (default) | 9/10 (90%) | 3 | 54.9 | 56.5 | 70.5 | 225,975 | 53.4m |
| `UD-Q4_K_XL` | `xhigh` | 9/10 (90%) | 4 | 55.1 | 55.8 | **73.6** | 273,078 | 61.9m |
| **`UD-Q8_K_XL`** | **`low`** | **9/10 (90%)** | **1** | 35.0 | 36.3 | 44.7 | **109,543** | **40.9m** |
| `UD-Q8_K_XL` | `high` (default) | 7/10 (70%) | 3 | 35.2 | 35.8 | 52.6 | 207,994 | 65.8m |
| `UD-Q8_K_XL` | `xhigh` | 7/10 (70%) | 5 | 35.7 | 35.5 | 37.8 | 137,645 | 60.7m |

### ToolBench (5 tasks × 3 trials = 15 runs)

| Quant | Effort | Final Acc | Tool Sel | Bad JSON | e2e t/s | Mean Wall | TTFT1 | Out Tokens |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| **`UD-Q4_K_XL`** | **`low`** | **15/15 (100%)** | **100%** | **0/37** | 68.5 | **2.0s** | 0.21s | **2,023** |
| `UD-Q4_K_XL` | `high` (default) | 15/15 (100%) | 100% | 0/36 | 70.0 | 2.2s | **0.19s** | 2,329 |
| `UD-Q4_K_XL` | `xhigh` | 15/15 (100%) | 100% | 0/36 | **70.8** | 2.9s | **0.19s** | 3,123 |
| `UD-Q8_K_XL` | `low` | 15/15 (100%) | 100% | 0/38 | 43.7 | 3.5s | 0.25s | 2,304 |
| `UD-Q8_K_XL` | `high` (default) | 15/15 (100%) | 100% | 0/36 | 45.4 | 3.4s | 0.22s | 2,325 |
| `UD-Q8_K_XL` | `xhigh` | 15/15 (100%) | 100% | 0/36 | 46.1 | 4.2s | 0.23s | 2,891 |

### Agent Concurrency Sweep (overlap aggregate t/s)

| Quant | Effort | `c=1` | `c=2` |
|---|---|---:|---:|
| `UD-Q4_K_XL` | `low` | 63.5–64.9 t/s | 100.2–104.9 t/s |
| `UD-Q4_K_XL` | `high` (default) | 64.9–69.0 t/s | 106.8–107.1 t/s |
| `UD-Q4_K_XL` | `xhigh` | 66.9–76.0 t/s | 104.9–106.1 t/s |
| `UD-Q8_K_XL` | `low` | 41.0–43.6 t/s | 66.8–68.0 t/s |
| `UD-Q8_K_XL` | `high` (default) | 41.4–45.0 t/s | 69.7–70.0 t/s |
| `UD-Q8_K_XL` | `xhigh` | 44.9–46.3 t/s | 70.8–71.8 t/s |

### Key Takeaways

- **`UD-Q4_K_XL` + `low` is the best default**: **9/10 (90%) with 0 timeouts** in **32.9m**, **15/15 ToolBench in 2.0s mean wall**, **~1.55× faster** than `UD-Q8_K_XL`, and ~15 GiB more host RAM available (72 GiB vs 57 GiB at `2 × 512k`).
- **Under the 900s per-task cap, `low` beats `high` and `xhigh`**: on `UD-Q8_K_XL`, `low` improved from 7/10 → **9/10** while cutting wall time by 38%. `xhigh` was the only setting to pass `configure-git-webserver` (on both quants), but triggered more 900s `AgentTimeoutError`s on other tasks.
- **Per-request override**: serve with `REASONING=low` as the default, and callers can override per request with top-level `"reasoning_effort": "low"|"high"|"xhigh"|"off"|"none"` (or `"chat_template_kwargs": {"enable_thinking": false}`).
