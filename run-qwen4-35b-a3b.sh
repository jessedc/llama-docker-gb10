#!/usr/bin/env bash
# Serve unsloth/Qwen4-35B-A3B-GGUF (Qwen4-35B-A3B -- 35B total / 3B active MoE,
# 40 layers = 10 x [3 Gated DeltaNet + 1 Qwen Sparse Attention], 256 routed + 1
# shared experts / 8 routed per token, 20B n-gram engram, multimodal, 1,048,576
# native ctx) with the from-source llama.cpp server image on the DGX Spark
# (GB10 / sm_121a), with vision and built-in MTP speculative decoding.
#
# Files from unsloth/Qwen4-35B-A3B-GGUF (Dec 28, 2026 Unsloth Dynamic v3.5):
#   - target (default) UD-Q8_K_XL/Qwen4-35B-A3B-UD-Q8_K_XL-*.gguf  (59.06 GiB, 2 shards:
#                      38.79 GiB core + built-in BF16 MTP head, 20.27 GiB Q8_0 engram)
#   - target (Q4)      UD-Q4_K_XL/Qwen4-35B-A3B-UD-Q4_K_XL-*.gguf  (34.10 GiB, 2 shards:
#                      23.37 GiB core + built-in MTP head, 10.73 GiB IQ4_NL engram)
#   - vision encoder   mmproj-BF16.gguf                             (0.84 GiB)
#   - DFlash2 drafter  MTP/dflash-Qwen4-35B-A3B-Q8_0.gguf           (0.40 GiB, optional; SPEC=dflash2)
#
# Pre-stage either quant into $HF_HOME/hub and the script serves it in place:
#   hf download unsloth/Qwen4-35B-A3B-GGUF --include "UD-Q8_K_XL/*" --include "mmproj-BF16.gguf"
#   hf download unsloth/Qwen4-35B-A3B-GGUF --include "UD-Q4_K_XL/*" --include "mmproj-BF16.gguf"
# Add `--include "MTP/dflash-Qwen4-35B-A3B-Q8_0.gguf"` only if testing SPEC=dflash2.
#
# WHY UD-Q8_K_XL (DYNAMIC v3.5)
# Unsloth updated 11 quants to Dynamic v3.5 on 2026-12-28 (UD-Q6_K_XL,
# UD-Q5_K_* and UD-IQ4_XS remain on the Dec 7 build). Among the UD3.5 quants,
# UD-Q8_K_XL recovers 98.45% of BF16 (mean KLD 0.0055), bundles the Q8_0
# engram (RMSE 0.0053 vs BF16 -- Unsloth measured BF16 engram at zero KLD gain
# over Q8_0) and embeds a BF16 MTP head, while using ~60 GiB of this box's
# 121 GiB. Other UD3.5 quants: UD-Q6_K (47.45 GiB, Q8_0 engram, 97.53%
# recovery) and UD-Q4_K_XL (34.10 GiB, IQ4_NL engram, 97.08% recovery, fastest
# decode on GB10 bandwidth).
#
# SPECULATIVE DECODING (BUILT-IN MTP vs DFLASH2)
# Unlike Qwen3.8-Flash-Next, every Qwen4-35B-A3B GGUF embeds the updated Dec 8
# MTP head directly in shard 1, so SPEC=mtp needs no separate -md file. The
# repo also ships RadixArk's DFlash2 drafter (MTP/dflash-Qwen4-35B-A3B-Q8_0.gguf).
# Measured on this box (image 4ce0974e / b13792, UD-Q8_K_XL, 2 x 262k slots,
# q8_0 KV, -fa on, mmproj-BF16). "greedy" = temp 0, thinking off, 400 tokens,
# mean of 2 warm runs; "think" = server defaults (temp 1.0, template-default
# high effort), 600 tokens, mean of 3 seeds:
#
#   | config               | greedy         | think          | GPU MiB |
#   |----------------------|----------------|----------------|---------|
#   | SPEC=0               | 35.0 t/s       | 34.9 t/s       | 47,167  |
#   | SPEC=mtp DRAFT_MAX=1 | 42.8 (1.22x)   | 39.2 (1.12x)   | 50,157  |
#   | SPEC=mtp DRAFT_MAX=2 | 43.0 (1.23x)   | 42.4 (1.21x)   | 50,160  |
#   | SPEC=mtp DRAFT_MAX=3 | 42.7 (1.22x)   | 36.4 (1.04x)   | 50,164  |
#   | SPEC=mtp DRAFT_MAX=4 | 49.5 (1.41x)   | 34.7 (0.99x)   | 50,167  |
#   | SPEC=dflash2 d=3     | 40.4 (1.15x)   | 37.6 (1.08x)   | 47,686  |
#   | SPEC=dflash2 d=5     | 41.3 (1.18x)   | 35.3 (1.01x)   | 47,693  |
#   | SPEC=dflash2 d=7     | 33.1 (0.95x)   | 33.4 (0.96x)   | 47,700  |
#
# Built-in MTP at DRAFT_MAX=2 wins overall (54% draft acceptance / 2.08 mean
# accepted length across the mixed benchmark session; pos0=66%, pos1=42%), and
# beats DFlash2 on both greedy and thinking while needing no extra file.
# --act-type bf16 was tested on b13792 (45.4 greedy / 38.8 think, 2.02 mean
# acc len) and left off because it slows sampled thinking.
#
# REQUIRES llama.cpp WITH ggml-org/llama.cpp#33626 (Qwen4) and #33695 (DFlash2).
# build.lock pins release b13792 (commit 4ce0974e7); ./build.sh --reproduce.
#
# Usage:
#   ./run-qwen4-35b-a3b.sh                      # foreground (Ctrl-C to stop)
#   QUANT=UD-Q6_K ./run-qwen4-35b-a3b.sh        # 47.45 GiB UD3.5 quant (faster decode)
#   QUANT=UD-Q4_K_XL ./run-qwen4-35b-a3b.sh     # 34.10 GiB UD3.5 quant (fastest decode)
#   SPEC=0 ./run-qwen4-35b-a3b.sh               # no speculative decoding (-3.0 GiB)
#   SPEC=dflash2 DRAFT_MAX=3 ./run-qwen4-35b-a3b.sh  # RadixArk DFlash2 drafter (-2.5 GiB vs MTP)
#   DRAFT_MAX=4 ./run-qwen4-35b-a3b.sh          # faster greedy decode (49.5 t/s), slower thinking
#   MMPROJ=0 ./run-qwen4-35b-a3b.sh             # text-only (-0.84 GiB)
#   CTX=2097152 ./run-qwen4-35b-a3b.sh          # 2 x 1M full native ctx (79.6 GiB GPU)
#   PARALLEL=1 CTX=1048576 ./run-qwen4-35b-a3b.sh  # single 1M slot
#   REASONING=off ./run-qwen4-35b-a3b.sh        # default (high) | xhigh | high | low | off
#   ENGRAM=Q8_0 ./run-qwen4-35b-a3b.sh          # swap engram via --ple (BF16|Q8_0|Q5_1|IQ4_NL)
#   METRICS=0 ./run-qwen4-35b-a3b.sh            # disable Prometheus /metrics endpoint
#   DETACH=1 ./run-qwen4-35b-a3b.sh             # background server, restarts on boot
#   ALIAS=qwen4 ./run-qwen4-35b-a3b.sh          # model id reported by /v1/models
#   ./run-qwen4-35b-a3b.sh --ctx-size 524288    # append/override any llama-server flag
#
# Env: IMAGE, PORT (host), QUANT, CTX, PARALLEL, GPU_LAYERS, SPEC, DRAFT_MAX,
#      MMPROJ, REASONING, FLASH_ATTN, CACHE_TYPE, CACHE_RAM, LOAD_MODE,
#      LAZY_MODE, ENGRAM, METRICS, ALIAS, HF_TOKEN, HF_HOME, DETACH.
set -euo pipefail
cd "$(dirname "$0")"

IMAGE="${IMAGE:-llama-spark:latest}"
REPO="unsloth/Qwen4-35B-A3B-GGUF"
ALIAS="${ALIAS:-Qwen4-35B-A3B}"        # API model id; without it, -m reports the shard filename
QUANT="${QUANT:-UD-Q8_K_XL}"           # UD-Q8_K_XL (default, 59.06 GiB) or UD-Q4_K_XL (34.10 GiB)
PORT="${PORT:-8080}"
CTX="${CTX:-1048576}"                  # TOTAL across slots: 2 x 524288 (512k per slot).
                                       # Measured with UD-Q8_K_XL + mmproj-BF16 + built-in MTP, q8_0 KV:
                                       #   1 x 262k -> ~45 GiB GPU (74.5 GiB host avail)
                                       #   2 x 262k -> 50,160 MiB GPU (69.0 GiB host avail)
                                       #   2 x 512k -> 59,981 MiB GPU (57.0 GiB host avail)  <-- default
                                       #   2 x 1M   -> 79,622 MiB GPU (37.0 GiB host avail, same speed)
                                       # Only 10 of 40 layers are Qwen Sparse Attention (30 are Gated
                                       # DeltaNet linear attention with fixed state), so long ctx is cheap.
PARALLEL="${PARALLEL:-2}"              # 2 concurrent slots sharing CTX (512k each).
                                       # Measured concurrency (greedy):
                                       #   1 stream:  42.5 t/s
                                       #   2 streams: 67.6 t/s agg (35.5-36.6 t/s per stream)
                                       # Agent sweep (15k main + 5.4k subagent, 400 out tok):
                                       #   c=1: 41.4-45.0 t/s overlap | c=2: 69.7-70.0 t/s overlap
GPU_LAYERS="${GPU_LAYERS:-999}"        # 999 = offload every layer (except CPU-overridden engram)
REASONING="${REASONING:-default}"      # default (template: high) | xhigh | high | low | off | none
SPEC="${SPEC:-mtp}"                    # 0|off|none | 1|mtp (built-in) | dflash2
DRAFT_MAX="${DRAFT_MAX:-2}"            # measured best overall for built-in MTP (see table above)
MMPROJ="${MMPROJ:-1}"                  # vision encoder (mmproj-BF16.gguf, 0.84 GiB)
FLASH_ATTN="${FLASH_ATTN:-on}"
CACHE_TYPE="${CACHE_TYPE:-q8_0}"
CACHE_RAM="${CACHE_RAM:-2048}"         # host-RAM prompt cache cap, MiB (0 disables)
LOAD_MODE="${LOAD_MODE:-mmap}"
LAZY_MODE="${LAZY_MODE:-on}"           # read engram rows on demand via mmap (keeps 20.3 GiB off GPU)
ENGRAM="${ENGRAM:-}"                   # optional engram override: BF16 | Q8_0 | Q5_1 | IQ4_NL
METRICS="${METRICS:-1}"                # expose Prometheus /metrics (used by benchmarks/terminalbench.py)
HF_HOME="${HF_HOME:-$HOME/.cache/huggingface}"
mkdir -p "$HF_HOME"

# --- resolve what is already in the shared hub cache ------------------------
# Match Qwen4-35B-A3B-${QUANT}*.gguf specifically so QUANT=Q8_0 never matches
# MTP/mtp-Qwen4-35B-A3B-Q8_0.gguf or MTP/dflash-Qwen4-35B-A3B-Q8_0.gguf.
resolve_cached_gguf() {
  local repo="$1" pat="$2" cache_repo snap f first
  local -a ggufs
  cache_repo="$HF_HOME/hub/models--${repo//\//--}"
  [[ -d "$cache_repo/snapshots" ]] || return 0
  snap=""
  [[ -f "$cache_repo/refs/main" ]] && snap="$cache_repo/snapshots/$(<"$cache_repo/refs/main")"
  [[ -d "$snap" ]] || snap="$(find "$cache_repo/snapshots" -mindepth 1 -maxdepth 1 -type d 2>/dev/null | sort | tail -1)"
  [[ -d "$snap" ]] || return 0
  mapfile -t ggufs < <(find -L "$snap" -type f -iname "$pat" 2>/dev/null | sort)
  [[ ${#ggufs[@]} -eq 0 ]] && return 0
  first=""
  for f in "${ggufs[@]}"; do
    [[ "$f" == *-00001-of-* ]] && { first="$f"; break; }
  done
  printf '%s\n' "${first:-${ggufs[0]}}"
}

to_ctr() { printf '/root/.cache/huggingface/%s\n' "${1#"${HF_HOME}"/}"; }

# Resolve an auxiliary file (repo-relative path + exact size) from the hub
# cache, then llama.cpp's own cache, and only fetch by URL when neither has a
# complete copy.
resolve_aux() {
  local rel="$1" size="$2" cached host
  local -a auth=()
  cached="$(resolve_cached_gguf "$REPO" "$(basename "$rel")")"
  if [[ -z "$cached" ]]; then
    cached="$(ls -1 "${HF_HOME}"/llama.cpp/models--"${REPO//\//--}"/snapshots/*/"${rel}" 2>/dev/null | head -n1 || true)"
  fi
  if [[ -n "$cached" && "$(stat -Lc %s "$cached")" == "$size" ]]; then
    to_ctr "$cached"
    return 0
  fi
  host="${HF_HOME}/qwen4-35b-a3b/${rel}"
  mkdir -p "$(dirname "$host")"
  if [[ ! -f "$host" || "$(stat -c %s "$host")" != "$size" ]]; then
    echo ">> fetching ${rel} ($((size / 1024 / 1024)) MiB) ..." >&2
    [[ -n "${HF_TOKEN:-}" ]] && auth=(-H "Authorization: Bearer ${HF_TOKEN}")
    curl -fL --progress-bar -C - "${auth[@]+"${auth[@]}"}" \
      -o "$host" "https://huggingface.co/${REPO}/resolve/main/${rel}" >&2
  fi
  to_ctr "$host"
}

TARGET_HOST="$(resolve_cached_gguf "$REPO" "Qwen4-35B-A3B-${QUANT}*.gguf")"

MMPROJ_CTR_PATH=""
if [[ "$MMPROJ" == 1 ]]; then
  MMPROJ_CTR_PATH="$(resolve_aux mmproj-BF16.gguf 902822144)"
fi

DRAFT_CTR_PATH=""
case "$SPEC" in
  0|off|none) SPEC_MODE="none" ;;
  1|mtp)      SPEC_MODE="mtp" ;;
  dflash2)
    SPEC_MODE="dflash2"
    DRAFT_CTR_PATH="$(resolve_aux MTP/dflash-Qwen4-35B-A3B-Q8_0.gguf 431124544)"
    ;;
  *) echo "SPEC must be 0|off|none|1|mtp|dflash2, got '$SPEC'" >&2; exit 2 ;;
esac

PLE_CTR_PATH=""
if [[ -n "$ENGRAM" ]]; then
  case "$ENGRAM" in
    BF16)   PLE_CTR_PATH="$(resolve_aux engram/Qwen4-35B-A3B-engram-BF16.gguf_file   40960917696)" ;;
    Q8_0)   PLE_CTR_PATH="$(resolve_aux engram/Qwen4-35B-A3B-engram-Q8_0.gguf_file   21760487616)" ;;
    Q5_1)   PLE_CTR_PATH="$(resolve_aux engram/Qwen4-35B-A3B-engram-Q5_1.gguf_file   15360344256)" ;;
    IQ4_NL) PLE_CTR_PATH="$(resolve_aux engram/Qwen4-35B-A3B-engram-IQ4_NL.gguf_file 11520258240)" ;;
    *) echo "ENGRAM must be BF16|Q8_0|Q5_1|IQ4_NL, got '$ENGRAM'" >&2; exit 2 ;;
  esac
fi

# --- llama-server options --------------------------------------------------
# MEMORY & COEXISTENCE. At defaults (UD-Q8_K_XL, 2 x 512k, mmproj-BF16, MTP),
# GPU usage is 60.0 GiB (nvidia-smi) plus the 20.3 GiB Q8_0 engram mmapped in
# host page cache, leaving ~57 GiB host RAM available. Running run-laya.sh
# beside it on port 8081 adds 1.2 GiB GPU and leaves ~52 GiB available.
# Load time is ~8 s warm in page cache.
#
# PREFILL (measured, 1 stream): 1,856 t/s at 22.5k prompt tokens, 1,694 t/s at
# 67.9k prompt tokens.
#
# SAMPLING / REASONING. Server-side defaults follow Qwen4's published settings:
#   thinking (default): temp 1.0, top_p 0.95, top_k 20, min_p 0, presence 0.0, repeat 1.0
#   REASONING=off:      temp 0.7, top_p 0.80, top_k 20, min_p 0, presence 1.5, repeat 1.0
# Supported reasoning_effort levels are xhigh, high (template default), low,
# and off (plus preserve_thinking=true by default). Per request, pass top-level
# `"reasoning_effort": "low"|"high"|"xhigh"|"off"|"none"`, OR
# `"chat_template_kwargs": {"enable_thinking": false}` to disable thinking.
# NOTE: passing `"chat_template_kwargs": {"reasoning_effort": "off"}` alone
# returns HTTP 500 ("Conflicting thinking settings: enable_thinking=true with
# reasoning_effort=off") because enable_thinking defaults to true in the template.
#
# Verified on b13792: tool calling (15/15 100% on benchmarks/toolbench.py,
# 0/36 bad JSON, 45.4 e2e t/s, 3.4s mean wall), vision (mmproj-BF16 with MTP
# active), all reasoning effort levels, and Laya coexistence on port 8081.
server_args=(
  --alias "${ALIAS}"
  -ngl "${GPU_LAYERS}"
  --ctx-size "${CTX}"
  --flash-attn "${FLASH_ATTN}"
  --cache-type-k "${CACHE_TYPE}"
  --cache-type-v "${CACHE_TYPE}"
  --parallel "${PARALLEL}"
  --load-mode "${LOAD_MODE}"
  --lazy-mode "${LAZY_MODE}"
  -ot per_layer_token_embd=CPU
  --jinja
  --top-k 20
  --min-p 0.0
  --repeat-penalty 1.0
  --cache-ram "${CACHE_RAM}"
)

[[ "$METRICS" == 1 ]] && server_args+=(--metrics)

case "$REASONING" in
  default)        server_args+=(--temp 1.0 --top-p 0.95 --presence-penalty 0.0) ;;
  low|high|xhigh) server_args+=(--reasoning-effort "$REASONING"
                                --temp 1.0 --top-p 0.95 --presence-penalty 0.0) ;;
  off|none)       server_args+=(--reasoning off
                                --temp 0.7 --top-p 0.80 --presence-penalty 1.5) ;;
  *) echo "REASONING must be default|xhigh|high|low|off|none, got '$REASONING'" >&2; exit 2 ;;
esac

if [[ -n "$TARGET_HOST" ]]; then
  server_args=(-m "$(to_ctr "$TARGET_HOST")" "${server_args[@]}")
else
  server_args=(-hf "${REPO}:${QUANT}" "${server_args[@]}")
fi

if [[ -n "$PLE_CTR_PATH" ]]; then
  server_args+=(--ple "$PLE_CTR_PATH")
fi

if [[ -n "$MMPROJ_CTR_PATH" ]]; then
  server_args+=(--mmproj "$MMPROJ_CTR_PATH")
else
  server_args+=(--no-mmproj)
fi

case "$SPEC_MODE" in
  mtp)
    server_args+=(
      --spec-type draft-mtp
      --spec-draft-n-max "${DRAFT_MAX}"
    )
    ;;
  dflash2)
    server_args+=(
      -md "$DRAFT_CTR_PATH"
      --spec-type draft-dflash2
      -ngld 999
      --spec-draft-n-max "${DRAFT_MAX}"
    )
    ;;
esac

run_flags=(--gpus all --ipc=host -p "${PORT}:8080"
           -e "HF_TOKEN=${HF_TOKEN:-}"
           -v "${HF_HOME}:/root/.cache/huggingface"
           -e "HF_HOME=/root/.cache/huggingface"
           -e "LLAMA_CACHE=/root/.cache/huggingface/llama.cpp")

if [[ "${DETACH:-0}" == 1 ]]; then
  run_flags+=(-d --name qwen4-35b-a3b --restart unless-stopped)
else
  run_flags+=(--rm -it)
fi

echo ">> serving ${REPO}:${QUANT}${TARGET_HOST:+ (cached)}  (spec=${SPEC_MODE} draft_max=${DRAFT_MAX} vision=${MMPROJ} reasoning=${REASONING} kv=${CACHE_TYPE} fa=${FLASH_ATTN}${ENGRAM:+ engram=${ENGRAM}})"
echo ">> ${PARALLEL} slot(s) sharing ${CTX} ctx ($((CTX / PARALLEL)) per slot)"
echo ">> http://localhost:${PORT}  (OpenAI-compatible: /v1/chat/completions , Web UI at /)"
set -x
exec docker run "${run_flags[@]}" "$IMAGE" "${server_args[@]}" "$@"
