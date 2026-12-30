#!/usr/bin/env bash
# Measure single-stream decode tok/s and TTFT against the live OpenAI-compatible
# server (HyperFlare or vLLM). Does not start or stop engines.
#
# Usage:
#   MODEL=nano    ./scripts/bench.sh
#   MODEL=glimmer ./scripts/bench.sh
#   BENCH_RUNS=5 BENCH_MAX_TOKENS=256 MODEL=nano ./scripts/bench.sh
#
# Prints per-run TTFT (ms), decode tok/s after the first token, and end-to-end
# tok/s. Numbers are measurements of *this* Spark; do not treat them as a
# claimed speedup until you A/B two configs on the same box.
set -euo pipefail

# shellcheck source=common.sh
source "$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)/common.sh"

if [[ "$MODEL" == "all" ]]; then
  echo "ERROR: Bench the currently running model: MODEL=nano ./scripts/bench.sh  or  MODEL=glimmer ./scripts/bench.sh" >&2
  exit 1
fi

BENCH_RUNS="${BENCH_RUNS:-3}"
BENCH_MAX_TOKENS="${BENCH_MAX_TOKENS:-256}"
BENCH_WARMUP="${BENCH_WARMUP:-1}"
BENCH_PROMPT="${BENCH_PROMPT:-Write a Python function that returns the nth Fibonacci number using iteration. Keep the explanation to two sentences.}"
BENCH_TIMEOUT="${BENCH_TIMEOUT:-300}"

if [[ ! "$BENCH_RUNS" =~ ^[0-9]+$ ]] || (( BENCH_RUNS < 1 )); then
  echo "ERROR: Invalid BENCH_RUNS='$BENCH_RUNS' (expected integer >= 1)." >&2
  exit 1
fi
if [[ ! "$BENCH_MAX_TOKENS" =~ ^[0-9]+$ ]] || (( BENCH_MAX_TOKENS < 8 )); then
  echo "ERROR: Invalid BENCH_MAX_TOKENS='$BENCH_MAX_TOKENS' (expected integer >= 8)." >&2
  exit 1
fi
if [[ ! "$BENCH_WARMUP" =~ ^[0-9]+$ ]]; then
  echo "ERROR: Invalid BENCH_WARMUP='$BENCH_WARMUP' (expected integer >= 0)." >&2
  exit 1
fi

BASE_URL="http://${PROBE_HOST}:${PORT}"
AUTH_HEADER=()
if [[ -n "$API_KEY" ]]; then
  AUTH_HEADER=(-H "Authorization: Bearer ${API_KEY}")
fi

echo "=== Bench target ==="
MODELS_JSON="$(curl -fsS --max-time 15 ${AUTH_HEADER[@]+"${AUTH_HEADER[@]}"} "${BASE_URL}/v1/models")"
python3 -c '
import json, sys
expected = sys.argv[1]
data = json.load(sys.stdin)
ids = [m["id"] for m in data.get("data", []) if isinstance(m, dict) and "id" in m]
if expected not in ids:
    raise SystemExit(f"ERROR: Expected {expected!r} in {ids} (pass MODEL=nano or MODEL=glimmer to match the running server)")
print(f"[OK] /v1/models advertises: {ids}")
' "$SERVED_MODEL_NAME" <<< "$MODELS_JSON"

echo "  URL:     ${BASE_URL}/v1"
echo "  Model:   $MODEL / $SERVED_MODEL_NAME"
echo "  Runs:    warmup=$BENCH_WARMUP measured=$BENCH_RUNS max_tokens=$BENCH_MAX_TOKENS"
echo "  Note:    This host reports whatever GPU it has. Label results with the Spark/GB10 you measured."

python3 - "$BASE_URL" "$SERVED_MODEL_NAME" "$MODEL" "$API_KEY" "$BENCH_RUNS" "$BENCH_MAX_TOKENS" "$BENCH_WARMUP" "$BENCH_PROMPT" "$BENCH_TIMEOUT" <<'PY'
import json, statistics, sys, time, urllib.error, urllib.request

base_url, model_id, kind, api_key, runs, max_tokens, warmup, prompt, timeout = sys.argv[1:]
runs = int(runs)
max_tokens = int(max_tokens)
warmup = int(warmup)
timeout = float(timeout)

def sampling():
    body = {
        "model": model_id,
        "messages": [{"role": "user", "content": prompt}],
        "reasoning_effort": "low",
        "temperature": 1.0,
        "max_tokens": max_tokens,
        "stream": True,
        "stream_options": {"include_usage": True},
    }
    if kind == "glimmer":
        body.update({"top_p": 0.95, "top_k": 64})
    else:
        body.update({"top_p": 1.0, "min_p": 0.005})
    return body

def headers():
    h = {"Content-Type": "application/json"}
    if api_key:
        h["Authorization"] = f"Bearer {api_key}"
    return h

def one_run():
    req = urllib.request.Request(
        f"{base_url}/v1/chat/completions",
        data=json.dumps(sampling()).encode("utf-8"),
        headers=headers(),
        method="POST",
    )
    t0 = time.perf_counter()
    ttft = None
    usage = {}
    text_chars = 0
    finish_reason = None
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            buf = b""
            while True:
                chunk = resp.read(256)
                if not chunk:
                    break
                buf += chunk
                while b"\n" in buf:
                    line, buf = buf.split(b"\n", 1)
                    line = line.strip()
                    if not line or line == b"data: [DONE]":
                        continue
                    if not line.startswith(b"data:"):
                        continue
                    payload = line[5:].strip()
                    if payload == b"[DONE]":
                        continue
                    try:
                        event = json.loads(payload.decode("utf-8"))
                    except json.JSONDecodeError:
                        continue
                    if event.get("usage"):
                        usage = event["usage"]
                    choices = event.get("choices") or []
                    if not choices:
                        continue
                    choice = choices[0]
                    finish_reason = choice.get("finish_reason") or finish_reason
                    delta = choice.get("delta") or {}
                    piece = (
                        (delta.get("content") or "")
                        + (delta.get("reasoning") or "")
                        + (delta.get("reasoning_content") or "")
                    )
                    if piece and ttft is None:
                        ttft = time.perf_counter() - t0
                    text_chars += len(piece)
    except urllib.error.HTTPError as exc:
        detail = exc.read().decode("utf-8", "replace")
        raise SystemExit(f"ERROR: HTTP {exc.code} from chat completions: {detail[:500]}") from exc
    t1 = time.perf_counter()
    total = max(t1 - t0, 1e-6)
    if ttft is None:
        ttft = total
    completion = usage.get("completion_tokens")
    prompt_toks = usage.get("prompt_tokens")
    decode_s = max(total - ttft, 1e-6)
    decode_tps = None
    e2e_tps = None
    if isinstance(completion, int) and completion > 0:
        e2e_tps = completion / total
        # First generated token is counted in TTFT; remaining tokens form decode.
        decode_tokens = max(completion - 1, 1)
        decode_tps = decode_tokens / decode_s
    return {
        "ttft_ms": ttft * 1000.0,
        "total_s": total,
        "completion_tokens": completion,
        "prompt_tokens": prompt_toks,
        "decode_tok_s": decode_tps,
        "e2e_tok_s": e2e_tps,
        "finish_reason": finish_reason,
        "text_chars": text_chars,
    }

for i in range(warmup):
    result = one_run()
    decode = result["decode_tok_s"]
    decode_s = f"{decode:.2f}" if isinstance(decode, float) else "n/a"
    print(f"[warmup {i+1}/{warmup}] TTFT {result['ttft_ms']:.1f} ms  decode {decode_s} tok/s")

measured = []
for i in range(runs):
    result = one_run()
    measured.append(result)
    decode = result["decode_tok_s"]
    e2e = result["e2e_tok_s"]
    decode_s = f"{decode:.2f}" if isinstance(decode, float) else "n/a"
    e2e_s = f"{e2e:.2f}" if isinstance(e2e, float) else "n/a"
    print(
        f"[run {i+1}/{runs}] TTFT {result['ttft_ms']:.1f} ms  "
        f"decode {decode_s} tok/s  e2e {e2e_s} tok/s  "
        f"completion_tokens={result['completion_tokens']}  "
        f"finish={result['finish_reason']}"
    )

def median(key):
    vals = [row[key] for row in measured if isinstance(row.get(key), (int, float))]
    if not vals:
        return None
    return statistics.median(vals)

ttft = median("ttft_ms")
decode = median("decode_tok_s")
e2e = median("e2e_tok_s")
print("=== Median ===")
print(f"  TTFT:          {ttft:.1f} ms" if ttft is not None else "  TTFT:          n/a")
print(f"  Decode tok/s:  {decode:.2f}" if decode is not None else "  Decode tok/s:  n/a (server omitted usage.completion_tokens)")
print(f"  End-to-end:    {e2e:.2f} tok/s" if e2e is not None else "  End-to-end:    n/a")
print("A/B two configs on this same server host; do not compare these medians to numbers measured on other GPUs.")
PY
