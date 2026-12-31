#!/usr/bin/env bash
# Measure single-stream (BENCH_CONCURRENCY=1) or multi-thread concurrent
# (BENCH_CONCURRENCY=4..16) decode tok/s and warm-prefix TTFT against the live
# OpenAI-compatible server (HyperFlare or vLLM). Does not start or stop engines.
#
# Usage:
#   MODEL=nano    ./scripts/bench.sh
#   MODEL=glimmer ./scripts/bench.sh
#   BENCH_CONCURRENCY=8 BENCH_RUNS=3 MODEL=nano ./scripts/bench.sh
#   BENCH_RUNS=5 BENCH_MAX_TOKENS=256 MODEL=nano ./scripts/bench.sh
#
# Prints per-run TTFT (warm when BENCH_WARMUP>0, cold otherwise; ms), decode tok/s
# after the first token, and end-to-end tok/s (plus aggregate tok/s across all
# threads when BENCH_CONCURRENCY > 1).
# Numbers are measurements of *this* Spark; do not treat them as a claimed speedup
# until you A/B two configs on the same box.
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
BENCH_CONCURRENCY="${BENCH_CONCURRENCY:-1}"
BENCH_PROMPT="${BENCH_PROMPT:-Write a Python function that returns the nth Fibonacci number using iteration. Keep the explanation to two sentences.}"
# Optional approximate long-prompt token count (0 = use BENCH_PROMPT verbatim; e.g. 4096 to benchmark GB10 prefill & compaction stalls).
BENCH_PROMPT_TOKENS="${BENCH_PROMPT_TOKENS:-0}"
BENCH_TIMEOUT="${BENCH_TIMEOUT:-300}"

if ! _is_uint "$BENCH_RUNS" || (( ${#BENCH_RUNS} > 6 || BENCH_RUNS < 1 )); then
  echo "ERROR: Invalid BENCH_RUNS='$BENCH_RUNS' (expected canonical integer >= 1)." >&2
  exit 1
fi
if ! _is_uint "$BENCH_MAX_TOKENS" || (( ${#BENCH_MAX_TOKENS} > 7 || BENCH_MAX_TOKENS < 8 )); then
  echo "ERROR: Invalid BENCH_MAX_TOKENS='$BENCH_MAX_TOKENS' (expected canonical integer >= 8)." >&2
  exit 1
fi
if ! _is_uint "$BENCH_WARMUP" || (( ${#BENCH_WARMUP} > 6 )); then
  echo "ERROR: Invalid BENCH_WARMUP='$BENCH_WARMUP' (expected canonical integer >= 0)." >&2
  exit 1
fi
if ! _is_uint "$BENCH_CONCURRENCY" || (( ${#BENCH_CONCURRENCY} > 4 || BENCH_CONCURRENCY < 1 )); then
  echo "ERROR: Invalid BENCH_CONCURRENCY='$BENCH_CONCURRENCY' (expected canonical integer >= 1)." >&2
  exit 1
fi
if ! _is_uint "$BENCH_PROMPT_TOKENS" || (( ${#BENCH_PROMPT_TOKENS} > 7 || (BENCH_PROMPT_TOKENS > 0 && BENCH_PROMPT_TOKENS < 64) )); then
  echo "ERROR: Invalid BENCH_PROMPT_TOKENS='$BENCH_PROMPT_TOKENS' (expected 0 or canonical integer >= 64)." >&2
  exit 1
fi
if ! python3 -c '
import math, sys
try:
    v = float(sys.argv[1])
except ValueError:
    sys.exit(1)
sys.exit(0 if math.isfinite(v) and v > 0 else 1)
' "$BENCH_TIMEOUT"; then
  echo "ERROR: Invalid BENCH_TIMEOUT='$BENCH_TIMEOUT' (expected finite number > 0)." >&2
  exit 1
fi

BASE_URL="http://${PROBE_HOST}:${PORT}"

echo "=== Bench target ==="
API_KEY="$API_KEY" python3 - "$BASE_URL" "$SERVED_MODEL_NAME" "$MODEL" "$BENCH_RUNS" "$BENCH_MAX_TOKENS" "$BENCH_WARMUP" "$BENCH_CONCURRENCY" "$BENCH_PROMPT" "$BENCH_TIMEOUT" "$BENCH_PROMPT_TOKENS" <<'PY'
import concurrent.futures, http.client, json, os, statistics, sys, threading, time, urllib.parse

base_url, model_id, kind, runs, max_tokens, warmup, concurrency, prompt, timeout, prompt_tokens = sys.argv[1:]
api_key = os.environ.get("API_KEY", "")
runs = int(runs)
max_tokens = int(max_tokens)
warmup = int(warmup)
concurrency = int(concurrency)
timeout = float(timeout)
prompt_tokens = int(prompt_tokens)

parsed_url = urllib.parse.urlsplit(base_url)
conn_host = parsed_url.hostname or "127.0.0.1"
conn_port = parsed_url.port or (443 if parsed_url.scheme == "https" else 80)
use_https = (parsed_url.scheme == "https")
_conns = [None] * concurrency

def get_conn(stream_idx=0):
    conn = _conns[stream_idx]
    if conn is None:
        cls = http.client.HTTPSConnection if use_https else http.client.HTTPConnection
        conn = cls(conn_host, conn_port, timeout=timeout)
        _conns[stream_idx] = conn
    return conn

def reset_conn(stream_idx=0):
    conn = _conns[stream_idx]
    if conn is not None:
        try:
            conn.close()
        except Exception:
            pass
        _conns[stream_idx] = None

def close_all_conns():
    for idx in range(len(_conns)):
        reset_conn(idx)

def headers(content_type=False):
    h = {"Connection": "keep-alive"}
    if content_type:
        h["Content-Type"] = "application/json"
    if api_key:
        h["Authorization"] = f"Bearer {api_key}"
    return h

def get_models():
    cls = http.client.HTTPSConnection if use_https else http.client.HTTPConnection
    c = cls(conn_host, conn_port, timeout=min(timeout, 15.0))
    try:
        c.request("GET", "/v1/models", headers=headers())
        resp = c.getresponse()
        body = resp.read().decode("utf-8", "replace")
        if resp.status >= 400:
            raise SystemExit(f"ERROR: HTTP {resp.status} from /v1/models: {body[:500]}")
        return json.loads(body)
    except SystemExit:
        raise
    except Exception as exc:
        raise SystemExit(f"ERROR: Failed to reach {base_url}/v1/models: {exc}") from exc
    finally:
        c.close()

models_data = get_models()

ids = [m["id"] for m in models_data.get("data", []) if isinstance(m, dict) and "id" in m]
if model_id not in ids:
    raise SystemExit(f"ERROR: Expected {model_id!r} in {ids} (pass MODEL=nano or MODEL=glimmer to match the running server)")
if warmup > 0:
    ttft_label = "warm"
elif runs == 1:
    ttft_label = "cold"
else:
    ttft_label = f"mixed: 1 cold + {runs - 1} warm"
print(f"[OK] /v1/models advertises: {ids}")
print(f"  URL:         {base_url}/v1 (HTTP/1.1 keep-alive)")
print(f"  Model:       {kind} / {model_id}")
print(f"  Concurrency: {concurrency} stream(s)")
print(f"  Runs:        warmup={warmup} measured={runs} max_tokens={max_tokens}" + (f" target_prompt_tokens~{prompt_tokens}" if prompt_tokens > 0 else ""))
if warmup > 0:
    print("  Note:        TTFT is warm-prefix (identical prompt across runs after warmup). Label results with the Spark/GB10 you measured.")
elif runs == 1:
    print("  Note:        BENCH_WARMUP=0, BENCH_RUNS=1 (single cold/unwarmed run). Label results with the Spark/GB10 you measured.")
else:
    print("  Note:        BENCH_WARMUP=0 (run 1 TTFT is cold/unwarmed; runs 2..N share prompt prefix). Label results with the Spark/GB10 you measured.")

def build_prompt(stream_idx=0):
    base = prompt if concurrency == 1 else f"[Stream {stream_idx + 1}] {prompt}"
    if prompt_tokens <= 0:
        return base
    # Deterministic ~16-token sentence repeated to hit requested approximate prefill length.
    unit = "Analyze the memory bandwidth and latency tradeoffs of unified LPDDR5X GPU inference carefully. "
    reps = max(1, (prompt_tokens - 32) // 16)
    filler = "".join(f"[{i % 997}] {unit}" for i in range(reps))
    return f"{filler}\n\nQuestion: {base}"

def sampling(stream_idx=0):
    body = {
        "model": model_id,
        "messages": [{"role": "user", "content": build_prompt(stream_idx)}],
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

def one_stream(stream_idx=0):
    payload_bytes = json.dumps(sampling(stream_idx)).encode("utf-8")
    req_headers = headers(content_type=True)
    req_headers["Content-Length"] = str(len(payload_bytes))
    t0 = time.perf_counter()
    t1 = None
    ttft = None
    usage = {}
    text_chars = 0
    finish_reason = None
    saw_done = False
    event_type = None
    resp = None
    for attempt in range(2):
        conn = get_conn(stream_idx)
        try:
            t0 = time.perf_counter()
            conn.request("POST", "/v1/chat/completions", body=payload_bytes, headers=req_headers)
            resp = conn.getresponse()
            break
        except (http.client.RemoteDisconnected, http.client.CannotSendRequest, BrokenPipeError, ConnectionResetError):
            reset_conn(stream_idx)
            if attempt == 1:
                raise RuntimeError(f"Request failed on stream {stream_idx + 1}: keep-alive connection closed")
        except (http.client.HTTPException, TimeoutError, OSError) as exc:
            reset_conn(stream_idx)
            raise RuntimeError(f"Request failed on stream {stream_idx + 1}: {exc}") from exc
    try:
        if resp.status >= 400:
            detail = resp.read().decode("utf-8", "replace")
            if resp.will_close:
                reset_conn(stream_idx)
            raise RuntimeError(f"HTTP {resp.status} from chat completions on stream {stream_idx + 1}: {detail[:500]}")
        while True:
            raw_line = resp.readline()
            if not raw_line:
                break
            line = raw_line.strip()
            if not line:
                event_type = None
                continue
            if line.startswith(b"event:"):
                event_type = line[6:].strip().decode("utf-8", "replace").lower()
                continue
            if not line.startswith(b"data:"):
                continue
            payload = line[5:].strip()
            if payload == b"[DONE]":
                # Timestamp immediately at [DONE] before socket teardown/close.
                t1 = time.perf_counter()
                saw_done = True
                break
            try:
                event = json.loads(payload.decode("utf-8"))
            except json.JSONDecodeError as exc:
                raise RuntimeError(f"Malformed SSE JSON on stream {stream_idx + 1}: {exc}") from exc
            if event_type == "error" or (isinstance(event, dict) and event.get("error")):
                err_obj = event.get("error") if isinstance(event, dict) else event
                raise RuntimeError(f"SSE error event on stream {stream_idx + 1}: {err_obj}")
            if not isinstance(event, dict):
                raise RuntimeError(f"Unexpected non-object SSE payload on stream {stream_idx + 1}: {event!r}")
            # Ignore synthetic llama-swap loading-state chunks so cold-swap banners never skew TTFT.
            if event.get("id") == "loading":
                continue
            if event.get("usage"):
                usage = event["usage"]
            choices = event.get("choices") or []
            if not choices:
                continue
            choice = choices[0]
            if not isinstance(choice, dict):
                continue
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
        # Drain any trailing chunked-encoding trailer on keep-alive sockets; close immediately if server closes.
        if resp.will_close:
            reset_conn(stream_idx)
        else:
            resp.read()
    except RuntimeError:
        reset_conn(stream_idx)
        raise
    except (http.client.HTTPException, TimeoutError, OSError) as exc:
        reset_conn(stream_idx)
        raise RuntimeError(f"Request failed on stream {stream_idx + 1}: {exc}") from exc
    if t1 is None:
        t1 = time.perf_counter()
    if not saw_done:
        raise RuntimeError(f"Truncated SSE stream on stream {stream_idx + 1}: missing [DONE] sentinel (finish_reason={finish_reason!r}, chars={text_chars})")
    if finish_reason is None:
        raise RuntimeError(f"Incomplete SSE stream on stream {stream_idx + 1}: missing finish_reason (chars={text_chars})")
    if finish_reason not in ("stop", "length"):
        raise RuntimeError(f"Failed SSE completion on stream {stream_idx + 1}: unexpected finish_reason={finish_reason!r}")
    total = max(t1 - t0, 1e-6)
    saw_first_token = ttft is not None
    completion = usage.get("completion_tokens")
    prompt_toks = usage.get("prompt_tokens")
    decode_tps = None
    e2e_tps = None
    valid_completion = isinstance(completion, int) and not isinstance(completion, bool) and completion > 0
    if not valid_completion:
        raise RuntimeError(f"Incomplete SSE usage on stream {stream_idx + 1}: missing positive completion_tokens (got {completion!r}, chars={text_chars})")
    e2e_tps = completion / total
    # First generated token is counted in TTFT; remaining tokens form decode.
    if saw_first_token and completion > 1 and total > ttft:
        decode_tps = (completion - 1) / (total - ttft)
    return {
        "ttft_ms": (ttft * 1000.0) if saw_first_token else None,
        "t_first": (t0 + ttft) if saw_first_token else None,
        "t_end": t1,
        "total_s": total,
        "completion_tokens": completion,
        "prompt_tokens": prompt_toks,
        "decode_tok_s": decode_tps,
        "e2e_tok_s": e2e_tps,
        "finish_reason": finish_reason,
        "text_chars": text_chars,
    }

def one_batch(pool=None):
    if concurrency == 1:
        try:
            r = one_stream(0)
        except RuntimeError as exc:
            raise SystemExit(f"ERROR: {exc}") from exc
        return {
            "ttft_ms": r["ttft_ms"],
            "decode_tok_s": r["decode_tok_s"],
            "e2e_tok_s": r["e2e_tok_s"],
            "agg_decode_tok_s": r["decode_tok_s"],
            "agg_e2e_tok_s": r["e2e_tok_s"],
            "completion_tokens": r["completion_tokens"],
            "finish_reason": r["finish_reason"],
            "streams": [r],
        }
    t_batch0 = time.perf_counter()
    results = []
    errors = []
    futs = [pool.submit(one_stream, idx) for idx in range(concurrency)]
    for f in futs:
        try:
            results.append(f.result())
        except Exception as exc:
            errors.append(str(exc))
    if errors:
        raise SystemExit(f"ERROR: Batch failed ({len(errors)}/{concurrency} stream(s) failed): {'; '.join(errors[:3])}")
    t_end_max = max(r["t_end"] for r in results)
    wall = max(t_end_max - t_batch0, 1e-6)
    ttfts = [r["ttft_ms"] for r in results if isinstance(r["ttft_ms"], float)]
    decs = [r["decode_tok_s"] for r in results if isinstance(r["decode_tok_s"], float)]
    e2es = [r["e2e_tok_s"] for r in results if isinstance(r["e2e_tok_s"], float)]
    comp_vals = [r["completion_tokens"] for r in results if isinstance(r["completion_tokens"], int) and not isinstance(r["completion_tokens"], bool) and r["completion_tokens"] > 0]
    total_comp = sum(comp_vals) if len(comp_vals) == concurrency else None
    agg_e2e = (total_comp / wall) if total_comp is not None else None
    first_ts = [r["t_first"] for r in results if isinstance(r["t_first"], float)]
    agg_dec = None
    if total_comp is not None and len(first_ts) == concurrency and total_comp > concurrency:
        dec_wall = t_end_max - min(first_ts)
        if dec_wall > 0:
            agg_dec = (total_comp - concurrency) / dec_wall
    return {
        "ttft_ms": statistics.median(ttfts) if ttfts else None,
        "decode_tok_s": statistics.median(decs) if decs else None,
        "e2e_tok_s": statistics.median(e2es) if e2es else None,
        "agg_decode_tok_s": agg_dec,
        "agg_e2e_tok_s": agg_e2e,
        "completion_tokens": total_comp,
        "finish_reason": ",".join(sorted({str(r["finish_reason"]) for r in results})),
        "streams": results,
    }

_pool = concurrent.futures.ThreadPoolExecutor(max_workers=concurrency) if concurrency > 1 else None
measured = []
try:
    for i in range(warmup):
        result = one_batch(_pool)
        ttft_s = f"{result['ttft_ms']:.1f} ms" if isinstance(result["ttft_ms"], float) else "n/a"
        if concurrency == 1:
            decode_s = f"{result['decode_tok_s']:.2f}" if isinstance(result["decode_tok_s"], float) else "n/a"
            print(f"[warmup {i+1}/{warmup}] TTFT {ttft_s}  decode {decode_s} tok/s")
        else:
            agg_s = f"{result['agg_e2e_tok_s']:.2f}" if isinstance(result["agg_e2e_tok_s"], float) else "n/a"
            print(f"[warmup {i+1}/{warmup} C={concurrency}] median TTFT {ttft_s}  agg_e2e {agg_s} tok/s")

    for i in range(runs):
        result = one_batch(_pool)
        measured.append(result)
        ttft_s = f"{result['ttft_ms']:.1f} ms" if isinstance(result["ttft_ms"], float) else "n/a"
        decode_s = f"{result['decode_tok_s']:.2f}" if isinstance(result["decode_tok_s"], float) else "n/a"
        e2e_s = f"{result['e2e_tok_s']:.2f}" if isinstance(result["e2e_tok_s"], float) else "n/a"
        run_ttft_tag = "warm" if (warmup > 0 or i > 0) else "cold"
        if concurrency == 1:
            print(
                f"[run {i+1}/{runs}] TTFT ({run_ttft_tag}) {ttft_s}  "
                f"decode {decode_s} tok/s  e2e {e2e_s} tok/s  "
                f"completion_tokens={result['completion_tokens']}  "
                f"finish={result['finish_reason']}"
            )
        else:
            agg_dec_s = f"{result['agg_decode_tok_s']:.2f}" if isinstance(result["agg_decode_tok_s"], float) else "n/a"
            agg_e2e_s = f"{result['agg_e2e_tok_s']:.2f}" if isinstance(result["agg_e2e_tok_s"], float) else "n/a"
            print(
                f"[run {i+1}/{runs} C={concurrency}] median TTFT ({run_ttft_tag}) {ttft_s}  "
                f"agg_decode {agg_dec_s} tok/s  agg_e2e {agg_e2e_s} tok/s  "
                f"per_stream_decode {decode_s} tok/s  total_tokens={result['completion_tokens']}  "
                f"finish={result['finish_reason']}"
            )
finally:
    if _pool is not None:
        _pool.shutdown(wait=True)
    close_all_conns()

def median(key):
    vals = [row[key] for row in measured if isinstance(row.get(key), (int, float))]
    if not vals:
        return None
    return statistics.median(vals)

ttft = median("ttft_ms")
decode = median("decode_tok_s")
e2e = median("e2e_tok_s")
median_ttft_label = f"TTFT ({ttft_label}):"
print("=== Median ===")
print(f"  {median_ttft_label:<19} {ttft:.1f} ms" if ttft is not None else f"  {median_ttft_label:<19} n/a")
if concurrency > 1:
    agg_dec = median("agg_decode_tok_s")
    agg_e2e = median("agg_e2e_tok_s")
    print(f"  Agg decode (C={concurrency}):  {agg_dec:.2f} tok/s" if agg_dec is not None else f"  Agg decode (C={concurrency}):  n/a")
    print(f"  Agg e2e (C={concurrency}):     {agg_e2e:.2f} tok/s" if agg_e2e is not None else f"  Agg e2e (C={concurrency}):     n/a")
    print(f"  Per-stream decode:  {decode:.2f} tok/s" if decode is not None else "  Per-stream decode:  n/a")
else:
    print(f"  Decode tok/s:       {decode:.2f}" if decode is not None else "  Decode tok/s:       n/a (need >1 streamed completion token with usage)")
    print(f"  End-to-end:         {e2e:.2f} tok/s" if e2e is not None else "  End-to-end:         n/a")
print("A/B two configs on this same server host; do not compare these medians to numbers measured on other GPUs.")
PY
