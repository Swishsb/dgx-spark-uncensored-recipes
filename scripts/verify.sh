#!/usr/bin/env bash
# Verify live OpenAI-compatible serving for MODEL=nano (default) or MODEL=glimmer
# (works for both NVIDIA HyperFlare and Official vLLM Nightly).
set -euo pipefail

# shellcheck source=common.sh
source "$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)/common.sh"

if [[ "$MODEL" == "all" ]]; then
  echo "ERROR: Verify the currently running model: MODEL=nano ./scripts/verify.sh  or  MODEL=glimmer ./scripts/verify.sh" >&2
  exit 1
fi

BASE_URL="http://${PROBE_HOST}:${PORT}"

echo "=== 1. Endpoint & Model List (expecting: $SERVED_MODEL_NAME) ==="
if _curl_with_auth -fsS --max-time 15 "${BASE_URL}/health" >/dev/null 2>&1; then
  echo "[OK] /health returned 200"
else
  echo "[INFO] /health not exposed on this engine (checking /v1/models directly)"
fi

MODELS_JSON="$(_curl_with_auth -fsS --max-time 15 "${BASE_URL}/v1/models")"
python3 -c '
import json, sys
expected = sys.argv[1]
data = json.load(sys.stdin)
ids = [m["id"] for m in data.get("data", []) if isinstance(m, dict) and "id" in m]
if expected not in ids:
    raise SystemExit(f"ERROR: Expected {expected!r} in {ids} (pass MODEL=nano or MODEL=glimmer to match the running server)")
print(f"[OK] /v1/models advertises: {ids}")
' "$SERVED_MODEL_NAME" <<< "$MODELS_JSON"

echo "=== 2. Chat + Reasoning + Speed Check (MODEL=$MODEL) ==="
CHAT_PAYLOAD="$(python3 -c '
import json, sys
model_id, kind = sys.argv[1], sys.argv[2]
body = {
    "model": model_id,
    "messages": [{"role": "user", "content": "Write a concise Python function to check if a number is prime, and explain its time complexity in one sentence."}],
    "reasoning_effort": "low",
    "temperature": 1.0,
    "max_tokens": 4096,
}
if kind == "glimmer":
    body.update({"top_p": 0.95, "top_k": 64})
else:
    body.update({"top_p": 1.0, "min_p": 0.005})
print(json.dumps(body))
' "$SERVED_MODEL_NAME" "$MODEL")"

T0="$(python3 -c 'import time; print(time.monotonic())')"
RESP_JSON="$(_curl_with_auth -fsS --max-time 300 "${BASE_URL}/v1/chat/completions" \
  -H 'Content-Type: application/json' \
  -d "$CHAT_PAYLOAD")"
T1="$(python3 -c 'import time; print(time.monotonic())')"

python3 -c '
import json, sys
t0, t1 = float(sys.argv[1]), float(sys.argv[2])
r = json.load(sys.stdin)
choices = r.get("choices") or []
if not choices:
    raise SystemExit("ERROR: Empty choices list in chat response")
choice = choices[0]
msg = choice.get("message") or {}
usage = r.get("usage") or {}
comp_toks = usage.get("completion_tokens")
dt = max(t1 - t0, 1e-6)
reasoning = msg.get("reasoning") or msg.get("reasoning_content") or ""
content = msg.get("content") or ""
finish_reason = choice.get("finish_reason")

if type(comp_toks) is not int or comp_toks <= 0:
    raise SystemExit(f"ERROR: Invalid completion_tokens={comp_toks!r} in usage={usage}")
tps = comp_toks / dt
if finish_reason != "stop":
    raise SystemExit(f"ERROR: Expected finish_reason=\"stop\", got {finish_reason!r}")
if not isinstance(content, str) or not content.strip():
    raise SystemExit("ERROR: Empty content in chat response")
if not isinstance(reasoning, str) or not reasoning.strip():
    raise SystemExit("ERROR: Missing reasoning field in chat response (check reasoning parser configuration)")

print(f"[OK] Completion finished ({finish_reason}): {comp_toks} tokens in {dt:.2f}s (~{tps:.1f} tok/s end-to-end)")
print(f"     Reasoning present: yes ({len(reasoning)} chars)")
print(f"     Preview: {content.strip().splitlines()[0][:100]}")
' "$T0" "$T1" <<< "$RESP_JSON"

echo "=== 3. Tool Calling Check (MODEL=$MODEL) ==="
TOOL_PAYLOAD="$(python3 -c '
import json, sys
model_id, kind = sys.argv[1], sys.argv[2]
body = {
    "model": model_id,
    "messages": [{"role": "user", "content": "Use the get_weather tool to check the weather in Tokyo."}],
    "tools": [{
        "type": "function",
        "function": {
            "name": "get_weather",
            "description": "Return current weather for a city.",
            "parameters": {
                "type": "object",
                "properties": {"city": {"type": "string"}},
                "required": ["city"],
            },
        },
    }],
    "reasoning_effort": "low",
    "temperature": 1.0,
    "max_tokens": 2048,
}
if kind == "glimmer":
    body.update({"top_p": 0.95, "top_k": 64})
else:
    body.update({"top_p": 1.0, "min_p": 0.005})
print(json.dumps(body))
' "$SERVED_MODEL_NAME" "$MODEL")"

TOOL_JSON="$(_curl_with_auth -fsS --max-time 300 "${BASE_URL}/v1/chat/completions" \
  -H 'Content-Type: application/json' \
  -d "$TOOL_PAYLOAD")"

python3 -c '
import json, sys
r = json.load(sys.stdin)
choices = r.get("choices") or []
if not choices:
    raise SystemExit("ERROR: Empty choices list in tool response")
c = choices[0]
finish_reason = c.get("finish_reason")
if finish_reason != "tool_calls":
    raise SystemExit(f"ERROR: Expected finish_reason=\"tool_calls\", got {finish_reason!r}")
tcs = (c.get("message") or {}).get("tool_calls") or []
if not tcs or (tcs[0].get("function") or {}).get("name") != "get_weather":
    raise SystemExit(f"ERROR: Expected get_weather tool call, got {tcs!r}")
fn_name = tcs[0]["function"]["name"]
raw_args = tcs[0]["function"].get("arguments")
if not isinstance(raw_args, str):
    raise SystemExit(f"ERROR: Tool arguments must be a JSON string, got {type(raw_args).__name__}")
args = json.loads(raw_args)
if not isinstance(args, dict) or not isinstance(args.get("city"), str) or not args["city"].strip():
    raise SystemExit(f"ERROR: Tool arguments must be a JSON object with non-empty string city, got {args!r}")
print(f"[OK] Tool calling verified: {fn_name}({args})")
' <<< "$TOOL_JSON"

echo "=== ALL CHECKS PASSED (MODEL=$MODEL / $SERVED_MODEL_NAME) ==="
