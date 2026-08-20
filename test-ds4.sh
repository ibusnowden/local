#!/usr/bin/env bash
# Smoke-test the DeepSeek V4 Flash llama.cpp endpoint, and report real
# prefill/decode throughput from llama.cpp's own timings block.
# Usage: /project/inniang/inference/test-ds4.sh [base_url]
set -euo pipefail

# shellcheck source=local-api-key.sh
source "/project/inniang/inference/local-api-key.sh"
load_local_api_key

ALIAS="deepseek-v4-flash"
SERVED_MODEL="deepseek-v4-flash"
ENV_FILE="/project/inniang/inference/logs/current-${ALIAS}-llamacpp.env"

if [ "$#" -ge 1 ]; then
    BASE_URL="$1"
elif [ -f "${ENV_FILE}" ]; then
    # shellcheck source=/dev/null
    source "${ENV_FILE}"
    BASE_URL="http://${LLAMACPP_HOST:-${VLLM_HOST}}:${LLAMACPP_PORT:-${VLLM_PORT}}/v1"
    SERVED_MODEL="${LLAMACPP_SERVED_NAME:-${SERVED_NAME:-${SERVED_MODEL}}}"
else
    printf 'No endpoint env file (%s) and no base_url arg.\n' "${ENV_FILE}" >&2
    exit 1
fi

AUTH=(-H "Authorization: Bearer ${LOCAL_API_KEY}" -H "Content-Type: application/json")
echo "== Endpoint: ${BASE_URL} (model ${SERVED_MODEL}) =="

echo
echo "--- 1. /v1/models ---"
curl -sS --max-time 30 "${AUTH[@]}" "${BASE_URL}/models" | (jq -r '.data[].id' 2>/dev/null || cat)

echo
echo "--- 2. chat + throughput ---"
# llama.cpp reports prompt/predicted tokens-per-second in .timings, which is
# the honest measurement -- no need to time the curl and divide.
curl -sS --max-time 600 "${AUTH[@]}" "${BASE_URL}/chat/completions" -d "{
    \"model\": \"${SERVED_MODEL}\",
    \"messages\": [{\"role\": \"user\", \"content\": \"Write a Python function is_prime(n) that returns True iff n is prime. Only output the code.\"}],
    \"max_tokens\": 512,
    \"stream\": false
}" | (jq '{content: .choices[0].message.content,
           reasoning: (.choices[0].message.reasoning_content // null),
           prompt_tps: .timings.prompt_per_second,
           decode_tps: .timings.predicted_per_second,
           n_prompt: .timings.prompt_n,
           n_decoded: .timings.predicted_n}' 2>/dev/null || cat)

echo
echo "--- 3. tool calling (--jinja must be on) ---"
curl -sS --max-time 300 "${AUTH[@]}" "${BASE_URL}/chat/completions" -d "{
    \"model\": \"${SERVED_MODEL}\",
    \"messages\": [{\"role\": \"user\", \"content\": \"What is the weather in Dakar? Use the tool.\"}],
    \"tools\": [{\"type\": \"function\", \"function\": {
        \"name\": \"get_weather\",
        \"description\": \"Get current weather for a city\",
        \"parameters\": {\"type\": \"object\", \"properties\": {\"city\": {\"type\": \"string\"}}, \"required\": [\"city\"]}}}],
    \"max_tokens\": 512,
    \"stream\": false
}" | (jq '.choices[0].message.tool_calls' 2>/dev/null || cat)

echo
echo "--- 4. reasoning / thinking ---"
curl -sS --max-time 300 "${AUTH[@]}" "${BASE_URL}/chat/completions" -d "{
    \"model\": \"${SERVED_MODEL}\",
    \"messages\": [{\"role\": \"user\", \"content\": \"A bat and ball cost 1.10 total. The bat costs 1.00 more than the ball. How much is the ball? Think it through.\"}],
    \"chat_template_kwargs\": {\"reasoning_effort\": \"high\"},
    \"max_tokens\": 1024,
    \"stream\": false
}" | (jq '{reasoning_len: (.choices[0].message.reasoning_content // "" | length),
           answer: .choices[0].message.content,
           decode_tps: .timings.predicted_per_second}' 2>/dev/null || cat)

echo
echo "--- 5. long-context probe (advertised window) ---"
curl -sS --max-time 60 "${AUTH[@]}" "${BASE_URL}/../props" 2>/dev/null \
    | (jq '{n_ctx: .default_generation_settings.n_ctx, model: .model_path}' 2>/dev/null || echo "(props unavailable)")

echo
echo "Done."
