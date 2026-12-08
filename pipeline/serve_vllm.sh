#!/usr/bin/env bash
# ============================================================================
# serve_vllm.sh  (v2 — corrected against the unsloth/Qwen3.6-27B-NVFP4 card)
# ============================================================================
# WHAT CHANGED vs v1 AND WHY:
#   1. THINKING MODE OFF (critical): Qwen3.6 thinks by default. With app.py's
#      max_tokens=500, thinking eats the whole budget -> truncated/empty JSON
#      -> app.py's parse-error fallback silently EXCLUDEs everything.
#      We disable thinking at the SERVER so app.py stays byte-identical, and
#      load the qwen3 reasoning parser as a second line of defense (leaked
#      think-tokens go to reasoning_content, which app.py never reads).
#   2. Spark flags from the model card: CUTE_DSL_ARCH=sm_121a + flashinfer
#      backend ("you will get 2x slower inference" without them; Marlin is
#      2x slower again — never let it auto-select).
#   3. No MTP: card says MTP trades throughput for latency; screening is a
#      throughput workload.
#
# ONE-TIME INSTALL (per the model card; separate env from the app's venv):
#   uv venv ~/unsloth-nvfp4-env --python 3.13
#   source ~/unsloth-nvfp4-env/bin/activate
#   uv pip install "vllm>=0.25.0" "flashinfer-python>=0.6.13" \
#       "nvidia-cutlass-dsl>=4.5.2" --torch-backend=auto
# ============================================================================
set -euo pipefail

MODEL="${SPARK_MODEL:-unsloth/Qwen3.6-27B-NVFP4}"   # confirmed repo id
PORT="${SPARK_VLLM_PORT:-8000}"
MAX_MODEL_LEN="${SPARK_MAX_LEN:-8192}"    # prompt ~1.3-1.8k tok + 500 out; ample.
                                          # (Card's 262k native ctx is irrelevant
                                          # here and would waste KV-cache memory.)
MAX_NUM_SEQS="${SPARK_MAX_SEQS:-64}"

# --- Spark-mandatory (model card: "You must use the below") -----------------
export CUTE_DSL_ARCH=sm_121a

echo "Serving ${MODEL} on :${PORT} as gpt-4o-mini / gpt-4o  (thinking DISABLED)"

# NOTE on the thinking-off flag: recent vLLM exposes default chat-template
# kwargs at launch. Depending on your exact vLLM build the flag is
#   --chat-template-kwargs '{"enable_thinking": false}'
# or
#   --default-chat-template-kwargs '{"enable_thinking": false}'
# Check `vllm serve --help | grep -i template` and use whichever exists.
# If NEITHER exists in your build, use the fallback at the bottom of this file.

exec vllm serve "${MODEL}" \
  --served-model-name gpt-4o-mini gpt-4o \
  --host 0.0.0.0 \
  --port "${PORT}" \
  --max-model-len "${MAX_MODEL_LEN}" \
  --max-num-seqs "${MAX_NUM_SEQS}" \
  --gpu-memory-utilization 0.92 \
  --moe-backend flashinfer_b12x \
  --reasoning-parser qwen3 \
  --chat-template-kwargs '{"enable_thinking": false}' \
  --disable-log-requests

# ============================================================================
# FALLBACK if your vLLM build has no template-kwargs flag:
#   Download the model once, hard-default thinking off in its chat template,
#   and serve from the local copy (app.py still untouched):
#     huggingface-cli download unsloth/Qwen3.6-27B-NVFP4 --local-dir ~/models/qwen36-27b-nvfp4
#     # edit the chat template file (chat_template.jinja or the template inside
#     # tokenizer_config.json): change the enable_thinking default from true
#     # to false, then:
#     SPARK_MODEL=~/models/qwen36-27b-nvfp4 ./serve_vllm.sh
#
# VERIFY BEFORE ANY SCREENING RUN (non-negotiable — this catches the trap):
#   curl -s http://localhost:8000/v1/chat/completions \
#     -H "Content-Type: application/json" \
#     -d '{"model":"gpt-4o-mini",
#          "messages":[{"role":"user","content":"Return JSON: {\"decision\":\"INCLUDE\",\"confidence\":3}"}],
#          "response_format":{"type":"json_object"},
#          "temperature":0.2,"max_tokens":500}' | python3 -m json.tool
#   PASS =  message.content is pure JSON, no "<think>" anywhere in content,
#           and finish_reason == "stop" (NOT "length").
#   FAIL =  content empty/truncated or contains <think>  ->  thinking is still
#           on; fix the flag or apply the fallback before proceeding.
# ============================================================================
