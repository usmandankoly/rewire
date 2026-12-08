#!/usr/bin/env bash
# ============================================================================
# launch_fleet.sh — Path A: maximal GPU with ZERO code changes.
# Runs N byte-identical copies of app.py in isolated directories so their
# fixed-name cache/progress files can't collide. vLLM batches their requests.
# ============================================================================
# Usage:
#   ./launch_fleet.sh 8              # 8 instances on ports 8501-8508
#   ./launch_fleet.sh 8 stop         # kill the fleet
#
# Per-instance workflow after launch:
#   open http://<spark-ip>:850N  ->  upload prepared/<country>/<part>.xlsx
#   -> Start Screening.  Results land in runs/run_N/cache/.
#
# TIP: seed each run dir's cache first so screening never touches YouTube:
#   python prefetch_transcripts.py prepared/israel/israel_part01.xlsx \
#       --country israel --seed-cache runs/run_1/cache
# ============================================================================
set -euo pipefail

N="${1:-8}"
ACTION="${2:-start}"
BASE_PORT=8500
PROJECT_FILES=(app.py multi_sheet_adapter.py)
PROJECT_DIRS=(countries)

if [[ "${ACTION}" == "stop" ]]; then
  pkill -f "streamlit run app.py" || true
  echo "Fleet stopped."
  exit 0
fi

if ! curl -sf "http://localhost:${SPARK_VLLM_PORT:-8000}/v1/models" >/dev/null; then
  echo "⚠ vLLM not answering on :${SPARK_VLLM_PORT:-8000} — start ./serve_vllm.sh first."
  exit 1
fi

mkdir -p runs
for i in $(seq 1 "${N}"); do
  RUN="runs/run_${i}"
  mkdir -p "${RUN}/cache"

  for f in "${PROJECT_FILES[@]}"; do cp -f "${f}" "${RUN}/"; done
  for d in "${PROJECT_DIRS[@]}"; do
    [[ -d "${RUN}/${d}" ]] || cp -r "${d}" "${RUN}/"
  done
  # Optional branding file referenced by app.py if present:
  [[ -f labda_logo.png ]] && cp -f labda_logo.png "${RUN}/" || true

  cat > "${RUN}/.env" <<EOF
OPENAI_API_KEY=local-spark
OPENAI_BASE_URL=http://localhost:${SPARK_VLLM_PORT:-8000}/v1
EOF

  PORT=$((BASE_PORT + i))
  (
    cd "${RUN}"
    nohup streamlit run app.py \
      --server.port "${PORT}" \
      --server.headless true \
      --browser.gatherUsageStats false \
      > streamlit.log 2>&1 &
  )
  echo "  instance ${i}: http://localhost:${PORT}   (dir: ${RUN})"
done

echo ""
echo "Fleet of ${N} launched. Assign one prepared part-file per instance."
echo "Monitor GPU saturation:   watch -n1 nvidia-smi"
echo "Monitor batching depth:   curl -s localhost:${SPARK_VLLM_PORT:-8000}/metrics | grep -E 'num_requests_(running|waiting)'"
