#!/usr/bin/env bash
# Launch local OpenAI-compatible Vision-Language Model server (llama.cpp CUDA) for AstroCompile.
#
# Environment overrides:
#   ASTROCOMPILE_VLM_MODEL_DIR  Directory containing GGUF model and mmproj files
#   ASTROCOMPILE_VLM_MODEL      GGUF weights filename (default: Qwen4-35B-A3B-UD-Q4_K_M.gguf)
#   ASTROCOMPILE_VLM_MMPROJ     Multimodal projector filename (default: mmproj-F16.gguf)
#   ASTROCOMPILE_VLM_PORT       HTTP port (default: 8091)
#   ASTROCOMPILE_VLM_GPUS       CUDA_VISIBLE_DEVICES mask (default: 0,1)
#   ASTROCOMPILE_VLM_IMAGE      Docker image (default: ghcr.io/ggml-org/llama.cpp:server-cuda)
set -eo pipefail

REPO_ROOT="${ASTROCOMPILE_ROOT:-$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)}"
MODEL_DIR="${ASTROCOMPILE_VLM_MODEL_DIR:-${REPO_ROOT}/models/Qwen4-35B-A3B}"
MODEL_FILE="${ASTROCOMPILE_VLM_MODEL:-Qwen4-35B-A3B-UD-Q4_K_M.gguf}"
MMPROJ_FILE="${ASTROCOMPILE_VLM_MMPROJ:-mmproj-F16.gguf}"
PORT="${ASTROCOMPILE_VLM_PORT:-8091}"
GPUS="${ASTROCOMPILE_VLM_GPUS:-0,1}"
IMAGE="${ASTROCOMPILE_VLM_IMAGE:-ghcr.io/ggml-org/llama.cpp:server-cuda}"
CONTAINER_NAME="${ASTROCOMPILE_VLM_CONTAINER:-astrocompile_vlm_server}"

if [[ ! -f "${MODEL_DIR}/${MODEL_FILE}" ]]; then
  echo "ERROR: Missing GGUF weights at ${MODEL_DIR}/${MODEL_FILE}" >&2
  exit 1
fi

docker rm -f "${CONTAINER_NAME}" >/dev/null 2>&1 || true

docker run -d \
  --name "${CONTAINER_NAME}" \
  --gpus ""device=${GPUS}"" \
  -p "${PORT}:8080" \
  -v "${MODEL_DIR}:/models:ro" \
  "${IMAGE}" \
  --model "/models/${MODEL_FILE}" \
  --mmproj "/models/${MMPROJ_FILE}" \
  --alias "Qwen/Qwen4-35B-A3B" \
  --host 0.0.0.0 \
  --port 8080 \
  --ctx-size 16384 \
  --n-gpu-layers 999 \
  --flash-attn on \
  --jinja

echo "[serve_local_vlm] Waiting for health check on http://127.0.0.1:${PORT}/health ..."
for i in $(seq 1 60); do
  if curl -sf "http://127.0.0.1:${PORT}/health" | grep -q '"ok"'; then
    echo "[serve_local_vlm] READY in $((i*2))s -> http://127.0.0.1:${PORT}/v1"
    exit 0
  fi
  sleep 2
done
echo "ERROR: VLM server failed to become healthy within 120s" >&2
exit 1
