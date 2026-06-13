#!/usr/bin/env bash
#==============================================================================
# kimi-up-minimal.sh
#
# Bare-bones, dependency-free launcher for Kimi K2.6 on 8x MI325X. This is the
# EXACT hand-validated podman command that serves coherently (vLLM 0.22.1), with
# nothing extra — no diagnostics, no opencode, no framework. Use it when you just
# need the server up fast, or when the full kimi-serve.sh is unavailable/broken.
#
# Prereqs (must already be true):
#   - You are inside a SLURM allocation on the GPU node, e.g.:
#       salloc -p amd-mi325x -w gpu-25 --exclusive --gres=gpu:8 \
#              --job-name=bigkimi --time=24:00:00
#   - Weights present at $WEIGHTS_DIR (see kimi-serve.sh ensure_weights, or
#     hf download moonshotai/Kimi-K2.6 --local-dir /scratch/jakec/model_weights/kimi)
#
# Usage:
#   ./kimi-up-minimal.sh up        # start server (detached), wait until healthy
#   ./kimi-up-minimal.sh logs      # follow server logs
#   ./kimi-up-minimal.sh test      # quick coherence curl
#   ./kimi-up-minimal.sh down      # stop + remove container
#==============================================================================
set -Eeuo pipefail

SCRATCH="${SCRATCH:-/scratch/jakec}"
WEIGHTS_DIR="${WEIGHTS_DIR:-$SCRATCH/model_weights/kimi}"
CTR="${CTR:-kimi-k2}"
PORT="${PORT:-8000}"
# Validated digest-pinned image (vLLM 0.22.1). Override IMAGE= to change.
IMAGE="${IMAGE:-docker.io/vllm/vllm-openai-rocm@sha256:368b2992c776ad653e40e9e00d38aa51cf1e9a16558b05d07c42818abd9ec031}"
DEBUG="${DEBUG:-0}"   # 1 => VLLM_LOGGING_LEVEL=DEBUG (logs full request bodies)

# Rootless podman wrapper: storage on NVMe, batch-safe cgroup/event backends.
POD=( podman
  --root  "$SCRATCH/containers/storage"
  --runroot "$SCRATCH/containers/run"
  --cgroup-manager cgroupfs --events-backend file )

mkdir -p "$SCRATCH/containers/storage" "$SCRATCH/containers/run" "$SCRATCH/runs"

up() {
  [[ -e /dev/kfd ]] || { echo "FATAL: no /dev/kfd — not on a GPU node."; exit 1; }
  [[ -f "$WEIGHTS_DIR/config.json" ]] || { echo "FATAL: no weights at $WEIGHTS_DIR"; exit 1; }
  if "${POD[@]}" container exists "$CTR" 2>/dev/null; then
    echo "Container $CTR already exists. ./$(basename "$0") down to reset."; exit 1
  fi
  local lvl=INFO; [[ "$DEBUG" == "1" ]] && lvl=DEBUG
  echo ">> Launching $CTR on $IMAGE (VLLM_LOGGING_LEVEL=$lvl)"
  # NOTE: --log-driver k8s-file so `podman logs -f` follows under events-backend=file.
  # NOTE: NO --shm-size (errors under --ipc=host on this build).
  "${POD[@]}" run -d --name "$CTR" \
    --log-driver k8s-file \
    --network=host --ipc=host \
    --device /dev/kfd --device /dev/dri \
    --group-add keep-groups --security-opt seccomp=unconfined --cap-add=SYS_PTRACE \
    -e VLLM_ROCM_USE_AITER=1 \
    -e VLLM_ROCM_QUICK_REDUCE_QUANTIZATION=INT4 \
    -e VLLM_ROCM_USE_AITER_RMSNORM=0 \
    -e VLLM_LOGGING_LEVEL="$lvl" \
    -v "$WEIGHTS_DIR":/weights:ro \
    --entrypoint vllm "$IMAGE" \
    serve /weights --served-model-name kimi-k2.6 --tensor-parallel-size 8 \
      --max-model-len 262144 --gpu-memory-utilization 0.92 --trust-remote-code \
      --enable-auto-tool-choice --tool-call-parser kimi_k2 --reasoning-parser kimi_k2

  echo ">> Waiting for health on :$PORT (first boot loads ~640 GB + JIT; be patient) ..."
  local deadline=$(( $(date +%s) + 1800 ))
  until curl -fsS "http://localhost:$PORT/v1/models" >/dev/null 2>&1; do
    if [[ "$("${POD[@]}" inspect -f '{{.State.Running}}' "$CTR" 2>/dev/null)" != "true" ]]; then
      echo "FATAL: container exited during startup. Last log lines:"
      "${POD[@]}" logs --tail 40 "$CTR" 2>&1 || true
      exit 1
    fi
    [[ $(date +%s) -lt $deadline ]] || { echo "FATAL: health timeout."; exit 1; }
    printf '.'; sleep 10
  done
  echo; echo ">> HEALTHY. Endpoint: http://localhost:$PORT/v1  (model: kimi-k2.6)"
}

logs() { "${POD[@]}" logs -f "$CTR"; }

test_it() {
  curl -s "http://localhost:$PORT/v1/chat/completions" -H 'Content-Type: application/json' \
    -d '{"model":"kimi-k2.6","messages":[{"role":"user","content":"List 3 uses for a paperclip, one per line."}],"max_tokens":300,"temperature":0.6,"chat_template_kwargs":{"thinking":false}}' \
    | python3 -m json.tool
}

down() {
  "${POD[@]}" stop -t 30 "$CTR" 2>/dev/null || true
  "${POD[@]}" rm "$CTR" 2>/dev/null || true
  echo ">> Stopped and removed $CTR."
}

case "${1:-up}" in
  up)   up ;;
  logs) logs ;;
  test) test_it ;;
  down) down ;;
  *) echo "usage: $0 {up|logs|test|down}"; exit 2 ;;
esac
