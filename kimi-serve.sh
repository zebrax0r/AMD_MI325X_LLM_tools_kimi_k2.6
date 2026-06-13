#!/usr/bin/env bash
#==============================================================================
# kimi-serve.sh
#
# All-in-one Podman + vLLM runner for Kimi K2.6 (1T MoE, 32B active, MLA,
# DeepSeek-V3 backbone) on an 8x AMD Instinct MI325X (gfx942) node, ROCm 7.2.4,
# under SLURM. Brings up an OpenAI-compatible server, drives opencode against it
# on the same node, and emits diagnostic PNGs (per-GPU power/temp/HBM/clock/util
# + vLLM throughput/latency).
#
# Reference deployment: vLLM recipe for Kimi-K2.6 (vLLM >= 0.19.1; 8x MI325X,
# ROCm 7.2.x, Python 3.12; native INT4 ~640 GB aggregate). K2.6 reuses K2.5's
# deployment exactly (identical architecture).
#
# Allocation this is built for:
#   salloc -p amd-mi325x -w gpu-25 --exclusive --gres=gpu:8 \
#          --job-name=bigkimi --time=24:00:00
# Run this script INSIDE that allocation (on gpu-25), not on a login node.
#
# Usage:
#   export HF_TOKEN=hf_xxx            # required for the (one-time) weight pull
#   ./kimi-serve.sh                  # interactive: up -> wait healthy -> opencode
#   ./kimi-serve.sh up               # start server + sampler, return
#   ./kimi-serve.sh code [workdir]   # launch opencode against the local server
#   ./kimi-serve.sh report           # render diagnostic PNGs now (no teardown)
#   ./kimi-serve.sh status           # container + health + quick GPU snapshot
#   ./kimi-serve.sh logs             # tail the vLLM server log
#   ./kimi-serve.sh down             # stop, render final diagnostics, clean up
#
# It is also `sbatch`-able for headless serving (does up -> wait, no opencode).
#==============================================================================

#--- SBATCH headers (only consulted if you `sbatch` this file) ---------------
#SBATCH --partition=amd-mi325x
#SBATCH --nodelist=gpu-25
#SBATCH --exclusive
#SBATCH --gres=gpu:8
#SBATCH --job-name=bigkimi
#SBATCH --time=24:00:00
#SBATCH --output=/scratch/jakec/runs/bigkimi-%j.out

set -Eeuo pipefail

#==============================================================================
# EDIT ME — parameters
#==============================================================================
SCRATCH="${SCRATCH:-/scratch/jakec}"            # node-local NVMe root; keep EVERYTHING here
WEIGHTS_DIR="${WEIGHTS_DIR:-$SCRATCH/model_weights/kimi}"
MODEL_REPO="${MODEL_REPO:-moonshotai/Kimi-K2.6}" # native weights (INT4)
SERVED_NAME="${SERVED_NAME:-kimi-k2.6}"         # MUST match the opencode model key below

# Container image — PINNED to the validated build (vLLM 0.22.1) that serves K2.6
# coherently on 8x MI325X/gfx942. Re-pin only after re-validating a new digest.
#   validated   : vllm/vllm-openai-rocm @ sha256:368b2992...  (vLLM 0.22.1)  <-- in use
#   floating    : vllm/vllm-openai-rocm:latest  (recipe image; may drift)
#   AVOID       : rocm/vllm:latest        (stale ~0.9-0.11)
#   AVOID       : rocm/vllm-dev:main      (version string lies; resolved to 0.7.4)
IMAGE="${IMAGE:-docker.io/vllm/vllm-openai-rocm@sha256:368b2992c776ad653e40e9e00d38aa51cf1e9a16558b05d07c42818abd9ec031}"
IMAGE_PULL="${IMAGE_PULL:-1}"                   # 1 = `podman pull` before run; 0 = use local

# Serving shape (these match the hand-validated, coherent config)
TP="${TP:-8}"
PORT="${PORT:-8000}"
HOST_BIND="${HOST_BIND:-0.0.0.0}"
MAX_MODEL_LEN="${MAX_MODEL_LEN:-262144}"        # full K2.6 context
GPU_MEM_UTIL="${GPU_MEM_UTIL:-0.92}"            # ~96% HBM at 262k ctx; lower to 0.88 for margin
MAX_NUM_SEQS="${MAX_NUM_SEQS:-}"               # empty = vLLM default (matches validated run)
VLLM_LOG_LEVEL="${VLLM_LOG_LEVEL:-INFO}"        # set DEBUG to log full request bodies

# --- Optional serve knobs (all default OFF; documented levers) ----------------
# PREFIX_CACHING: cross-turn KV reuse. The validated run did NOT use it, and it is
#   the leading suspect for multi-turn output degradation under opencode on this
#   build. Leave OFF unless you've ruled it out. Set 1 to enable.
PREFIX_CACHING="${PREFIX_CACHING:-0}"
# BLOCK_SIZE: AMD K2.5 recipe pins --block-size=1. We tested and it was NOT needed
#   here (single-turn coherence is clean without it). Set 1 only if you see salad.
BLOCK_SIZE="${BLOCK_SIZE:-}"
# ENFORCE_EAGER: disables HIP-graph capture. Not needed here; costs throughput.
#   Set 1 only if the server crashes a few requests in.
ENFORCE_EAGER="${ENFORCE_EAGER:-0}"
# MULTIMODAL: K2.6 has a vision encoder. Off by default (coding backend sends no
#   images). Set 1 to add --mm-encoder-tp-mode data --mm-processor-cache-gb 0.
MULTIMODAL="${MULTIMODAL:-0}"

# Diagnostics
SAMPLE_INTERVAL="${SAMPLE_INTERVAL:-5}"         # seconds between GPU/vLLM samples
RENDER_INTERVAL="${RENDER_INTERVAL:-300}"       # auto-render PNGs every N seconds (0 = off)

# Identity / paths
CTR_NAME="${CTR_NAME:-kimi-${SLURM_JOB_ID:-local}}"
RUN_ID="${SLURM_JOB_ID:-$(date +%Y%m%d-%H%M%S)}"
RUN_DIR="${RUN_DIR:-$SCRATCH/runs/kimi-$RUN_ID}"

# HF transport
export HF_HOME="${HF_HOME:-$SCRATCH/hf}"
export HF_HUB_ENABLE_HF_TRANSFER="${HF_HUB_ENABLE_HF_TRANSFER:-1}"

#==============================================================================
# Derived env — keep Podman + caches OFF /home (it is slow), ON the NVMe.
# These also sidestep the usual rootless-Podman-under-SLURM gotchas (no systemd
# user session, no journald, unusable XDG_RUNTIME_DIR).
#==============================================================================
export PODMAN_ROOT="$SCRATCH/containers/storage"
export PODMAN_RUNROOT="$SCRATCH/containers/run"
export XDG_DATA_HOME="$SCRATCH/containers"
export XDG_RUNTIME_DIR="$PODMAN_RUNROOT"
export TMPDIR="$SCRATCH/tmp"
export TRITON_CACHE_DIR="$SCRATCH/triton-cache"
export VLLM_CACHE_ROOT="$SCRATCH/vllm-cache"
export DIAG_VENV="$SCRATCH/.venv-kimidiag"

mkdir -p "$WEIGHTS_DIR" "$HF_HOME" "$PODMAN_ROOT" "$PODMAN_RUNROOT" "$TMPDIR" \
         "$TRITON_CACHE_DIR" "$VLLM_CACHE_ROOT" "$RUN_DIR" \
         "$SCRATCH/runs" "$(dirname "$DIAG_VENV")" 2>/dev/null || true

DIAG_PY="$RUN_DIR/kimi_diag.py"
SAMPLE_JSONL="$RUN_DIR/metrics.jsonl"
SERVER_LOG="$RUN_DIR/server.log"
MANIFEST="$RUN_DIR/run_manifest.json"
SAMPLER_PIDFILE="$RUN_DIR/.sampler.pid"
LOGGER_PIDFILE="$RUN_DIR/.logger.pid"
OPENCODE_CFG="$RUN_DIR/opencode.json"
BASE_URL="http://localhost:${PORT}/v1"

# Rootless Podman wrapper: fixed storage roots + batch-safe cgroup/event backends.
PODMAN=( podman
  --root "$PODMAN_ROOT" --runroot "$PODMAN_RUNROOT"
  --cgroup-manager cgroupfs --events-backend file )

#==============================================================================
# Logging helpers
#==============================================================================
c_reset=$'\033[0m'; c_blue=$'\033[1;34m'; c_grn=$'\033[1;32m'
c_yel=$'\033[1;33m'; c_red=$'\033[1;31m'
log()     { printf '%s[%s]%s %s\n' "$c_blue" "$(date +%H:%M:%S)" "$c_reset" "$*"; }
ok()      { printf '%s[%s]%s %s\n' "$c_grn"  "$(date +%H:%M:%S)" "$c_reset" "$*"; }
warn()    { printf '%s[%s] WARN%s %s\n' "$c_yel" "$(date +%H:%M:%S)" "$c_reset" "$*" >&2; }
die()     { printf '%s[%s] FATAL%s %s\n' "$c_red" "$(date +%H:%M:%S)" "$c_reset" "$*" >&2; exit 1; }
section() { printf '\n%s== %s ==%s\n' "$c_blue" "$*" "$c_reset"; }

#==============================================================================
# Preflight — fail fast, with a clear reason, before doing anything expensive.
#==============================================================================
preflight() {
  section "Preflight"
  [[ -e /dev/kfd ]] || die "No /dev/kfd — you are not on a GPU node. salloc onto gpu-25 first."
  command -v podman >/dev/null || die "podman not found on PATH (expected a system binary)."
  [[ -w "$SCRATCH" ]] || die "$SCRATCH is not writable."
  [[ -n "${HF_TOKEN:-}" ]] || warn "HF_TOKEN unset — fine if weights already present, required otherwise."

  # Rootless podman sanity (subuid/subgid + userns). Fails loudly if broken.
  if ! "${PODMAN[@]}" info >/dev/null 2>&1; then
    die "podman info failed. Check rootless config (subuid/subgid, user namespaces)."
  fi

  # Overlay needs a real local FS. If /scratch is networked (Lustre/GPFS), overlay
  # breaks; warn and let the user switch to vfs via storage.conf if needed.
  local drv; drv="$("${PODMAN[@]}" info --format '{{.Store.GraphDriverName}}' 2>/dev/null || echo '?')"
  log "Podman storage driver: $drv  (root=$PODMAN_ROOT)"

  # Port free?
  if ss -ltn 2>/dev/null | grep -q ":${PORT} "; then
    die "Port ${PORT} already in use on this node. Set PORT= or stop the other server."
  fi

  log "Node:        $(hostname)"
  log "GPUs (kfd):  present"
  log "Run dir:     $RUN_DIR"
  log "Weights:     $WEIGHTS_DIR"
  log "Image:       $IMAGE"
  ok  "Preflight passed."
}

#==============================================================================
# Diagnostics code — written out once, then driven by the sampler/renderer.
# Pure stdlib for sampling; matplotlib only at render time (in a scratch venv).
#==============================================================================
write_diag_py() {
  [[ -f "$DIAG_PY" ]] && return 0
  cat > "$DIAG_PY" <<'PYEOF'
#!/usr/bin/env python3
"""Kimi/MI325X diagnostics: robust GPU + vLLM sampler and PNG renderer.

sample : append one JSONL record/interval (per-GPU power/temp/HBM/clock/util via
         amd-smi -> rocm-smi -> `podman exec amd-smi`; plus vLLM /metrics).
render : read the JSONL and emit PNGs (matplotlib).
The smi JSON schema drifts across ROCm versions, so extraction is deliberately
defensive: we search for the first plausible numeric under a set of candidate keys.
"""
import argparse, json, subprocess, sys, time, urllib.request, shlex, os

# ----- candidate keys (matched to amd-smi 7.2.x on MI325X/gfx942) -------------
# amd-smi emits a list of per-GPU dicts with nested {"value","unit"} leaves:
#   power.socket_power.value (W), temperature.hotspot|mem.value (C),
#   usage.gfx_activity.value (%), mem_usage.used_vram|total_vram.value (MB),
#   clock.gfx_0.clk.value (MHz). rocm-smi fallback keys kept alongside.
POWER_KEYS = ["socket_power", "current_socket_power", "average_socket_power",
              "power", "Average Graphics Package Power (W)"]
TEMP_KEYS  = ["hotspot", "junction", "edge", "Temperature (Sensor junction) (C)",
              "Temperature (Sensor edge) (C)", "temperature"]
MEMT_KEYS  = ["mem", "vram", "hbm", "Temperature (Sensor memory) (C)"]
UTIL_KEYS  = ["gfx_activity", "gfx", "GPU use (%)", "gpu_busy", "activity"]
VRAMU_KEYS = ["used_vram", "vram_used", "used", "VRAM Total Used Memory (B)"]
VRAMT_KEYS = ["total_vram", "vram_total", "total", "VRAM Total Memory (B)"]
SCLK_KEYS  = ["gfx_0", "sclk", "gfx_clk", "sclk_clk", "current_gfxclk",
              "SCLK clock speed:"]


def _walk_find(obj, keys):
    """Depth-first: return first numeric value whose key matches any candidate."""
    if isinstance(obj, dict):
        for k, v in obj.items():
            if k in keys:
                n = _num(v)
                if n is not None:
                    return n
        for v in obj.values():
            r = _walk_find(v, keys)
            if r is not None:
                return r
    elif isinstance(obj, list):
        for v in obj:
            r = _walk_find(v, keys)
            if r is not None:
                return r
    return None


def _num(v):
    if isinstance(v, (int, float)):
        return float(v)
    if isinstance(v, dict):  # e.g. {"value": 123, "unit": "W"}
        return _num(v.get("value"))
    if isinstance(v, str):
        s = v.strip().split()[0].rstrip("%").rstrip("C").rstrip("W")
        try:
            return float(s)
        except ValueError:
            return None
    return None


def _run(cmd):
    return subprocess.run(cmd, capture_output=True, text=True, timeout=30)


def smi_snapshot(podman_prefix, container):
    """Return list of per-GPU dicts. Try host amd-smi, host rocm-smi, then exec."""
    attempts = [
        ["amd-smi", "metric", "--json"],
        ["rocm-smi", "--showpower", "--showtemp", "--showmemuse",
         "--showuse", "--showclocks", "--json"],
    ]
    if podman_prefix and container:
        attempts.append(podman_prefix + ["exec", container, "amd-smi", "metric", "--json"])
        attempts.append(podman_prefix + ["exec", container, "rocm-smi",
                                         "--showpower", "--showtemp", "--showmemuse",
                                         "--showuse", "--showclocks", "--json"])
    for cmd in attempts:
        try:
            r = _run(cmd)
            if r.returncode != 0 or not r.stdout.strip():
                continue
            data = json.loads(r.stdout)
            return _normalise(data)
        except Exception:
            continue
    return []


def _sclk(g):
    """SCLK lives at clock.gfx_0.clk.value on amd-smi 7.2.x; fall back for rocm-smi."""
    c = g.get("clock", {}) if isinstance(g, dict) else {}
    if isinstance(c, dict):
        for k in ("gfx_0", "gfx_1", "gfx", "sclk", "gfx_clk"):
            node = c.get(k)
            if isinstance(node, dict):
                v = _num(node.get("clk", node))
                if v is not None:
                    return v
    return _walk_find(g, ["current_gfxclk", "sclk_clk", "SCLK clock speed:"])


def _normalise(data):
    """Coerce amd-smi (list) or rocm-smi (dict of cardN) into per-GPU records."""
    gpus = []
    items = []
    if isinstance(data, list):
        items = list(enumerate(data))
    elif isinstance(data, dict):
        # rocm-smi: {"card0": {...}, "card1": {...}, "system": {...}}
        items = [(i, v) for i, (k, v) in enumerate(sorted(data.items()))
                 if isinstance(v, dict) and k.lower().startswith("card")]
        if not items:  # amd-smi sometimes wraps under a key
            for v in data.values():
                if isinstance(v, list):
                    items = list(enumerate(v)); break
    for idx, g in items:
        vt = _walk_find(g, VRAMT_KEYS)
        vu = _walk_find(g, VRAMU_KEYS)
        # normalise to GiB by magnitude: amd-smi gives MB (~262128), rocm-smi
        # sometimes bytes (~2.7e11); leave already-GiB values alone.
        def to_gib(x):
            if x is None:
                return None
            if x > 1e9:
                return x / (1024**3)   # bytes
            if x > 1e3:
                return x / 1024.0      # MB
            return x                   # already GiB
        gpus.append({
            "gpu": idx,
            "power_w": _walk_find(g, POWER_KEYS),
            "temp_c": _walk_find(g, TEMP_KEYS),
            "memtemp_c": _walk_find(g, MEMT_KEYS),
            "util_pct": _walk_find(g, UTIL_KEYS),
            "vram_used_gib": to_gib(vu),
            "vram_total_gib": to_gib(vt),
            "sclk_mhz": _sclk(g),
        })
    return gpus


def vllm_metrics(base):
    """Scrape Prometheus text; sum each vllm: metric across labels."""
    out = {}
    try:
        url = base.rstrip("/").replace("/v1", "") + "/metrics"
        with urllib.request.urlopen(url, timeout=5) as resp:
            for line in resp.read().decode().splitlines():
                if not line or line[0] == "#" or not line.startswith("vllm:"):
                    continue
                name = line.split("{")[0].split(" ")[0]
                try:
                    val = float(line.rsplit(" ", 1)[1])
                except (ValueError, IndexError):
                    continue
                out[name] = out.get(name, 0.0) + val
    except Exception:
        pass
    return out


def do_sample(args):
    pod = shlex.split(args.podman) if args.podman else []
    with open(args.out, "a") as fh:
        while True:
            rec = {"t": time.time(),
                   "gpus": smi_snapshot(pod, args.container),
                   "vllm": vllm_metrics(args.base)}
            fh.write(json.dumps(rec) + "\n"); fh.flush()
            time.sleep(args.interval)


def do_render(args):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    rows = []
    with open(args.infile) as fh:
        for line in fh:
            line = line.strip()
            if line:
                try:
                    rows.append(json.loads(line))
                except json.JSONDecodeError:
                    pass
    if len(rows) < 2:
        print("not enough samples to render yet", file=sys.stderr); return
    t0 = rows[0]["t"]
    ts = [(r["t"] - t0) / 60.0 for r in rows]  # minutes
    ngpu = max((len(r.get("gpus", [])) for r in rows), default=0)

    def series(field):
        return [[_get(r, gi, field) for r in rows] for gi in range(ngpu)]

    def _get(r, gi, field):
        gs = r.get("gpus", [])
        return gs[gi].get(field) if gi < len(gs) else None

    def panel(ax, data, title, ylabel):
        for gi in range(ngpu):
            ax.plot(ts, data[gi], lw=1.0, label=f"GPU{gi}")
        ax.set_title(title); ax.set_xlabel("minutes"); ax.set_ylabel(ylabel)
        ax.grid(alpha=0.3)

    # 1) GPU dashboard ---------------------------------------------------------
    fig, axs = plt.subplots(2, 2, figsize=(15, 9))
    panel(axs[0, 0], series("power_w"),       "Per-GPU socket power", "W")
    panel(axs[0, 1], series("temp_c"),        "Per-GPU temperature (hotspot/edge)", "C")
    panel(axs[1, 0], series("vram_used_gib"), "Per-GPU HBM used", "GiB")
    panel(axs[1, 1], series("util_pct"),      "Per-GPU GFX utilisation", "%")
    axs[0, 0].legend(ncol=4, fontsize=7, loc="upper right")
    fig.suptitle("Kimi K2.6 on 8x MI325X — GPU telemetry", fontsize=14)
    fig.tight_layout(rect=[0, 0, 1, 0.97])
    p1 = os.path.join(args.outdir, "gpu_dashboard.png")
    fig.savefig(p1, dpi=130); plt.close(fig)

    # 2) Clocks + total board power -------------------------------------------
    fig, axs = plt.subplots(1, 2, figsize=(15, 4.5))
    panel(axs[0], series("sclk_mhz"), "Per-GPU SCLK", "MHz")
    pw = series("power_w")
    total = [sum(v for v in (pw[g][i] for g in range(ngpu)) if v is not None)
             for i in range(len(ts))]
    axs[1].plot(ts, total, lw=1.4, color="crimson")
    axs[1].set_title("Aggregate node GPU power"); axs[1].set_xlabel("minutes")
    axs[1].set_ylabel("W"); axs[1].grid(alpha=0.3)
    fig.tight_layout()
    p2 = os.path.join(args.outdir, "gpu_clocks_power.png")
    fig.savefig(p2, dpi=130); plt.close(fig)

    # 3) vLLM throughput + KV cache -------------------------------------------
    def vseries(key):
        return [r.get("vllm", {}).get(key) for r in rows]

    def rate(key):
        vals = vseries(key); out = [None]
        for i in range(1, len(vals)):
            a, b = vals[i - 1], vals[i]
            dt = rows[i]["t"] - rows[i - 1]["t"]
            out.append((b - a) / dt if (a is not None and b is not None and dt > 0
                                        and b >= a) else None)
        return out

    fig, axs = plt.subplots(1, 2, figsize=(15, 4.5))
    gen = rate("vllm:generation_tokens_total")
    pro = rate("vllm:prompt_tokens_total")
    axs[0].plot(ts, gen, lw=1.2, label="generation tok/s")
    axs[0].plot(ts, pro, lw=1.2, label="prompt tok/s")
    axs[0].set_title("vLLM throughput"); axs[0].set_xlabel("minutes")
    axs[0].set_ylabel("tok/s"); axs[0].grid(alpha=0.3); axs[0].legend()

    kv = vseries("vllm:gpu_cache_usage_perc")
    run_ = vseries("vllm:num_requests_running")
    wait_ = vseries("vllm:num_requests_waiting")
    ax2 = axs[1]; ax2b = ax2.twinx()
    if any(v is not None for v in kv):
        ax2.plot(ts, [(_v * 100 if (_v is not None and _v <= 1) else _v) for _v in kv],
                 color="teal", lw=1.2, label="KV cache %")
    ax2b.plot(ts, run_, color="darkorange", lw=1.0, label="running")
    ax2b.plot(ts, wait_, color="gray", lw=1.0, ls="--", label="waiting")
    ax2.set_title("KV cache + queue"); ax2.set_xlabel("minutes")
    ax2.set_ylabel("KV cache %"); ax2b.set_ylabel("requests")
    ax2.grid(alpha=0.3)
    l1, lb1 = ax2.get_legend_handles_labels(); l2, lb2 = ax2b.get_legend_handles_labels()
    ax2.legend(l1 + l2, lb1 + lb2, fontsize=8, loc="upper left")
    fig.tight_layout()
    p3 = os.path.join(args.outdir, "vllm_throughput.png")
    fig.savefig(p3, dpi=130); plt.close(fig)

    print(f"wrote: {p1}\n       {p2}\n       {p3}")


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    s = sub.add_parser("sample")
    s.add_argument("--out", required=True)
    s.add_argument("--base", required=True)
    s.add_argument("--interval", type=float, default=5.0)
    s.add_argument("--podman", default="")
    s.add_argument("--container", default="")
    s.set_defaults(fn=do_sample)
    r = sub.add_parser("render")
    r.add_argument("--infile", required=True)
    r.add_argument("--outdir", required=True)
    r.set_defaults(fn=do_render)
    a = ap.parse_args(); a.fn(a)


if __name__ == "__main__":
    main()
PYEOF
  ok "Diagnostics written: $DIAG_PY"
}

ensure_diag_venv() {
  if [[ -x "$DIAG_VENV/bin/python" ]] && "$DIAG_VENV/bin/python" -c "import matplotlib" 2>/dev/null; then
    return 0
  fi
  log "Building diagnostics venv (matplotlib) at $DIAG_VENV ..."
  python3 -m venv "$DIAG_VENV" 2>/dev/null || { warn "venv creation failed; PNG render disabled"; return 1; }
  "$DIAG_VENV/bin/pip" install --quiet --upgrade pip >/dev/null 2>&1 || true
  "$DIAG_VENV/bin/pip" install --quiet matplotlib >/dev/null 2>&1 \
    || { warn "matplotlib install failed; PNG render disabled"; return 1; }
  ok "Diagnostics venv ready."
}

#==============================================================================
# Image + weights
#==============================================================================
ensure_image() {
  section "Container image"
  if [[ "$IMAGE_PULL" == "1" ]]; then
    log "Pulling $IMAGE ..."
    "${PODMAN[@]}" pull "$IMAGE" || die "podman pull failed (network or registry issue)."
  fi
  "${PODMAN[@]}" image exists "$IMAGE" || die "Image $IMAGE not present and pull disabled."
  local digest vllm_ver
  digest="$("${PODMAN[@]}" inspect --format '{{index .RepoDigests 0}}' "$IMAGE" 2>/dev/null || echo 'n/a')"
  vllm_ver="$("${PODMAN[@]}" run --rm --entrypoint bash "$IMAGE" -lc \
              'vllm --version 2>&1 || python -c "import vllm; print(vllm.__version__)" 2>&1' \
              | tr -d '\r' | tail -n1 || echo 'unknown')"
  ok "Image digest: $digest"
  ok "vLLM version: $vllm_ver"
  # Record for reproducibility / peer review.
  printf '{\n  "image": "%s",\n  "image_digest": "%s",\n  "vllm_version": "%s",\n  "model_repo": "%s",\n  "tp": %s,\n  "max_model_len": %s,\n  "host": "%s",\n  "slurm_job": "%s",\n  "started": "%s"\n}\n' \
    "$IMAGE" "$digest" "$vllm_ver" "$MODEL_REPO" "$TP" "$MAX_MODEL_LEN" \
    "$(hostname)" "${SLURM_JOB_ID:-none}" "$(date -Is)" > "$MANIFEST"
}

ensure_weights() {
  section "Weights"
  if [[ -f "$WEIGHTS_DIR/config.json" && -f "$WEIGHTS_DIR/.download_complete" ]]; then
    ok "Weights present at $WEIGHTS_DIR (skipping download)."
    return 0
  fi
  [[ -n "${HF_TOKEN:-}" ]] || die "Weights missing and HF_TOKEN unset. export HF_TOKEN=hf_xxx"
  log "Downloading $MODEL_REPO -> $WEIGHTS_DIR (in-container) ..."
  # Use the image's own huggingface_hub so the host needs no Python deps.
  # rocm/vllm lacks hf_transfer; install it for speed, else fall back cleanly
  # (forcing HF_HUB_ENABLE_HF_TRANSFER=1 without the package is a hard error).
  "${PODMAN[@]}" run --rm \
    -e HF_TOKEN="$HF_TOKEN" \
    -e HF_HUB_ENABLE_HF_TRANSFER="$HF_HUB_ENABLE_HF_TRANSFER" \
    -v "$WEIGHTS_DIR":/weights \
    --entrypoint bash "$IMAGE" -lc \
    "pip install -q hf_transfer 2>/dev/null || export HF_HUB_ENABLE_HF_TRANSFER=0
     hf download '$MODEL_REPO' --local-dir /weights \
       || huggingface-cli download '$MODEL_REPO' --local-dir /weights" \
    || die "Weight download failed."
  touch "$WEIGHTS_DIR/.download_complete"
  ok "Weights ready."
}

#==============================================================================
# Server launch (detached) + health gate
#==============================================================================
build_serve_args() {
  # Base set = the hand-validated, coherent config.
  SERVE_ARGS=(
    serve /weights
    --served-model-name "$SERVED_NAME"
    --tensor-parallel-size "$TP"
    --host "$HOST_BIND" --port "$PORT"
    --max-model-len "$MAX_MODEL_LEN"
    --gpu-memory-utilization "$GPU_MEM_UTIL"
    --trust-remote-code
    --enable-auto-tool-choice
    --tool-call-parser kimi_k2
    --reasoning-parser kimi_k2
  )
  [[ -n "$MAX_NUM_SEQS" ]]      && SERVE_ARGS+=( --max-num-seqs "$MAX_NUM_SEQS" )
  [[ "$PREFIX_CACHING" == "1" ]] && SERVE_ARGS+=( --enable-prefix-caching )
  [[ "$MULTIMODAL" == "1" ]]   && SERVE_ARGS+=( --mm-encoder-tp-mode data --mm-processor-cache-gb 0 )
  [[ -n "$BLOCK_SIZE" ]]       && SERVE_ARGS+=( --block-size "$BLOCK_SIZE" )
  [[ "$ENFORCE_EAGER" == "1" ]] && SERVE_ARGS+=( --enforce-eager )
}

start_server() {
  section "vLLM server"
  if "${PODMAN[@]}" container exists "$CTR_NAME" 2>/dev/null; then
    warn "Container $CTR_NAME already exists; reusing. (down to reset.)"
    return 0
  fi
  build_serve_args
  log "Launching container $CTR_NAME ..."
  # AMD/ROCm env: AITER fused-MoE on, native INT4 quick-reduce, RMSNorm path per recipe.
  # Note: with --ipc=host we share the host /dev/shm, so we must NOT pass --shm-size
  # (this podman/vLLM build errors out: "cannot set shmsize ... host IPC Namespace").
  "${PODMAN[@]}" run -d --name "$CTR_NAME" \
    --log-driver k8s-file \
    --network=host --ipc=host \
    --device /dev/kfd --device /dev/dri \
    --group-add keep-groups \
    --security-opt seccomp=unconfined \
    --cap-add=SYS_PTRACE \
    ${ROCR_VISIBLE_DEVICES:+-e ROCR_VISIBLE_DEVICES="$ROCR_VISIBLE_DEVICES"} \
    -e VLLM_ROCM_USE_AITER=1 \
    -e VLLM_ROCM_QUICK_REDUCE_QUANTIZATION=INT4 \
    -e VLLM_ROCM_USE_AITER_RMSNORM=0 \
    -e VLLM_LOGGING_LEVEL="$VLLM_LOG_LEVEL" \
    -e HF_HOME=/hf \
    -e VLLM_CACHE_ROOT=/hf/vllm-cache \
    -e TRITON_CACHE_DIR=/hf/triton-cache \
    -v "$WEIGHTS_DIR":/weights:ro \
    -v "$HF_HOME":/hf \
    -v "$RUN_DIR":/run_out \
    --entrypoint vllm \
    "$IMAGE" "${SERVE_ARGS[@]}" \
    || die "Container launch failed."

  # Persist logs to the NVMe run dir.
  ( "${PODMAN[@]}" logs -f "$CTR_NAME" > "$SERVER_LOG" 2>&1 & echo $! > "$LOGGER_PIDFILE" ) || true
  ok "Container up. Logs -> $SERVER_LOG"
}

wait_health() {
  section "Health gate"
  local deadline=$(( $(date +%s) + 1800 ))   # 30 min; 640 GB INT4 load is not instant
  log "Waiting for $BASE_URL/models (up to 30 min) ..."
  while true; do
    if curl -fsS "$BASE_URL/models" >/dev/null 2>&1; then
      ok "Server healthy. Model '$SERVED_NAME' is serving."
      return 0
    fi
    if ! "${PODMAN[@]}" container exists "$CTR_NAME" 2>/dev/null \
       || [[ "$("${PODMAN[@]}" inspect -f '{{.State.Running}}' "$CTR_NAME" 2>/dev/null)" != "true" ]]; then
      warn "Container exited during startup. Last log lines:"; tail -n 40 "$SERVER_LOG" 2>/dev/null || true
      die "Server failed to start. See $SERVER_LOG"
    fi
    [[ $(date +%s) -lt $deadline ]] || die "Health gate timed out. See $SERVER_LOG"
    printf '.'; sleep 10
  done
}

#==============================================================================
# Sampler control + report
#==============================================================================
start_sampler() {
  write_diag_py
  local py="python3"; [[ -x "$DIAG_VENV/bin/python" ]] && py="$DIAG_VENV/bin/python"
  module load rocm/7.2.4 2>/dev/null || true   # host amd-smi/rocm-smi if available
  log "Starting telemetry sampler (every ${SAMPLE_INTERVAL}s) -> $SAMPLE_JSONL"
  "$py" "$DIAG_PY" sample \
      --out "$SAMPLE_JSONL" --base "$BASE_URL" --interval "$SAMPLE_INTERVAL" \
      --podman "${PODMAN[*]}" --container "$CTR_NAME" \
      >> "$RUN_DIR/sampler.log" 2>&1 &
  echo $! > "$SAMPLER_PIDFILE"

  if [[ "$RENDER_INTERVAL" -gt 0 ]]; then
    ( while kill -0 "$(cat "$SAMPLER_PIDFILE" 2>/dev/null)" 2>/dev/null; do
        sleep "$RENDER_INTERVAL"; render_report >/dev/null 2>&1 || true
      done ) &
  fi
  ok "Sampler PID $(cat "$SAMPLER_PIDFILE")."
}

stop_sampler() {
  for pf in "$SAMPLER_PIDFILE" "$LOGGER_PIDFILE"; do
    [[ -f "$pf" ]] && kill "$(cat "$pf")" 2>/dev/null || true
    rm -f "$pf" 2>/dev/null || true
  done
}

render_report() {
  ensure_diag_venv || return 1
  write_diag_py
  [[ -s "$SAMPLE_JSONL" ]] || { warn "No samples yet."; return 1; }
  "$DIAG_VENV/bin/python" "$DIAG_PY" render --infile "$SAMPLE_JSONL" --outdir "$RUN_DIR"
}

#==============================================================================
# opencode config + launch
#==============================================================================
write_opencode_config() {
  cat > "$OPENCODE_CFG" <<JSON
{
  "\$schema": "https://opencode.ai/config.json",
  "provider": {
    "mi325x-kimi": {
      "npm": "@ai-sdk/openai-compatible",
      "name": "Kimi K2.6 (local vLLM, 8x MI325X)",
      "options": { "baseURL": "${BASE_URL}", "apiKey": "sk-local" },
      "models": {
        "${SERVED_NAME}": {
          "name": "Kimi K2.6 (MI325X)",
          "limit": { "context": 200000, "output": 8192 },
          "options": { "temperature": 0.6, "top_p": 0.9 }
        }
      }
    }
  },
  "model": "mi325x-kimi/${SERVED_NAME}",
  "small_model": "mi325x-kimi/${SERVED_NAME}"
}
JSON
  ok "opencode config: $OPENCODE_CFG"
}

cmd_code() {
  command -v opencode >/dev/null || die "opencode not on PATH."
  curl -fsS "$BASE_URL/models" >/dev/null 2>&1 || die "Server not healthy. Run: $0 up"
  write_opencode_config
  export OPENCODE_CONFIG="$OPENCODE_CFG"
  local workdir="${1:-$PWD}"
  log "Launching opencode in $workdir against $BASE_URL"
  log "(If your opencode build ignores OPENCODE_CONFIG, copy $OPENCODE_CFG to"
  log " ~/.config/opencode/opencode.json or your project root.)"
  cd "$workdir"
  exec opencode
}

#==============================================================================
# Lifecycle commands
#==============================================================================
cmd_up() {
  preflight
  ensure_diag_venv || true
  ensure_image
  ensure_weights
  start_server
  wait_health
  start_sampler
  section "Ready"
  ok "OpenAI endpoint : $BASE_URL   (model: $SERVED_NAME)"
  ok "Run dir         : $RUN_DIR"
  ok "Next            : $0 code   |   $0 report   |   $0 down"
}

cmd_status() {
  section "Status"
  "${PODMAN[@]}" ps --filter "name=$CTR_NAME" --format \
    'table {{.Names}}\t{{.Status}}\t{{.Image}}' || true
  if curl -fsS "$BASE_URL/models" >/dev/null 2>&1; then ok "Health: serving"; else warn "Health: not ready"; fi
  module load rocm/7.2.4 2>/dev/null || true
  ( command -v amd-smi >/dev/null && amd-smi monitor -p -t -u -m 2>/dev/null | head -n 12 ) \
    || ( command -v rocm-smi >/dev/null && rocm-smi 2>/dev/null | head -n 14 ) \
    || "${PODMAN[@]}" exec "$CTR_NAME" rocm-smi 2>/dev/null | head -n 14 || true
}

cmd_logs() { tail -n 200 -f "$SERVER_LOG"; }

cmd_report() {
  render_report && ok "Diagnostics in $RUN_DIR (gpu_dashboard.png, gpu_clocks_power.png, vllm_throughput.png)"
}

cmd_down() {
  section "Teardown"
  stop_sampler
  render_report || warn "Final render skipped."
  "${PODMAN[@]}" stop -t 30 "$CTR_NAME" 2>/dev/null || true
  "${PODMAN[@]}" rm "$CTR_NAME" 2>/dev/null || true
  ok "Stopped. Artifacts kept in $RUN_DIR"
}

cmd_all() {            # interactive default: bring up, then opencode
  cmd_up
  cmd_code "${1:-$PWD}"
}

#==============================================================================
# Dispatch
#==============================================================================
trap 'warn "Interrupted."; stop_sampler' INT TERM

case "${1:-}" in
  up)      cmd_up ;;
  code)    shift; cmd_code "${1:-$PWD}" ;;
  report)  cmd_report ;;
  status)  cmd_status ;;
  logs)    cmd_logs ;;
  down)    cmd_down ;;
  ""|all)
    if [[ -t 1 && -z "${SLURM_JOB_ID:-}${SBATCH:-}" || -t 1 ]]; then
      cmd_all "$PWD"          # interactive shell -> opencode
    else
      cmd_up; log "Headless mode: server up. Sleeping until job end."; sleep infinity
    fi ;;
  *) die "Unknown command '$1'. Use: up | code | report | status | logs | down" ;;
esac
