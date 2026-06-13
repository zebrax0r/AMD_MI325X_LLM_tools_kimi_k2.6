# Kimi K2.6 on 8× MI325X — Runbook

Deployment record for serving Kimi K2.6 (1T MoE, native INT4) under vLLM in
rootless Podman, on an 8× AMD Instinct MI325X node under SLURM, as an agentic
coding backend for opencode. Written so a scratch wipe is a 10-minute rebuild.

## Validated environment

| Item | Value |
|---|---|
| Node | gpu-25, partition `amd-mi325x` |
| GPUs | 8× MI325X, gfx942, 256 GB HBM3E each (~2 TB total) |
| Host ROCm driver | 7.2.4 (container ships its own userspace; need not match) |
| Container image | `vllm/vllm-openai-rocm` |
| Image digest | `sha256:368b2992c776ad653e40e9e00d38aa51cf1e9a16558b05d07c42818abd9ec031` |
| vLLM | 0.22.1 |
| Weights | `moonshotai/Kimi-K2.6`, native INT4, ~640 GB, at `/scratch/jakec/model_weights/kimi` |
| Endpoint | `http://localhost:8000/v1`, served name `kimi-k2.6` |

At 262144 context + 0.92 mem-util the cluster sits at **~96.5% HBM (≈9 GB free/GPU)**.
Drop `--gpu-memory-utilization` to 0.88, or `--max-model-len` to 131072, for margin.

## Files in this set

| File | Purpose |
|---|---|
| `kimi-serve.sh` | Full launcher: pull → weights → serve (detached) → health-gate → telemetry sampler → opencode handoff. Subcommands `up/code/report/status/logs/down`. |
| `kimi-up-minimal.sh` | Bare-bones fallback. The exact validated podman command only. `up/logs/test/down`. Use if the full script is broken/missing. |
| `opencode.jsonc` | opencode provider config pointing at the local endpoint. |
| `RUNBOOK.md` | This file. |

## Rebuild from scratch (clean node / wiped scratch)

```bash
# 0. Allocate the node
salloc -p amd-mi325x -w gpu-25 --exclusive --gres=gpu:8 --job-name=bigkimi --time=24:00:00

# 1. Restore these files into /scratch/jakec (see "Transfer" below — use base64).
#    Then: chmod +x kimi-serve.sh kimi-up-minimal.sh

# 2. Stage weights (one-off, ~640 GB; resumes if interrupted)
export HF_TOKEN=hf_xxx
mkdir -p /scratch/jakec/model_weights/kimi
# hf_transfer is NOT in the image; install-or-fallback handled by kimi-serve.sh,
# or download host-side if you have hf:  hf download moonshotai/Kimi-K2.6 \
#   --local-dir /scratch/jakec/model_weights/kimi

# 3a. Fast path — bare-bones:
export HF_TOKEN=hf_xxx
./kimi-up-minimal.sh up           # health-gates; ~10–20 min first boot
./kimi-up-minimal.sh test         # confirm coherent output

# 3b. Full path — instrumented + opencode:
export HF_TOKEN=hf_xxx
./kimi-serve.sh up                # also starts telemetry sampler
./kimi-serve.sh code ~/project    # writes opencode config, launches opencode
```

## Transfer (avoid the line-ending / smart-quote corruption)

Editors and browser paste mangle these scripts (CRLF, curly quotes, eaten
newlines) and break heredocs. Move them **binary-safe**: `scp` directly, or
base64. To verify integrity after transfer:

```bash
sed -i 's/\r$//' kimi-serve.sh        # strip any CR
bash -n kimi-serve.sh && echo PARSE-OK
sha256sum kimi-serve.sh               # compare to recorded checksum
```

Keep `sed -i 's/\r$//' && bash -n` as a reflex after every sync.

## Gotchas hit, and the fixes (so you don't re-derive them)

| Symptom | Cause | Fix |
|---|---|---|
| `here-document ... unexpected end of file` | CRLF / mangled transfer broke heredoc terminator | `sed -i 's/\r$//'`; transfer via base64; verify sha256 |
| vLLM version 0.11.2 / 0.7.4 | `rocm/vllm:latest` is stale; `rocm/vllm-dev:main` reports a fake-old version string | Use `vllm/vllm-openai-rocm` pinned by the digest above (0.22.1) |
| `hf_transfer ... not available` fatal | Image lacks `hf_transfer` but `HF_HUB_ENABLE_HF_TRANSFER=1` forces it | Install in-container or unset the flag (script does this) |
| Launch hangs silently after server header | Stale storage lock from an aborted run | clear stray podman procs; `podman ... rm -af`; relaunch |
| `cannot set shmsize ... host IPC Namespace` | `--shm-size` is invalid with `--ipc=host` | Drop `--shm-size`; keep `--ipc=host` |
| `pod logs -f` → `journald ... without journald --events-backend` | Container used journald driver; alias forces `--events-backend file` | Launch with `--log-driver k8s-file` (both scripts do); or read via `journalctl CONTAINER_NAME=kimi-k2 -f` |

## Decode behaviour — what's confirmed

Tested directly against the server, all **coherent**:

- chat, greedy (temp 0) and sampled (0.6/0.9) — clean
- thinking ON, greedy, 2000 tokens continuous reasoning — clean
- thinking OFF — clean, content populates immediately
- single-turn tool-calling (`--tool-call-parser kimi_k2`) — clean tool_call block

So weights, kernels, INT4 quant, AITER MoE, sampling, reasoning parser, and
single-turn tools are all **good**. `--block-size=1` and quant changes were
tested and are **not** needed on this hardware.

Note: with thinking on, reasoning consumes the token budget first; a small
`max_tokens` can return `content: null` with everything in `reasoning`. That is
budget starvation, not a fault. opencode sends large budgets, so content appears.

Quick coherence check:

```bash
curl -s http://localhost:8000/v1/chat/completions -H 'Content-Type: application/json' \
  -d '{"model":"kimi-k2.6","messages":[{"role":"user","content":"List 3 uses for a paperclip, one per line."}],"max_tokens":300,"temperature":0.6,"chat_template_kwargs":{"thinking":false}}' \
  | python3 -m json.tool
```

## OPEN ISSUE — opencode multi-turn degradation (not yet root-caused)

Under sustained opencode sessions, output degrades into token salad (mixed
scripts) and repetition loops (`been've been've ...`) after running fine for a
while. **No direct curl reproduces it** — every single-turn test above is clean.
The failure is specific to opencode's multi-turn, growing-context, tool-result
loop. It is therefore a context-scale / request-shape issue, not a model fault.

Leading suspects, in order, and the levers (all wired into `kimi-serve.sh`):

1. **Prefix-cache corruption.** `--enable-prefix-caching` serving stale/misaligned
   KV across turns on this build. The validated config does **not** use it.
   `PREFIX_CACHING` defaults **0**. Keep it off until ruled out.
2. **Context overflow → silent truncation.** Context growing past `--max-model-len`
   and getting truncated mid-structure (severing a tool-call/reasoning block).
   Mitigation: `opencode.jsonc` caps `limit.context` at 200000 (< 262144) so
   opencode compacts first.
3. **KV-cache preemption at ~96.5% HBM.** OOM recovery mangling state instead of
   cleanly evicting. Mitigation: `GPU_MEM_UTIL=0.88` or `MAX_MODEL_LEN=131072`.

### Next diagnostic step (do this, don't keep guessing)

Run with debug logging and capture what opencode actually sends at the moment it
breaks:

```bash
VLLM_LOG_LEVEL=DEBUG ./kimi-serve.sh up      # or DEBUG=1 ./kimi-up-minimal.sh up
# drive opencode to failure, then in another shell:
journalctl CONTAINER_NAME=kimi-k2 -f \
  | grep -iE 'prompt_tokens|maximum context|exceed|truncat|preempt|prefix|nan|inf'
```

Read off: prompt token count at failure (vs 262144), any truncation/preemption
notices, any NaN/inf. That distinguishes the three suspects. Record how many
turns deep opencode gets before it breaks.
