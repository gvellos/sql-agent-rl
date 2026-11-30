#!/usr/bin/env bash
# Run a large open model on DTU HPC and use it from this laptop. The repo is never copied:
# the GPU job serves the model with vLLM, and an SSH tunnel exposes it at localhost:8000.
#
#   bash scripts/hpc.sh login     # 1. log in once (passphrase + DTU password); reused for 8 h
#   bash scripts/hpc.sh serve     # 2. submit the GPU job that serves the model
#   bash scripts/hpc.sh status    #    job state + last log lines (or: wait, until "ready")
#   bash scripts/hpc.sh tunnel    # 3. forward localhost:8000 -> GPU node (keep it open)
#   make eval-hpc                 # 4. in another terminal: run the evaluation
#   bash scripts/hpc.sh stop      # 5. cancel the job when done (frees the GPU)
#
# Storage: the job installs vLLM and downloads the model to the GPU node's temporary disk,
# deleted when the job ends, so your HPC quota is not used. Optional: `setup` makes a
# persistent install (~30 GB in scratch) so jobs start ~5-10 min faster.
#
# Settings (override as env vars): HPC_HOST, MODEL, SERVED_NAME, QUEUE, WALLTIME, PORT
set -euo pipefail

HPC_HOST="${HPC_HOST:-login.hpc.dtu.dk}"
QUEUE="${QUEUE:-gpuv100}"                  # many GPUs, short waits; gpua40 / gpul40s fit the 32B model
if [[ "$QUEUE" == gpuv100* ]]; then
  # V100 (32 GB, compute capability 7.0) can't run AWQ models: use a smaller model at fp16.
  MODEL="${MODEL:-Qwen/Qwen3-8B}"           # ~16 GB in fp16
  SERVED_NAME="${SERVED_NAME:-qwen3-8b}"
else
  MODEL="${MODEL:-Qwen/Qwen3-32B-AWQ}"      # ~20 GB, needs a 48 GB+ Ampere/Ada/Hopper GPU
  SERVED_NAME="${SERVED_NAME:-qwen3-32b}"
fi
WALLTIME="${WALLTIME:-04:00}"
PORT="${PORT:-8000}"

HERE="$(cd "$(dirname "$0")" && pwd)"
CM_PATH="$HOME/.ssh/cm-sql-agent-rl-%r@%h:%p"
SSH_OPTS=(-o ControlMaster=auto -o "ControlPath=$CM_PATH" -o ControlPersist=8h)

# Run through a login shell so the LSF commands (bsub, bjobs, bkill) are on PATH.
remote() { ssh "${SSH_OPTS[@]}" -o BatchMode=yes -o LogLevel=ERROR "$HPC_HOST" "bash -lc $(printf '%q' "$*")"; }

need_login() {
  if ! ssh "${SSH_OPTS[@]}" -O check "$HPC_HOST" 2>/dev/null; then
    echo "Not logged in to $HPC_HOST. Run first:  bash scripts/hpc.sh login" >&2
    exit 1
  fi
}

case "${1:-}" in
  login)
    echo "Logging in to $HPC_HOST (enter your SSH key passphrase and DTU password)."
    ssh "${SSH_OPTS[@]}" -o ControlMaster=yes -fN "$HPC_HOST"
    echo "✓ Connected. Other commands reuse this login for 8 hours."
    ;;

  setup)
    need_login
    remote 'bash -s' < "$HERE/hpc/setup_remote.sh"
    ;;

  serve)
    need_login
    remote "mkdir -p \$HOME/.sql-agent-rl/logs && MODEL='$MODEL' SERVED_NAME='$SERVED_NAME' PORT='$PORT' \
      bsub -q '$QUEUE' -W '$WALLTIME' -o \"\$HOME/.sql-agent-rl/logs/%J.out\"" < "$HERE/hpc/serve_vllm.lsf"
    echo "Submitted. Check progress with:  bash scripts/hpc.sh status"
    ;;

  status)
    need_login
    remote 'bjobs -w -J sql-agent-vllm 2>&1; echo;
            f=$(ls -t $HOME/.sql-agent-rl/logs/*.out 2>/dev/null | head -1);
            [ -n "$f" ] && { echo "== $f"; tail -n 15 "$f"; };
            [ -f $HOME/.sql-agent-rl/server ] && { echo; echo "server: $(cat $HOME/.sql-agent-rl/server)"; }'
    ;;

  wait)
    # Poll every minute until the server is ready. Exit codes: 0 ready, 1 job gone, 2 login lost.
    while true; do
      if ! ssh "${SSH_OPTS[@]}" -O check "$HPC_HOST" 2>/dev/null; then
        echo "LOGIN LOST: run 'bash scripts/hpc.sh login' again (the job keeps running)."; exit 2
      fi
      out=$(remote 'bjobs -w -J sql-agent-vllm 2>&1;
                    f=$(ls -t $HOME/.sql-agent-rl/logs/*.out 2>/dev/null | head -1);
                    [ -n "$f" ] && tail -n 40 "$f"') || { sleep 60; continue; }
      if grep -q "=== ready" <<<"$out"; then echo "READY"; tail -n 5 <<<"$out"; exit 0; fi
      if ! grep -qE " (PEND|RUN) " <<<"$out"; then echo "JOB ENDED"; tail -n 40 <<<"$out"; exit 1; fi
      echo "$(date +%H:%M) $(grep -oE ' (PEND|RUN) ' <<<"$out" | head -1)"
      sleep 60
    done
    ;;

  tunnel)
    need_login
    read -r NODE JOB < <(remote 'cat $HOME/.sql-agent-rl/server 2>/dev/null') || true
    if [ -z "${NODE:-}" ]; then echo "No running server found. Run 'serve' and wait for it." >&2; exit 1; fi
    echo "Tunnel: localhost:$PORT -> $NODE:$PORT (job $JOB). Leave this open; Ctrl-C to close."
    ssh "${SSH_OPTS[@]}" -N -L "$PORT:$NODE:$PORT" "$HPC_HOST"
    ;;

  stop)
    need_login
    remote 'bkill -J sql-agent-vllm 2>&1 || true; rm -f $HOME/.sql-agent-rl/server'
    ;;

  logout)
    ssh "${SSH_OPTS[@]}" -O exit "$HPC_HOST" 2>/dev/null && echo "Logged out." || echo "Not logged in."
    ;;

  *)
    sed -n '2,18p' "$0"; exit 1 ;;
esac
