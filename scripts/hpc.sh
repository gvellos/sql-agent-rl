#!/usr/bin/env bash
# Run a large open model on DTU HPC and use it from this laptop. The repo is never copied:
# the GPU job serves the model with vLLM, and an SSH tunnel exposes it at localhost:8000.
#
#   bash scripts/hpc.sh login     # 1. log in once (passphrase + DTU password); reused for 8 h
#   bash scripts/hpc.sh serve     # 2. submit a batch GPU job (waits in the queue)
#   bash scripts/hpc.sh serve-i   #    and/or: interactive GPU (no queue, shared GPU; keep it running)
#   bash scripts/hpc.sh race      # 3. wait for the first job that answers, cancel the others
#   bash scripts/hpc.sh tunnel    # 4. forward localhost:8000 -> that GPU node
#   make eval-hpc                 # 5. run the evaluation
#   bash scripts/hpc.sh stop      # 6. cancel all serving jobs (frees the GPUs)
#   bash scripts/hpc.sh status    #    any time: jobs, ready servers, latest log lines
#
# Or run the whole evaluation ON the HPC (keeps going when the laptop disconnects or sleeps):
#   bash scripts/hpc.sh setup && bash scripts/hpc.sh data   # once: vLLM, model, BIRD on scratch
#   DATA=bird SAMPLE=200 bash scripts/hpc.sh eval          # submit; first queue to start runs it
#   bash scripts/hpc.sh fetch                              # later: copy the results to runs/eval/
#
# GRPO training (Phase 2), also as a batch job:
#   SPLIT=train bash scripts/hpc.sh data                   # once: BIRD train (~30 GB) on scratch
#   TRAIN_ARGS="--steps 200" bash scripts/hpc.sh train     # RUN=<name> resumes a run
#   LORA=<run> DATA=bird SAMPLE=200 NO_THINK=1 bash scripts/hpc.sh eval   # score every checkpoint
#   (STEPS="0 100 200" for some of them; then: python -m eval.report train <run>)
#   EXTRA="--preload --describe" adds options of eval/run_eval.py (also --attempts 5, --max-turns 15)
#   Other model families: MODEL=Qwen/Qwen3.5-4B SERVED_NAME=qwen3.5-4b TOOL_PARSER=qwen3_coder \
#     VLLM_EXTRA=--language-model-only DATA=bird NO_THINK=1 bash scripts/hpc.sh eval
#
# Keep a copy of a trained adapter on this laptop (default: grpo-v3, step 110):
#   LORA=grpo-v3-binary/adapters/step_110 bash scripts/hpc.sh adapter
#
# Serve the app's model (Qwen3.5-4B), then race + tunnel as above:
#   bash scripts/hpc.sh serve-app
# Or our trained model for the agent API, then race + tunnel:
#   LORA=grpo-v3/adapters/step_110 WALLTIME=08:00 bash scripts/hpc.sh serve
#
# Storage: the job installs vLLM and downloads the model to the GPU node's temporary disk,
# deleted when the job ends, so your HPC quota is not used. Optional: `setup` makes a
# persistent install (~30 GB in scratch) so jobs start ~5-10 min faster.
#
# Settings (env vars): HPC_HOST, MODEL, SERVED_NAME, QUEUE, WALLTIME, PORT,
#                      IQUEUE, IPORT, GPU_UTIL (interactive mode; no walltime: DTU rejects -W there),
#                      QUEUES, DATA, SAMPLE, RESUME, NO_THINK, EXTRA, LORA, STEPS, TOOL_PARSER, VLLM_EXTRA (eval), RUN, TRAIN_ARGS (train)
set -euo pipefail

HPC_HOST="${HPC_HOST:-login.hpc.dtu.dk}"
USER_MODEL="${MODEL:-}" USER_SERVED_NAME="${SERVED_NAME:-}"
QUEUE="${QUEUE:-gpuv100}"                  # many GPUs; gpua40 / gpul40s fit the 32B model
if [[ "$QUEUE" == gpuv100* ]]; then
  # V100 (32 GB, compute capability 7.0) can't run AWQ models: use a smaller model at fp16.
  MODEL="${MODEL:-Qwen/Qwen3-8B}"           # ~16 GB in fp16
  SERVED_NAME="${SERVED_NAME:-qwen3-8b}"
else
  MODEL="${MODEL:-Qwen/Qwen3-32B-AWQ}"      # ~20 GB, needs a 48 GB+ Ampere/Ada/Hopper GPU
  SERVED_NAME="${SERVED_NAME:-qwen3-32b}"
fi
WALLTIME="${WALLTIME:-04:00}"
PORT="${PORT:-8000}"                       # port on the GPU node (batch jobs)
IQUEUE="${IQUEUE:-gpua100i}"               # interactive queues students may use: gpua100i, gpuv100i
IPORT="${IPORT:-8011}"                     # shared nodes: avoid the common 8000
GPU_UTIL="${GPU_UTIL:-0.35}"               # share of GPU memory on shared interactive GPUs
IMAX_LEN="${IMAX_LEN:-16384}"              # smaller KV cache on a shared GPU
# Same settings as DTU's own a100sh / voltash wrappers (2 shared GPUs per interactive node).
case "$IQUEUE" in
  gpua100i) IAPP=amperesh ;;
  *)        IAPP=voltash ;;
esac
LOCAL_PORT="${LOCAL_PORT:-8000}"           # port on this laptop (what the eval uses)

HERE="$(cd "$(dirname "$0")" && pwd)"
CM_PATH="$HOME/.ssh/cm-sql-agent-rl-%r@%h:%p"
# Keep-alive: notice a dead network within ~3 min instead of hanging, and keep idle links open.
SSH_OPTS=(-o ControlMaster=auto -o "ControlPath=$CM_PATH" -o ControlPersist=8h
          -o ServerAliveInterval=30 -o ServerAliveCountMax=6)
JOB_PREFIX="sql-agent-vllm"
EVAL_PREFIX="sql-agent-eval"
TRAIN_PREFIX="sql-agent-train"

# Run through a login shell so the LSF commands (bsub, bjobs, bkill) are on PATH.
remote() { ssh "${SSH_OPTS[@]}" -o BatchMode=yes -o LogLevel=ERROR "$HPC_HOST" "bash -lc $(printf '%q' "$*")"; }

logged_in() { ssh "${SSH_OPTS[@]}" -O check "$HPC_HOST" 2>/dev/null; }
need_login() {
  logged_in || { echo "Not logged in to $HPC_HOST. Run first:  bash scripts/hpc.sh login" >&2; exit 1; }
}

# Remote snippets. Server files: ~/.sql-agent-rl/server.<jobid> = "<node> <jobid> <port>"
# (older jobs wrote ~/.sql-agent-rl/server = "<node> <jobid>", port 8000).
LIST_JOBS="bjobs -noheader -o 'jobid stat queue job_name:40' 2>/dev/null | awk '\$4 ~ /^$JOB_PREFIX/'"
LIST_EVALS="bjobs -noheader -o 'jobid stat queue job_name:40' 2>/dev/null | awk '\$4 ~ /^($EVAL_PREFIX|$TRAIN_PREFIX)/'"
# DTU's LSF does not pass environment variables to batch jobs, so the job's settings are written
# into the job script itself: job_script FILE VAR=value ... prints FILE with those exports.
job_script() {
  local file="$1" exports="" kv line; shift
  for kv in "$@"; do exports+="export ${kv%%=*}=$(printf '%q' "${kv#*=}")"$'\n'; done
  while IFS= read -r line; do
    if [[ "$line" == "# @SETTINGS@"* ]]; then printf '%s' "$exports"; else printf '%s\n' "$line"; fi
  done < "$file"
}
# Upload a snapshot of the code as it is now (tracked + new files, not data/runs, ~100 KB) to
# $BASE/code/<tag>, with data/bird linked to BIRD on scratch. Sets CODE.
upload_code() {
  CODE="$BASE/code/$1"
  (cd "$HERE/.." && git ls-files -co --exclude-standard -z | COPYFILE_DISABLE=1 tar --no-xattrs -czf - --null -T -) \
    | remote "mkdir -p '$CODE' && tar -xzf - -C '$CODE' && mkdir -p '$CODE/data' && ln -sfn '$BASE/data/bird' '$CODE/data/bird' \
            && mkdir -p '$BASE/data/realworld/databases' && ln -sfn '$BASE/data/realworld/databases' '$CODE/data/realworld/databases' \
            && mkdir -p '$BASE/data/fresh/databases' '$CODE/data/fresh' && ln -sfn '$BASE/data/fresh/databases' '$CODE/data/fresh/databases'"
}
remote_base() {
  BASE=$(remote 'cat $HOME/.sql-agent-rl/base 2>/dev/null') || true
  [ -n "$BASE" ] || { echo "No persistent install on the HPC yet. Run:  bash scripts/hpc.sh setup" >&2; exit 1; }
}
# bsub -R for jobs that read the BLACKHOLE scratch disk: skip nodes that can't see it
# (EXCLUDE_HOSTS="" to allow all). A command-line -R replaces all #BSUB -R lines of the job
# script, so its memory and host requests are repeated.
scratch_select() {
  local hosts="${EXCLUDE_HOSTS-n-62-13-15}"
  [ -n "$hosts" ] || return 0
  echo "select[$(printf "hname!='%s' && " $hosts | sed 's/ && $//')] rusage[mem=16GB] span[hosts=1]"
}
FIND_READY='for f in $HOME/.sql-agent-rl/server $HOME/.sql-agent-rl/server.*; do
  [ -f "$f" ] || continue; read -r node job port < "$f"; port=${port:-8000}
  curl -sf -m 5 "http://$node:$port/v1/models" >/dev/null && { echo "READY $node $job $port"; exit 0; }
done; exit 0'

case "${1:-}" in
  login)
    echo "Logging in to $HPC_HOST (enter your SSH key passphrase and DTU password)."
    ssh "${SSH_OPTS[@]}" -o ControlMaster=yes -fN "$HPC_HOST"
    echo "✓ Connected. Other commands reuse this login for 8 hours."
    ;;

  setup)
    need_login
    remote "MODEL='$MODEL' bash -s" < "$HERE/hpc/setup_remote.sh"
    ;;

  data)
    # BIRD into scratch: dev (1.4 GB) for `eval`, SPLIT=train (~30 GB) for training.
    # Runs on the HPC in the background (nohup), so it finishes even if this laptop disconnects.
    need_login; remote_base
    SPLIT="${SPLIT:-dev}"; LOG="\$HOME/.sql-agent-rl/logs/download-$SPLIT.log"
    remote "mkdir -p \$HOME/.sql-agent-rl/logs && cat > \$HOME/.sql-agent-rl/download_bird.sh" \
      < "$HERE/download_bird.sh"
    remote "rm -f '$BASE/data/bird/$SPLIT.zip'; SPLIT='$SPLIT' BIRD_DIR='$BASE/data/bird' \
      nohup bash \$HOME/.sql-agent-rl/download_bird.sh > $LOG 2>&1 < /dev/null &"
    echo "Downloading BIRD $SPLIT on the HPC in the background (safe to disconnect)."
    echo "Progress:  ssh $HPC_HOST tail -3 ~/.sql-agent-rl/logs/download-$SPLIT.log   (or: bash scripts/hpc.sh status)"
    ;;

  eval)
    # The GPU job serves the model AND runs the eval on the node, then exits; nothing depends on
    # this laptop. Submitted to several queues: the first job to start runs it, the others stop.
    need_login; remote_base
    if [ -n "${LORA:-}" ]; then   # trained adapters are on top of Qwen3-4B
      MODEL="${USER_MODEL:-Qwen/Qwen3-4B}" SERVED_NAME="${USER_SERVED_NAME:-qwen3-4b}"
    else
      MODEL="${USER_MODEL:-Qwen/Qwen3-32B-AWQ}" SERVED_NAME="${USER_SERVED_NAME:-qwen3-32b}"
    fi
    DATA="${DATA:-bird}" QUEUES="${QUEUES:-gpua100 gpul40s gpua40}"
    if [ "$DATA" = bird ] && ! remote "[ -f '$BASE/data/bird/dev/dev.json' ]"; then
      echo "BIRD is not on the HPC yet. Run:  bash scripts/hpc.sh data" >&2; exit 1
    fi
    # EVAL_TAG=<tag of a submitted eval>: send more copies of that same eval to other queues
    # (QUEUES=...); they share its code and lock, so still only one of them runs it.
    if [ -n "${EVAL_TAG:-}" ]; then
      TAG="$EVAL_TAG"
      CODE="$BASE/code/$TAG"
      remote "[ -d '$CODE' ]" || { echo "No uploaded code for eval $TAG." >&2; exit 1; }
    else
      TAG="$(date +%Y%m%d-%H%M%S)"; upload_code "$TAG"
    fi
    EVAL_ARGS="--data $DATA${SAMPLE:+ --sample $SAMPLE}${LIMIT:+ --limit $LIMIT}${NO_THINK:+ --no-think}${EXTRA:+ $EXTRA}"
    # LORA=<train run>: evaluate its saved checkpoints (every 10 steps; STEPS="50 200" for some),
    # all served by one vLLM and scored one after another. Step 0 = the untrained base model.
    # LORA=<train run>/<adapter dir>: one specific adapter.
    LORA_MODULES="" EVAL_MODELS=""
    if [ -n "${LORA:-}" ]; then
      if [[ "$LORA" == */* ]]; then
        path="$BASE/runs/train/$LORA"
        remote "[ -f '$path/adapter_config.json' ]" || { echo "No adapter at $path" >&2; exit 1; }
        LORA_MODULES="${LORA//\//-}=$path"; EVAL_MODELS="${LORA//\//-}"
      else
        saved=$(remote "ls -d '$BASE/runs/train/$LORA'/adapters/step_* 2>/dev/null" | sed 's/.*step_//' | sort -n)
        [ -n "$saved" ] || { echo "No saved adapters in runs/train/$LORA on the HPC" >&2; exit 1; }
        kept=$(awk '$1 % 10 == 0' <<<"$saved")   # others are temporary while a run is training
        for st in ${STEPS:-$kept}; do
          grep -qx "$st" <<<"$saved" || { echo "No adapter for step $st (saved: $(echo $saved))" >&2; exit 1; }
          if [ "$st" = 0 ]; then EVAL_MODELS+="$SERVED_NAME "; continue; fi
          LORA_MODULES+="$LORA-step$st=$BASE/runs/train/$LORA/adapters/step_$st "
          EVAL_MODELS+="$LORA-step$st "
        done
      fi
      echo "Checkpoints to evaluate: $EVAL_MODELS"
    fi
    if [ -n "${RESUME:-}" ]; then
      RUN="$(basename "$RESUME")"
      if [ -d "$RESUME" ]; then   # a laptop run: upload it so the job can continue it
        COPYFILE_DISABLE=1 tar --no-xattrs -czf - -C "$(dirname "$RESUME")" "$RUN" | remote "mkdir -p '$BASE/runs/eval' && tar -xzf - -C '$BASE/runs/eval'"
      fi
      EVAL_ARGS="$EVAL_ARGS --resume $BASE/runs/eval/$RUN"
    fi
    echo "Eval $TAG: $MODEL, $EVAL_ARGS"
    sel=$(scratch_select)
    n_sub=0
    for q in $QUEUES; do
      if [[ "$q" == gpuv100* ]]; then
        # The persistent install's PyTorch (CUDA 13) has no kernels for V100 (compute capability 7.0).
        echo "  ($q: skipped, V100s can't run the installed PyTorch)"; continue
      fi
      if job_script "$HERE/hpc/serve_vllm.lsf" MODEL="$MODEL" SERVED_NAME="$SERVED_NAME" PORT="$PORT" \
                 EVAL_ARGS="$EVAL_ARGS" EVAL_TAG="$TAG" CODE_DIR="$CODE" LORA_MODULES="$LORA_MODULES" EVAL_MODELS="$EVAL_MODELS" \
                 TOOL_PARSER="${TOOL_PARSER:-hermes}" VLLM_EXTRA="${VLLM_EXTRA:-}" \
        | remote "mkdir -p \$HOME/.sql-agent-rl/logs && bsub -q '$q' -W '$WALLTIME' -J '$EVAL_PREFIX-$TAG' ${sel:+-R \"$sel\"} \
                  -o \"\$HOME/.sql-agent-rl/logs/%J.out\""; then n_sub=$((n_sub + 1)); else echo "  ($q: not submitted)"; fi
    done
    [ "$n_sub" -gt 0 ] || { echo "Nothing was submitted." >&2; exit 1; }
    echo "Submitted. You can disconnect now; the job keeps running."
    echo "Progress:  bash scripts/hpc.sh status      Results:  bash scripts/hpc.sh fetch"
    ;;

  train)
    # GRPO training as a batch job (see scripts/hpc/train_grpo.lsf); safe to disconnect.
    #   RUN=<name> continues an existing run from its last checkpoint.
    need_login; remote_base
    remote "[ -f '$BASE/data/bird/train/train.json' ]" \
      || { echo "BIRD train is not on the HPC yet. Run:  SPLIT=train bash scripts/hpc.sh data" >&2; exit 1; }
    TAG="$(date +%Y%m%d-%H%M%S)"; upload_code "$TAG"
    RUN="${RUN:-$TAG}"; RUN_DIR="$BASE/runs/train/$RUN"
    TRAIN_ARGS="${TRAIN_ARGS:-}"
    remote "[ -f '$RUN_DIR/checkpoint/state.json' ]" && TRAIN_ARGS="$TRAIN_ARGS --resume"
    TWALL="${WALLTIME_TRAIN:-24:00}"; WMIN=$(( 10#${TWALL%%:*} * 60 + 10#${TWALL##*:} ))
    TQUEUES="${QUEUES:-gpua100 gpul40s}"
    echo "Training run $RUN: ${USER_MODEL:-Qwen/Qwen3-4B}, $TRAIN_ARGS (walltime $TWALL)"
    for q in $TQUEUES; do
      # The 80 GB A100s, not the 40 GB ones. A command-line -R replaces ALL #BSUB -R lines of the
      # job script, so the memory (per core: DTU's limit is per process) and single-host
      # requirements are repeated here.
      # Also skips the nodes that can't see BLACKHOLE (EXCLUDE_HOSTS, see `eval`).
      conds=(); [ "$q" = gpua100 ] && conds+=("gpu80gb")
      for h in ${EXCLUDE_HOSTS-n-62-13-15}; do conds+=("hname!='$h'"); done
      sel=""
      if [ ${#conds[@]} -gt 0 ]; then
        sel="-R \"select[$(printf '%s && ' "${conds[@]}" | sed 's/ && $//')] rusage[mem=16GB] span[hosts=1]\""
      fi
      job_script "$HERE/hpc/train_grpo.lsf" MODEL="${USER_MODEL:-Qwen/Qwen3-4B}" RUN_TAG="$RUN" \
                 RUN_DIR="$RUN_DIR" CODE_DIR="$CODE" TRAIN_ARGS="$TRAIN_ARGS" WALLTIME_MIN="$WMIN" \
        | remote "mkdir -p \$HOME/.sql-agent-rl/logs && bsub -q '$q' -W '$TWALL' $sel -J '$TRAIN_PREFIX-$RUN' \
                  -o \"\$HOME/.sql-agent-rl/logs/%J.out\"" || echo "  ($q: not submitted)"
    done
    echo "Submitted. You can disconnect now; the job keeps running."
    echo "Progress:  bash scripts/hpc.sh status      Metrics:  bash scripts/hpc.sh fetch"
    ;;

  fetch)
    # Copy eval results from scratch into runs/eval/ on this laptop (only new or changed files).
    need_login; remote_base
    mkdir -p "$HERE/../runs/eval"
    rsync -a -e "ssh ${SSH_OPTS[*]} -o BatchMode=yes" "$HPC_HOST:$BASE/runs/eval/" "$HERE/../runs/eval/"
    if remote "[ -d '$BASE/runs/train' ]"; then   # training metrics and samples, not the weights
      mkdir -p "$HERE/../runs/train"
      rsync -a --exclude 'adapters/' --exclude 'checkpoint/' --exclude 'vllm.*.log' \
        -e "ssh ${SSH_OPTS[*]} -o BatchMode=yes" "$HPC_HOST:$BASE/runs/train/" "$HERE/../runs/train/"
    fi
    echo "Done. See:  make report"
    ;;

  realworld)
    # The real-world test set's databases (built by scripts/make_realworld.py) to scratch, for `eval`.
    need_login; remote_base
    remote "mkdir -p '$BASE/data/realworld/databases'"
    rsync -a -e "ssh ${SSH_OPTS[*]} -o BatchMode=yes" "$HERE/../data/realworld/databases/" "$HPC_HOST:$BASE/data/realworld/databases/"
    echo "Uploaded. Then:  DATA=realworld ... bash scripts/hpc.sh eval"
    ;;

  adapter)
    # Copy one trained adapter from scratch to runs/train/ on this laptop: `fetch` leaves the weights
    # out, and scratch is no place for the only copy.
    need_login; remote_base
    LORA="${LORA:-grpo-v3/adapters/step_110}"
    remote "[ -f '$BASE/runs/train/$LORA/adapter_config.json' ]" \
      || { echo "No adapter at $BASE/runs/train/$LORA" >&2; exit 1; }
    mkdir -p "$HERE/../runs/train/$LORA"
    rsync -a -e "ssh ${SSH_OPTS[*]} -o BatchMode=yes" "$HPC_HOST:$BASE/runs/train/$LORA/" "$HERE/../runs/train/$LORA/"
    du -sh "$HERE/../runs/train/$LORA"
    ;;

  serve-app)
    # The app's default model (api/config.py): Qwen3.5-4B, on the first of several queues to start.
    MODEL=Qwen/Qwen3.5-4B SERVED_NAME=qwen3.5-4b TOOL_PARSER=qwen3_coder VLLM_EXTRA=--language-model-only \
      QUEUES="${QUEUES:-gpua100 gpul40s gpua40}" WALLTIME="${WALLTIME:-08:00}" exec bash "$0" serve
    ;;

  serve)
    need_login
    queues="${QUEUES:-$QUEUE}" LORA_MODULES="" sel=""
    if [ -n "${LORA:-}" ]; then
      # LORA=<train run>/adapters/step_<n>: serve that trained adapter (as <train run>, or LORA_NAME)
      # next to its base model Qwen3-4B, e.g. for the agent API. The adapter is on scratch, so this
      # needs the persistent install; submitted to several queues, `race` keeps the first one.
      remote_base
      MODEL="${USER_MODEL:-Qwen/Qwen3-4B}" SERVED_NAME="${USER_SERVED_NAME:-qwen3-4b}"
      path="$BASE/runs/train/$LORA"
      remote "[ -f '$path/adapter_config.json' ]" || { echo "No adapter at $path" >&2; exit 1; }
      LORA_MODULES="${LORA_NAME:-${LORA%%/*}}=$path"
      queues="${QUEUES:-gpua100 gpul40s gpua40}" sel=$(scratch_select)
      echo "Serving $MODEL as $SERVED_NAME, adapter ${LORA_MODULES%%=*} ($path)"
    fi
    for q in $queues; do
      if [ -n "$LORA_MODULES" ] && [[ "$q" == gpuv100* ]]; then
        echo "  ($q: skipped, V100s can't run the installed PyTorch)"; continue
      fi
      job_script "$HERE/hpc/serve_vllm.lsf" MODEL="$MODEL" SERVED_NAME="$SERVED_NAME" PORT="$PORT" \
          LORA_MODULES="$LORA_MODULES" TOOL_PARSER="${TOOL_PARSER:-hermes}" VLLM_EXTRA="${VLLM_EXTRA:-}" \
        | remote "mkdir -p \$HOME/.sql-agent-rl/logs && bsub -q '$q' -W '$WALLTIME' ${sel:+-R \"$sel\"} \
                  -o \"\$HOME/.sql-agent-rl/logs/%J.out\"" || echo "  ($q: not submitted)"
    done
    echo "Submitted. Then:  bash scripts/hpc.sh race"
    ;;

  serve-i)
    # Interactive GPU: starts without queueing, but the job lives only as long as this command.
    need_login
    remote "mkdir -p \$HOME/.sql-agent-rl/logs && cat > \$HOME/.sql-agent-rl/serve_vllm.sh" \
      < "$HERE/hpc/serve_vllm.lsf"
    echo "Starting $MODEL on interactive queue $IQUEUE (GPU memory share $GPU_UTIL). Keep this running."
    remote "export ESUB_BYPASS=1 ESUB_QUIET=1 DCCGPU=\$((\$(id -u) % 2));
      MODEL='$MODEL' SERVED_NAME='$SERVED_NAME' PORT='$IPORT' GPU_UTIL='$GPU_UTIL' MAX_LEN='$IMAX_LEN' \
      bsub -I -q '$IQUEUE' -app '$IAPP' -gpu 'num=2:mode=shared' -J '$JOB_PREFIX-i' \
           bash \$HOME/.sql-agent-rl/serve_vllm.sh"
    ;;

  status)
    need_login
    remote "echo 'JOBID STAT QUEUE NAME'; $LIST_JOBS; $LIST_EVALS; echo;
            $FIND_READY" | sed 's/^READY/ready:/'
    remote 'f=$(ls -t $HOME/.sql-agent-rl/logs/*.out 2>/dev/null | head -1);
            [ -n "$f" ] && { echo "== $f"; tail -n 8 "$f"; };
            for d in $HOME/.sql-agent-rl/logs/download-*.log; do
              [ -f "$d" ] && { echo "== $d"; tail -n 2 "$d"; }; done; true'
    ;;

  race|wait)
    # Poll every minute until any serving job answers; cancel the others.
    # Exit codes: 0 ready, 1 no job left, 2 login lost.
    while true; do
      logged_in || { echo "LOGIN LOST: run 'bash scripts/hpc.sh login' again (batch jobs keep running)."; exit 2; }
      ready=$(remote "$FIND_READY") || { sleep 60; continue; }
      if [[ "$ready" == READY* ]]; then
        read -r _ NODE JOB P <<<"$ready"
        echo "READY: job $JOB on $NODE:$P"
        others=$(remote "$LIST_JOBS" | awk -v keep="$JOB" '$1 != keep {print $1}' | tr '\n' ' ')
        if [ -n "${others// }" ]; then
          echo "Cancelling the other jobs: $others"
          remote "bkill $others >/dev/null 2>&1 || true"
        fi
        remote "echo '$NODE $JOB $P' > \$HOME/.sql-agent-rl/active"
        exit 0
      fi
      jobs=$(remote "$LIST_JOBS") || { sleep 60; continue; }
      if [ -z "$jobs" ]; then echo "NO JOBS LEFT (they ended or failed). See: bash scripts/hpc.sh status"; exit 1; fi
      echo "$(date +%H:%M) waiting: $(awk '{printf "%s(%s,%s) ", $1, $3, $2}' <<<"$jobs")"
      sleep 60
    done
    ;;

  tunnel)
    need_login
    read -r NODE JOB P < <(remote 'cat $HOME/.sql-agent-rl/active 2>/dev/null') || true
    if [ -z "${NODE:-}" ]; then echo "No active server yet. Run:  bash scripts/hpc.sh race" >&2; exit 1; fi
    echo "Tunnel: localhost:$LOCAL_PORT -> $NODE:$P (job $JOB)."
    # With a shared login connection the forward is handed to it and this returns immediately.
    ssh "${SSH_OPTS[@]}" -N -L "$LOCAL_PORT:$NODE:$P" "$HPC_HOST"
    ;;

  stop)
    need_login
    read -r NODE _ P < <(remote 'cat $HOME/.sql-agent-rl/active 2>/dev/null') || true
    ids=$(remote "$LIST_JOBS" | awk '{print $1}' | tr '\n' ' ')
    if [ -n "${ids// }" ]; then remote "bkill $ids"; else echo "No serving jobs."; fi
    remote 'rm -f $HOME/.sql-agent-rl/server $HOME/.sql-agent-rl/server.* $HOME/.sql-agent-rl/active'
    # Remove the tunnel's port forward, so the next `tunnel` can use the local port again.
    if [ -n "${NODE:-}" ]; then
      ssh "${SSH_OPTS[@]}" -O cancel -L "$LOCAL_PORT:$NODE:$P" "$HPC_HOST" 2>/dev/null && echo "Tunnel closed."
    fi
    true
    ;;

  logout)
    ssh "${SSH_OPTS[@]}" -O exit "$HPC_HOST" 2>/dev/null && echo "Logged out." || echo "Not logged in."
    ;;

  *)
    sed -n '2,/^set -euo/{/^#/p;}' "$0"; exit 1 ;;
esac
