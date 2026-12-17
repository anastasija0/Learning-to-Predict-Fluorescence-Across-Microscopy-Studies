#!/usr/bin/env bash
# Commands:
#   bash scripts/dev_pod_rcp.sh start [options]   submit the pod, wait until it runs, open a shell in it
#   bash scripts/dev_pod_rcp.sh shell             open a shell in the running pod (starts in /scratch/<you>)
#   bash scripts/dev_pod_rcp.sh status            show the pod's state, node and GPU
#   bash scripts/dev_pod_rcp.sh stop              delete the pod or training job (frees the GPU)
#   bash scripts/dev_pod_rcp.sh list              list all your jobs
#   bash scripts/dev_pod_rcp.sh train [options] -- COMMAND ...    run COMMAND as a training job (see below)
#   bash scripts/dev_pod_rcp.sh train [options] --script FILE     run a bash script of the repository as one
#   bash scripts/dev_pod_rcp.sh logs              follow the output of the pod or training job
#
# Training jobs (train): the same container, volumes and identity as the dev pod, but non-interactive: no 12 h
# limit (that is for interactive pods; a GPU left idle for 2 h is still stopped), the GPU is freed as soon as the
# command ends, and nothing needs a shell kept open. COMMAND runs in the repository (in the pod: its /scratch
# path) with PYTHONPATH=<repo>/src and LMC_SCRATCH set; its output goes to `logs` and to runs/jobs/<job>.log.
# A job above your quota can be stopped and restarted by the cluster, which runs COMMAND again from the start:
# give resumable commands (training.cv, or training.train --resume). Examples:
#   bash scripts/dev_pod_rcp.sh train --name cv1 --cpu 16 --memory 96G --script cv_lmc1.sh
#   bash scripts/dev_pod_rcp.sh train --name nuc --pool a100-40g -- python3 -m training.train \
#       --config configs/pix2pix_baseline/nucleus.yaml --dataset lmc2
#   bash scripts/dev_pod_rcp.sh logs --name cv1
#
# Options:
#   --gpu N        GPUs to request (default 1; 0 = CPU-only pod, e.g. for downloading data)
#   --image IMG    container image (default: the PyTorch image we tested on RCP's V100s; train: the team image
#                  with the project's dependencies, RCP_TRAIN_IMAGE)
#   --cpu N        CPU cores to request (default: cluster default)
#   --memory M     memory to request, e.g. 32G (default: cluster default)
#   --pool P       GPU node pool(s), comma-separated in order of preference: default (A100 80 GB), a100-40g,
#                  v100, h100, h200 (default: the project's, i.e. default). Your guaranteed quota is in default,
#                  a100-40g and v100; h100 / h200 only run above quota (start: with --preemptible)
#   --name NAME    run several pods or jobs side by side: dev-<you>-<NAME> (train: train-<you>-<NAME>);
#                  use the same --name with shell/status/stop/logs
#   --env K=V      an environment variable for the pod or job (repeatable)
#   --detach       with start: don't open a shell afterwards
#   --preemptible  start: may go over the project's GPU quota (e.g. 2 GPUs on a 1-GPU quota), but the cluster can
#                  stop the pod at any time when others need the GPUs (training.cv then resumes with the same
#                  command). Training jobs may go over the quota without it.
#
# Environment overrides:
#   RCP_PROJECT      Run:ai project      (default: lib-<you>)
#   RCP_IMAGE        default image
#   RCP_TRAIN_IMAGE  default image of training jobs (default: registry.rcp.epfl.ch/ml-lmc-cs433/lmc:v1)
#   RCP_LMC_SCRATCH  LMC_SCRATCH of training jobs, where the shared data is (default: /scratch/anstojan)
#   RCP_POD_REPO     the repository inside the pod (default: this repository's /scratch path)
#   RCP_SCRATCH_PVC  scratch volume      (default: lib-scratch, mounted at /scratch)
#   RCP_HOME_PVC     home volume         (default: home, mounted at /home/<you>)
#
# Identity: pods run with --run-as-user, i.e. your own UID and all your EPFL groups,
# so the same script works unchanged for every teammate.

set -euo pipefail

USER_NAME="$(id -un)"
PROJECT="${RCP_PROJECT:-lib-$USER_NAME}"
IMAGE="${RCP_IMAGE:-pytorch/pytorch:2.5.1-cuda12.4-cudnn9-runtime}"
TRAIN_IMAGE="${RCP_TRAIN_IMAGE:-registry.rcp.epfl.ch/ml-lmc-cs433/lmc:v1}"
SCRATCH_PVC="${RCP_SCRATCH_PVC:-lib-scratch}"
HOME_PVC="${RCP_HOME_PVC:-home}"
POD_HOME="/home/$USER_NAME"
WORKDIR="/scratch/$USER_NAME"
LMC_SCRATCH_POD="${RCP_LMC_SCRATCH:-/scratch/anstojan}"
WAIT_SECONDS=600

# The repository as the pod sees it: the jumphost's /mnt/lib/scratch is the pod's /scratch
REPO_HOST="$(cd "$(dirname "$0")/.." && pwd)"
case "$REPO_HOST" in
  /mnt/lib/scratch/*) DEFAULT_POD_REPO="/scratch/${REPO_HOST#/mnt/lib/scratch/}" ;;
  /scratch/*)         DEFAULT_POD_REPO="$REPO_HOST" ;;
  *)                  DEFAULT_POD_REPO="$WORKDIR/ML-Second-Project" ;;
esac
POD_REPO="${RCP_POD_REPO:-$DEFAULT_POD_REPO}"

GPUS=1
CPUS=""
MEMORY=""
SUFFIX=""
DETACH=0
PREEMPTIBLE=0
POOL=""
IMAGE_GIVEN=0
SCRIPT_FILE=""
ENVS=()
RUN_CMD=()

die()   { echo "dev_pod: $*" >&2; exit 1; }
SELF="bash $0"   # how this script was called, for the hints it prints
usage() { sed -n '2,/^$/ s/^# \{0,1\}//p' "$0"; }

# --- Parse arguments -------------------------------------------------------------
CMD="${1:-}"
if [[ -z "$CMD" ]]; then usage; exit 1; fi
if [[ "$CMD" =~ ^(help|-h|--help)$ ]]; then usage; exit 0; fi
shift
while [[ $# -gt 0 ]]; do
  case "$1" in
    --gpu)     GPUS="${2:?--gpu needs a number}"; shift 2 ;;
    --image)   IMAGE="${2:?--image needs a value}"; IMAGE_GIVEN=1; shift 2 ;;
    --pool)    POOL="${2:?--pool needs a node pool, e.g. default, a100-40g, v100, h100}"; shift 2 ;;
    --env)     [[ "${2:-}" == *=* ]] || die "--env needs KEY=VALUE"; ENVS+=("$2"); shift 2 ;;
    --script)  SCRIPT_FILE="${2:?--script needs a file of the repository}"; shift 2 ;;
    --)        shift; RUN_CMD=("$@"); break ;;
    --cpu)     CPUS="${2:?--cpu needs a number}"; shift 2 ;;
    --memory)  MEMORY="${2:?--memory needs a value, e.g. 32G}"; shift 2 ;;
    --name)    SUFFIX="${2:?--name needs a value}"; shift 2 ;;
    --detach)  DETACH=1; shift ;;
    --preemptible) PREEMPTIBLE=1; shift ;;
    -h|--help) usage; exit 0 ;;
    *)         die "unknown option '$1' (see $SELF --help)" ;;
  esac
done

[[ "$GPUS" =~ ^[0-9]+(\.[0-9]+)?$ ]] || die "--gpu must be a number, got '$GPUS'"
command -v runai >/dev/null 2>&1 || die "runai not found. Run this on the RCP jumphost (ssh rcp)."

if [[ "$POOL" == *b300* ]]; then
  echo "dev_pod: warning: the b300 pool's Blackwell GPUs need CUDA >= 12.8 / PyTorch >= 2.7; our image has 2.5.1" >&2
fi

# Pod name: lowercase letters, digits and dashes only (Kubernetes rule)
job_name() {   # job_name PREFIX -> PREFIX-<you>[-<name>]
  local name="$1-$USER_NAME"
  if [[ -n "$SUFFIX" ]]; then name="$name-$SUFFIX"; fi
  printf '%s' "$name" | tr '[:upper:]' '[:lower:]' | tr -c 'a-z0-9-' '-' | cut -c1-50 | sed 's/^-*//; s/-*$//'
}
JOB="$(job_name dev)"
NAME_HINT="${SUFFIX:+ --name $SUFFIX}"

# --- Helpers ---------------------------------------------------------------------
job_exists() { runai describe job "$JOB" -p "$PROJECT" >/dev/null 2>&1; }

# train acts on train-<you>[-<name>]; status / stop / logs on the dev pod of that name, else on the training job
if [[ "$CMD" == "train" ]]; then
  JOB="$(job_name train)"
elif [[ "$CMD" =~ ^(status|stop|logs)$ ]] && ! job_exists; then
  TRAIN_JOB="$(job_name train)"
  if runai describe job "$TRAIN_JOB" -p "$PROJECT" >/dev/null 2>&1; then JOB="$TRAIN_JOB"; fi
fi

job_status() {
  runai describe job "$JOB" -p "$PROJECT" 2>/dev/null | awk -F': *' '/^Status:/ && !seen { print $2; seen = 1 }'   # no early exit: SIGPIPE + pipefail
}

SUBMIT_HELP=""
supports_flag() {   # does this runai version know a given submit flag?
  if [[ -z "$SUBMIT_HELP" ]]; then
    SUBMIT_HELP="$(runai submit --help 2>&1 || true)"
  fi
  grep -q -- "$1" <<<"$SUBMIT_HELP"
}

add_resources() {   # add_resources ARRAY_NAME: GPUs, CPUs, memory, node pools and --env to a submit command
  local -n into="$1"
  if [[ "$GPUS" != "0" ]]; then into+=(--gpu "$GPUS"); fi
  if [[ -n "$CPUS" ]];     then into+=(--cpu "$CPUS"); fi
  if [[ -n "$MEMORY" ]];   then into+=(--memory "$MEMORY"); fi
  if [[ -n "$POOL" ]]; then
    supports_flag --node-pools || die "this runai has no --node-pools: leave out --pool"
    into+=(--node-pools "$POOL")
  fi
  local e
  for e in "${ENVS[@]}"; do into+=(-e "$e"); done
}

add_shm() {   # add_shm ARRAY_NAME: a large /dev/shm for the DataLoader workers, if this runai can
  local -n into="$1"
  if supports_flag --large-shm; then
    into+=(--large-shm)
  else
    echo "    note: this runai has no --large-shm; use num_workers=0 if DataLoader crashes"
  fi
}

wait_running() {
  local start=$SECONDS last="" st
  echo "==> Waiting for $JOB to start (Ctrl+C stops waiting; the pod stays queued)"
  while true; do
    st="$(job_status || true)"
    if [[ "$st" != "$last" ]]; then
      echo "    status: ${st:-unknown}"
      last="$st"
    fi
    case "$st" in
      Running) return 0 ;;
      Failed|Error|Succeeded|Completed|Deleted)
        echo "!! $JOB ended up '$st'. Details:" >&2
        runai describe job "$JOB" -p "$PROJECT" >&2 || true
        echo "   Read the Events above, then clean up with '$SELF stop$NAME_HINT'." >&2
        exit 1 ;;
    esac
    if (( SECONDS - start > WAIT_SECONDS )); then
      echo "!! $JOB still isn't running after $((WAIT_SECONDS / 60)) min (status: ${st:-unknown})." >&2
      echo "   The cluster may be busy: check '$SELF status$NAME_HINT', or 'stop' to give up." >&2
      exit 1
    fi
    sleep 5
  done
}

# --- Commands --------------------------------------------------------------------
cmd_start() {
  if job_exists; then
    local st
    st="$(job_status || true)"
    echo "==> $JOB already exists (status: ${st:-unknown})."
    echo "    Enter it with '$SELF shell$NAME_HINT', or '$SELF stop$NAME_HINT' first."
    exit 0
  fi

  local args=(submit -p "$PROJECT" --name "$JOB" --image "$IMAGE" --interactive
              --run-as-user
              --pvc "$SCRATCH_PVC:/scratch" --pvc "$HOME_PVC:$POD_HOME"
              -e "HOME=$POD_HOME")
  add_resources args
  if [[ $PREEMPTIBLE -eq 1 ]]; then
    supports_flag --preemptible || die "this runai has no --preemptible: ask for at most your quota of GPUs"
    args+=(--preemptible)
  fi
  add_shm args            # PyTorch DataLoader workers need more than the default /dev/shm
  args+=(-- sleep infinity)

  echo "==> Submitting $JOB to $PROJECT (gpu=$GPUS${POOL:+, pool=$POOL}, image=$IMAGE)"
  runai "${args[@]}"
  wait_running

  echo "==> $JOB is running."
  echo "    Interactive pods have a time limit (12h on lib projects)."
  echo "    Files in /scratch and \$HOME survive; anything else inside the pod does not."
  if [[ $DETACH -eq 0 ]]; then
    cmd_shell
  else
    echo "    Enter it with: $SELF shell$NAME_HINT"
  fi
}

cmd_shell() {
  job_exists || die "no pod named $JOB in $PROJECT. Start one with '$SELF start$NAME_HINT'."
  local st
  st="$(job_status || true)"
  [[ "$st" == "Running" ]] || die "$JOB is '${st:-unknown}', not Running. Check '$SELF status$NAME_HINT'."
  echo "==> Entering $JOB ('exit' leaves the shell; the pod keeps running until you stop it)"
  runai exec "$JOB" -p "$PROJECT" -it -- bash -c "cd '$WORKDIR' 2>/dev/null || cd \"\$HOME\"; exec bash"
}

cmd_status() {
  if ! job_exists; then
    echo "==> No pod named $JOB in $PROJECT."
    exit 0
  fi
  runai describe job "$JOB" -p "$PROJECT" | awk '
    /^(Name|Status|Duration|GPUs|Allocated GPUs|Allocated GPUs memory):/ { print; next }
    /^Pods:/        { pods = 1; print; next }
    pods && /^Events:/ { exit }
    pods && NF      { print }'
}

cmd_stop() {
  if ! job_exists; then
    echo "==> No pod named $JOB in $PROJECT, nothing to stop."
    exit 0
  fi
  echo "==> Deleting $JOB (files in /scratch and \$HOME are kept)"
  runai delete job "$JOB" -p "$PROJECT"
}

cmd_train() {
  if job_exists; then
    echo "==> $JOB already exists (status: $(job_status || echo unknown))."
    echo "    Follow it with '$SELF logs$NAME_HINT', remove it with '$SELF stop$NAME_HINT', or pick another --name."
    exit 0
  fi
  local run
  if [[ -n "$SCRIPT_FILE" ]]; then
    [[ ${#RUN_CMD[@]} -eq 0 ]] || die "give either --script FILE or a command after --, not both"
    [[ "$SCRIPT_FILE" != /* ]] || die "--script: a path relative to the repository, e.g. cv_lmc1.sh"
    [[ -f "$REPO_HOST/$SCRIPT_FILE" ]] || die "--script: no $SCRIPT_FILE in $REPO_HOST"
    run="bash $(printf '%q' "$SCRIPT_FILE")"
  elif [[ ${#RUN_CMD[@]} -gt 0 ]]; then
    run="$(printf '%q ' "${RUN_CMD[@]}")"
  else
    die "train needs a command after --, or --script FILE (see $SELF --help)"
  fi
  [[ $IMAGE_GIVEN -eq 1 ]] || IMAGE="$TRAIN_IMAGE"
  [[ "$POD_REPO" != *[[:space:]]* ]] || die "the repository path in the pod has a space: $POD_REPO"
  # The job's steps go into a script on scratch, which the pod sees too, and the job runs just `bash <it>`:
  # runai re-splits the command it is given on spaces, so a `bash -c "<line with quotes>"` breaks.
  local log="runs/jobs/$JOB.log" runner="runs/jobs/$JOB.sh"
  mkdir -p "$REPO_HOST/runs/jobs" || die "can't write $REPO_HOST/runs/jobs"
  cat > "$REPO_HOST/$runner" <<EOF
#!/usr/bin/env bash
# written by dev_pod_rcp.sh train for the training job $JOB ($(date '+%F %T')); run inside the pod
set -o pipefail
cd $(printf '%q' "$POD_REPO") || exit 1
mkdir -p runs/jobs
# The repository's .env holds the server's paths (/mnt/lib/scratch/...), which the pod has at /scratch: load it
# here with those paths rewritten (variables of the environment win over .env in the code, so this is what runs)
if [[ "\${LMC_ENV_FILE:-.env}" == ".env" && -f .env ]]; then
  set -a; source ./.env; set +a
  for v in \$(compgen -v LMC); do export "\$v=\${!v//\/mnt\/lib\/scratch\//\/scratch\/}"; done
fi
echo "== \$(date '+%F %T') $JOB on \$(hostname)" >> $log
{ $run ; } 2>&1 | tee -a $log
EOF

  local args=(submit -p "$PROJECT" --name "$JOB" --image "$IMAGE" --run-as-user
              --pvc "$SCRATCH_PVC:/scratch" --pvc "$HOME_PVC:$POD_HOME"
              -e "HOME=$POD_HOME" -e "PYTHONPATH=$POD_REPO/src" -e "LMC_SCRATCH=$LMC_SCRATCH_POD"
              -e "PYTHONUNBUFFERED=1")
  add_resources args
  [[ $PREEMPTIBLE -eq 0 ]] || echo "    note: --preemptible is for interactive pods; training jobs may go over the quota anyway"
  add_shm args
  if supports_flag --backoff-limit; then
    args+=(--backoff-limit 1)   # a failing command is retried once, not six times in a row
  fi
  args+=(-- bash "$POD_REPO/$runner")

  echo "==> Submitting training job $JOB to $PROJECT (gpu=$GPUS${POOL:+, pool=$POOL}, image=$IMAGE)"
  echo "    runs: $run"
  echo "    in:   $POD_REPO (PYTHONPATH=$POD_REPO/src, LMC_SCRATCH=$LMC_SCRATCH_POD), via $runner"
  runai "${args[@]}"
  echo "==> Submitted. It waits in the queue until a GPU is free, then runs until the command ends."
  echo "    follow: $SELF logs$NAME_HINT   (also in $POD_REPO/$log)"
  echo "    state:  $SELF status$NAME_HINT   remove (also when finished): $SELF stop$NAME_HINT"
}

cmd_logs() {
  local saved="$REPO_HOST/runs/jobs/$JOB.log" st
  if ! job_exists; then                           # only training jobs save their output
    saved="$REPO_HOST/runs/jobs/$(job_name train).log"
    [[ -f "$saved" ]] || die "no pod or training job named $(job_name dev) / $(job_name train) in $PROJECT"
    echo "==> $(job_name train) is gone; its saved output ($saved), last 40 lines:"
    tail -n 40 "$saved"
    return
  fi
  st="$(job_status || true)"
  if [[ "$st" != "Running" ]]; then
    echo "==> $JOB is ${st:-unknown}, not running: nothing to follow."
    if [[ -f "$saved" ]]; then
      echo "    its saved output ($saved), last 40 lines:"
      tail -n 40 "$saved"
    fi
    echo "    the pods' errors: runai describe job $JOB -p $PROJECT   (Events at the end)"
    return
  fi
  echo "==> Output of $JOB (Ctrl+C stops following; the job keeps running)"
  runai logs "$JOB" -p "$PROJECT" -f
}

cmd_list() {
  runai list jobs -p "$PROJECT" 2>/dev/null || runai list -p "$PROJECT"
}

case "$CMD" in
  start)          cmd_start ;;
  shell)          cmd_shell ;;
  status)         cmd_status ;;
  stop)           cmd_stop ;;
  list)           cmd_list ;;
  train)          cmd_train ;;
  logs)           cmd_logs ;;
  help|-h|--help) usage ;;
  *)              die "unknown command '$CMD'. Use: start | shell | status | stop | list | train | logs" ;;
esac