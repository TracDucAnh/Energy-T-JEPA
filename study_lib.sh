# study_lib.sh
# ─────────────────────────────────────────────────────────────────────────────
# Shared machinery of run_scale.sh and run_ablation.sh: settings, the GPU work queue, data
# preparation and the train → analyze flow. A study script sets ARMS (default list), defines
# arm_overrides <arm> and analyze, optionally before_training, sources this file, then calls
# run_study. Every variable below can be overridden from the environment.
# ─────────────────────────────────────────────────────────────────────────────

# ── pretraining budget: shared by EVERY arm ──
NUM_TRAIN_SENTENCES=${NUM_TRAIN_SENTENCES:-1000000}   # C4 sentences used for pretraining
EPOCHS=${EPOCHS:-50}
BATCH_SIZE=${BATCH_SIZE:-1024}                         # effective batch; micro-batches via grad accumulation
GRAD_ACCUM=${GRAD_ACCUM:-auto}                         # or a fixed integer
EVAL_EVERY=${EVAL_EVERY:-10}                           # benchmark every N epochs (and at epoch 0)

# folders are named after the corpus size: 1000000 → 1M, 10000000 → 10M, 500000 → 500k
scale_tag() {
  local n=$1
  if (( n % 1000000 == 0 )); then echo "$((n / 1000000))M"
  elif (( n % 1000 == 0 )); then echo "$((n / 1000))k"
  else echo "$n"; fi
}
SCALE=$(scale_tag "$NUM_TRAIN_SENTENCES")
CKPT_DIR=${CKPT_DIR:-${RUN_DIR:-runs/${STUDY}_$SCALE}}    # checkpoints + per-arm training state (large, gitignored)
RESULTS_DIR=${RESULTS_DIR:-results/${STUDY}_$SCALE}       # everything to read: tables, figures, report, logs (small)
DATA_DIR=${DATA_DIR:-data/c4_sentences_$SCALE}
CACHE_DIR=${CACHE_DIR:-data/downstream_cache}
GPUS=${GPUS:-0}
NUM_NODES=${NUM_NODES:-1}
NODE_RANK=${NODE_RANK:-0}
ANALYZE_ONLY=${ANALYZE_ONLY:-0}
EXTRA=${EXTRA:-}
PYTHON=${PYTHON:-python}
HOST=$(hostname)

read -ra ARMS <<< "${ARMS:-$DEFAULT_ARMS}"
COMMON="data.data_dir=$DATA_DIR eval.cache_dir=$CACHE_DIR optim.epochs=$EPOCHS optim.batch_size=$BATCH_SIZE \
optim.grad_accum=$GRAD_ACCUM eval.every_epochs=$EVAL_EVERY eval.at_start=true model.context=with_mask_tokens"

log() { echo "$(date '+%F %T') [$HOST] $*"; }

arm_done() {
  local f="$CKPT_DIR/$1/logs/downstream.jsonl"
  [ -f "$f" ] && grep -q "\"epoch\": $EPOCHS[,}]" "$f"
}

# ── claims: an arm is owned by whoever creates $CKPT_DIR/.claims/<arm> (mkdir is atomic) ──
CLAIMS="$CKPT_DIR/.claims"

claim() {
  local dir="$CLAIMS/$1"
  if mkdir "$dir" 2>/dev/null; then
    echo "$HOST $WORKER_PID" > "$dir/owner"
    return 0
  fi
  # a claim left by a dead process on THIS machine is stale: take it over
  local owner_host owner_pid
  read -r owner_host owner_pid < "$dir/owner" 2>/dev/null || return 1
  if [ "$owner_host" = "$HOST" ] && ! kill -0 "$owner_pid" 2>/dev/null; then
    rm -rf "$dir"
    claim "$1"
    return $?
  fi
  return 1
}

release() { rm -rf "$CLAIMS/$1"; }

# arms this machine may take: all of them with a shared $CKPT_DIR, or a static shard otherwise
my_arms() {
  for i in "${!ARMS[@]}"; do
    if (( i % NUM_NODES == NODE_RANK )); then echo "${ARMS[$i]}"; fi
  done
}

# one worker per GPU: walk the arm list, train every arm that is neither done nor claimed
worker() {
  local gpu=$1 arm current="" failed=0
  WORKER_PID=${BASHPID:-$(exec sh -c 'echo $PPID')}   # this worker's own PID (bash 3 has no BASHPID)
  trap '[ -n "$current" ] && release "$current"' EXIT
  for arm in $(my_arms); do
    arm_done "$arm" && continue
    claim "$arm" || continue
    current=$arm
    mkdir -p "$CKPT_DIR/$arm"
    log "[$arm] GPU $gpu: training (log $CKPT_DIR/$arm/train.log)"
    # shellcheck disable=SC2046  # word splitting of the override lists is intended
    if CUDA_VISIBLE_DEVICES=$gpu $PYTHON pretrain.py --setting ema \
         --out_dir "$CKPT_DIR/$arm" --resume \
         --set $COMMON $(arm_overrides "$arm") $EXTRA >> "$CKPT_DIR/$arm/train.log" 2>&1; then
      log "[$arm] GPU $gpu: done"
    else
      log "[$arm] GPU $gpu: FAILED (see $CKPT_DIR/$arm/train.log)"
      failed=1
    fi
    release "$arm"
    current=""
  done
  return $failed
}

# wait-or-build: with a shared filesystem only one machine builds, the others wait for `ready`
build_once() {
  local lock=$1 ready=$2; shift 2
  [ -e "$ready" ] && return 0
  mkdir -p "$(dirname "$lock")"
  if mkdir "$lock" 2>/dev/null; then
    "$@" || { rm -rf "$lock"; return 1; }
    rm -rf "$lock"
  else
    log "waiting for another machine to build $ready"
    while [ ! -e "$ready" ]; do sleep 30; done
  fi
}

prepare_corpus() {
  log "preparing a $NUM_TRAIN_SENTENCES-sentence corpus in $DATA_DIR"
  $PYTHON prepare_data.py --out_dir "$DATA_DIR" --num_train "$NUM_TRAIN_SENTENCES"
}

prepare_probe() {   # centroid-degeneracy probe set (needs the oracle MLM once)
  CUDA_VISIBLE_DEVICES=${GPUS%%,*} $PYTHON centroid.py build --data_dir "$DATA_DIR"
}

prepare_cache() {
  $PYTHON - "$CACHE_DIR" <<'EOF'
import sys, yaml
from pathlib import Path
from transformers import BertTokenizerFast
from downstream import load_task
cfg = yaml.safe_load(open("configs/default.yaml"))
tok = BertTokenizerFast.from_pretrained(cfg["data"]["tokenizer"])
for t in cfg["eval"]["tasks"]:
    load_task(t, tok, cfg["eval"]["max_length"], sys.argv[1], cfg["eval"])
(Path(sys.argv[1]) / "READY").touch()
print("downstream cache ready:", sys.argv[1])
EOF
}

# per-arm logs + resolved config into $RESULTS_DIR/logs, and the budget into run_info.txt
save_logs_and_info() {
  local arm f
  for arm in "${ARMS[@]}"; do
    mkdir -p "$RESULTS_DIR/logs/$arm"
    for f in "$CKPT_DIR/$arm"/logs/*.jsonl "$CKPT_DIR/$arm/train.log" "$CKPT_DIR/$arm/config.yaml"; do
      [ -f "$f" ] && cp "$f" "$RESULTS_DIR/logs/$arm/"
    done
  done
  {
    echo "study:               $STUDY"
    echo "finished:            $(date '+%F %T') on $HOST"
    echo "git commit:          $(git rev-parse --short HEAD 2>/dev/null || echo n/a)$(git diff --quiet 2>/dev/null || echo ' (+ uncommitted changes)')"
    echo "arms:                ${ARMS[*]}"
    echo "NUM_TRAIN_SENTENCES: $NUM_TRAIN_SENTENCES ($SCALE)"
    echo "EPOCHS:              $EPOCHS"
    echo "BATCH_SIZE:          $BATCH_SIZE (grad accum: $GRAD_ACCUM)"
    echo "EVAL_EVERY:          $EVAL_EVERY"
    echo "EXTRA:               ${EXTRA:-none}"
    echo "checkpoints:         $CKPT_DIR"
  } > "$RESULTS_DIR/run_info.txt"
}

before_training() { :; }   # hook, redefined by a study after sourcing this file if needed

run_study() {
  local script=$1 gpu pid failed=0 arm
  if [ "$ANALYZE_ONLY" = 1 ]; then
    analyze
    return 0
  fi

  # ── 0. data (once, before any arm starts) ──
  build_once "$DATA_DIR.lock" "$DATA_DIR/meta.json" prepare_corpus
  build_once "$CACHE_DIR.lock" "$CACHE_DIR/READY" prepare_cache
  build_once "$DATA_DIR.probe.lock" "$DATA_DIR/centroid_probe_n1024_m8.pt" prepare_probe
  mkdir -p "$CLAIMS"
  before_training

  # ── 1. train: one worker per GPU on this machine ──
  IFS=, read -ra GPU_LIST <<< "$GPUS"
  log "arms for this machine: $(my_arms | tr '\n' ' ')| GPUs: ${GPU_LIST[*]}"
  local pids=()
  for gpu in "${GPU_LIST[@]}"; do
    worker "$gpu" &
    pids+=($!)
    sleep 2          # stagger the first claims
  done
  for pid in "${pids[@]}"; do
    wait "$pid" || failed=1
  done
  if (( failed )); then
    log "at least one arm failed: re-run this script to resume it" >&2
    return 1
  fi

  # ── 2. analysis: only once every arm of the study is finished, by one machine ──
  for arm in "${ARMS[@]}"; do
    if ! arm_done "$arm"; then
      log "this machine is done; waiting for other arms ($arm not finished)."
      log "when all are finished (copy $CKPT_DIR/<arm>/ here if machines do not share storage): ANALYZE_ONLY=1 bash $script"
      return 0
    fi
  done
  if mkdir "$CLAIMS/_analysis" 2>/dev/null; then
    analyze
    rm -rf "$CLAIMS/_analysis"
  else
    log "another machine is running the analysis"
  fi
}
