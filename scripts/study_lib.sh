# study_lib.sh
# ─────────────────────────────────────────────────────────────────────────────
# Shared machinery of run_scale.sh and run_ablation.sh: settings, the GPU work queue, data
# preparation and the train → analyze flow. A study script sets ARMS (default list), defines
# arm_overrides <arm> and analyze, optionally before_training, sources this file, then calls
# run_study. Every variable below can be overridden from the environment.
# ─────────────────────────────────────────────────────────────────────────────

# ── pretraining budget: shared by EVERY arm ──
NUM_TRAIN_SENTENCES=${NUM_TRAIN_SENTENCES:-10000000} # C4 sentences used for pretraining (default 10M)
EPOCHS=${EPOCHS:-30}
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
export PYTHONPATH="$PWD/src${PYTHONPATH:+:$PYTHONPATH}"   # the modules (src/), also for inline python
# CPU threads per training process. PyTorch/OpenMP default to one thread per core (128 on a big
# node), and those threads busy-wait: 4 arms then saturate the machine although training runs on the
# GPU. The data-loader workers are separate processes (data.num_workers) and are not affected.
CPU_THREADS=${CPU_THREADS:-4}
export OMP_NUM_THREADS=$CPU_THREADS MKL_NUM_THREADS=$CPU_THREADS OPENBLAS_NUM_THREADS=$CPU_THREADS
# growable allocator segments: less fragmentation, so the memory the grad-accum probe measured stays usable
export PYTORCH_CUDA_ALLOC_CONF=${PYTORCH_CUDA_ALLOC_CONF:-expandable_segments:True}
HOST=$(hostname)

read -ra ARMS <<< "${ARMS:-$DEFAULT_ARMS}"
COMMON="data.data_dir=$DATA_DIR eval.cache_dir=$CACHE_DIR optim.epochs=$EPOCHS optim.batch_size=$BATCH_SIZE \
optim.grad_accum=$GRAD_ACCUM eval.every_epochs=$EVAL_EVERY eval.at_start=true model.context=with_mask_tokens"

log() { echo "$(date '+%F %T') [$HOST] $*"; }

# finished <arm dir>: evaluated at the last epoch, or stopped at a divergence (logging.stop_on_divergence, divergence.py)
finished() {
  { [ -f "$1/logs/downstream.jsonl" ] && grep -q "\"epoch\": $EPOCHS[,}]" "$1/logs/downstream.jsonl"; } ||
    { [ -f "$1/divergence.json" ] && grep -q '"stopped": true' "$1/divergence.json"; }
}

arm_done() { finished "$CKPT_DIR/$1"; }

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
    if [ -f "$CKPT_DIR/$arm/config.yaml" ] && ! config_matches "$CKPT_DIR/$arm/config.yaml" "$arm"; then
      log "[$arm] SKIPPED: $CKPT_DIR/$arm was trained with another config (e.g. an older recipe)."
      log "[$arm] move it away to retrain:  mv $CKPT_DIR/$arm $CKPT_DIR/${arm}_old; rm -f $CKPT_DIR/units_ep*_$arm.pt"
      failed=1
      continue
    fi
    arm_done "$arm" && continue
    claim "$arm" || continue
    current=$arm
    mkdir -p "$CKPT_DIR/$arm"
    log "[$arm] GPU $gpu: training (log $CKPT_DIR/$arm/train.log)"
    # shellcheck disable=SC2046  # word splitting of the override lists is intended
    if CUDA_VISIBLE_DEVICES=$gpu $PYTHON src/pretrain.py --setting ema \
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
  $PYTHON src/prepare_data.py --out_dir "$DATA_DIR" --num_train "$NUM_TRAIN_SENTENCES"
}

prepare_probe() {   # centroid-degeneracy probe set (needs the oracle MLM once)
  CUDA_VISIBLE_DEVICES=${GPUS%%,*} $PYTHON src/centroid.py build --data_dir "$DATA_DIR"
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

ES="loss.objective=energy loss.beta=1.0 loss.num_samples=4"

# the arms of the scale study (also the building blocks of the other studies)
scale_arm_overrides() {
  case $1 in
    energy_topk) echo "$ES model.target=data2vec model.target_top_k=8" ;;
    energy_last) echo "$ES model.target=last_layer" ;;
    mse_topk)    echo "loss.objective=mse model.target=data2vec model.target_top_k=8" ;;
    mse_last)    echo "loss.objective=mse model.target=last_layer" ;;
    naive_tjepa) echo "loss.objective=mse model.target=last_layer model.context=visible_only" ;;
    d2v)         echo "model.predictor=linear loss.objective=smooth_l1 loss.smooth_l1_beta=4.0 \
model.target=data2vec_ffn model.target_top_k=10 data.masking=bert data.mask_ratio=0.15 \
ema.start=0.999 ema.end=0.9999 ema.ramp_frac=0.1" ;;
    bert_mlm)    echo "model.family=bert_mlm data.masking=bert data.mask_ratio=0.15" ;;
    spanbert)    echo "model.family=spanbert data.masking=spanbert data.mask_ratio=0.15" ;;
    electra)     echo "model.family=electra data.masking=electra data.mask_ratio=0.15" ;;
    # BootBERT collapses with the shared AdamW recipe (latent loss 0 and rank-1 states by step ~4k,
    # MLM stuck at unigram accuracy), so it runs its original optimizer (ltgoslo/boot-bert train.py:
    # LAMB lr 5e-3 → 10% cosine, warmup 1.6%, weight decay 0.02 → 0.2 cosine, none on embeddings,
    # clip 2.0); data, epochs and effective batch stay shared
    bootbert)    echo "model.family=bootbert data.masking=bootbert data.mask_ratio=0.15 \
ema.start=0.996 ema.end=1.0 ema.ramp_frac=1.0 optim.name=lamb optim.lr=0.005 optim.min_lr=0.0005 \
optim.eps=0.000001 optim.warmup_frac=0.016 optim.weight_decay=0.02 optim.weight_decay_end=0.2 \
optim.no_decay_embeddings=true optim.grad_clip=2.0" ;;
    vicreg)      echo "model.family=vicreg data.masking=two_views data.mask_ratio=0.15 \
data.mask_ratio_max=0.20 data.max_span_length=5" ;;
    barlow_twins) echo "model.family=barlow_twins data.masking=two_views data.mask_ratio=0.15 \
data.mask_ratio_max=0.20 data.max_span_length=5" ;;
    *) echo "unknown arm $1" >&2; return 1 ;;
  esac
}

# config_matches <config.yaml> <arm>: 0 if that config is the one this study would train <arm> with
# (model, loss, data, optimizer, EMA, seed; paths, memory-only, logging and evaluation settings
# aside; keys added to default.yaml after the run was made are ignored); otherwise prints the
# differing keys and returns 1
config_matches() {
  # shellcheck disable=SC2046  # word splitting of the override lists is intended
  $PYTHON - "$1" $COMMON $(arm_overrides "$2") $EXTRA <<'EOF'
import sys, yaml
from pretrain import load_config
src = yaml.safe_load(open(sys.argv[1]))
want = load_config("configs/default.yaml", "ema", sys.argv[2:])
IGNORE = {"data.data_dir", "data.num_workers", "optim.grad_accum", "optim.memory_headroom"}   # paths, memory-only

def flat(d, pre=""):
    for k, v in d.items():
        if isinstance(v, dict):
            yield from flat(v, f"{pre}{k}.")
        else:
            yield f"{pre}{k}", v

w, s = dict(flat(want)), dict(flat(src))
keys = [k for k in w if k in s and k.split(".")[0] in ("model", "loss", "data", "optim", "ema", "seed")
        and k not in IGNORE]
bad = {k: (s[k], w[k]) for k in keys if s[k] != w[k]}
if src["data"]["data_dir"].rstrip("/").split("/")[-1] != want["data"]["data_dir"].rstrip("/").split("/")[-1]:
    bad["data.data_dir"] = (src["data"]["data_dir"], want["data"]["data_dir"])
if bad:
    print("  config differs (found, wanted):", bad)
    sys.exit(1)
EOF
}

# import_arm <source run dir> <source arm> <arm here>: reuse a finished arm of another study (checkpoints, logs, centroid units, paired-test
# predictions) only when it was trained with exactly the config this study would use for it;
# otherwise the arm is trained here
import_arm() {
  local srcdir=$1; shift
  local src=$srcdir/$1 dst=$CKPT_DIR/$2 f
  arm_done "$2" && return 0
  if ! finished "$src"; then
    log "[$2] no finished $src: it will be trained here"
    return 0
  fi
  if ! config_matches "$src/config.yaml" "$2"; then
    log "[$2] $src was trained with another config: it will be trained here"
    return 0
  fi
  mkdir -p "$dst/logs"
  for f in "$src"/logs/*.jsonl "$src"/config.yaml "$src"/train.log "$src"/divergence.json "$src"/backbone_ep*.pt "$src"/centroid_ep*.pt; do
    [ -f "$f" ] || continue
    case $f in */logs/*) ln -f "$f" "$dst/logs/" 2>/dev/null || cp -p "$f" "$dst/logs/" ;;
                      *) ln -f "$f" "$dst/" 2>/dev/null || cp -p "$f" "$dst/" ;; esac
  done
  for f in "$srcdir"/units_ep*_"$1".pt; do   # paired-test predictions (5 head seeds), if computed
    [ -f "$f" ] && { ln -f "$f" "$CKPT_DIR/$(basename "${f%_"$1".pt}")_$2.pt" 2>/dev/null || cp -p "$f" "$CKPT_DIR/$(basename "${f%_"$1".pt}")_$2.pt"; }
  done
  echo "imported from $src on $(date '+%F %T')" > "$dst/IMPORTED"
  log "[$2] imported from $src"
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
