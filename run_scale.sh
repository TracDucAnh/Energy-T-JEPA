#!/usr/bin/env bash
# run_scale.sh
# ─────────────────────────────────────────────────────────────────────────────
# Scale study (see SCALE.md). Every arm: BERT-base backbone, the SAME
# NUM_TRAIN_SENTENCES C4 sentences, EPOCHS epochs, effective batch BATCH_SIZE (gradient
# accumulation chosen automatically if a full batch does not fit), the same optimizer and
# schedule, seed 0, and the benchmark (POS, NER, GLUE, SQuAD) every EVAL_EVERY epochs.
#
#   baselines
#     bert_mlm     BERT masked language modelling (15%, 80/10/10)
#     infonce      contrastive InfoNCE on raw text (unsupervised SimCSE), BERT encoder
#     d2v          data2vec (linear head, Smooth L1, top-10 FFN targets, BERT masking, EMA 0.999→0.9999)
#     mse_last     naive T-JEPA, MSE, last-layer targets (I-JEPA-style target)  ← centroid degeneracy
#   main model
#     energy_topk  Energy T-JEPA: energy score β = 1, K = 4 samples, top-8 layer-normed targets
#   controls
#     mse_topk     T-JEPA, MSE, top-8 layer-normed targets (data2vec-style): stable, still a centroid
#     energy_last  Energy T-JEPA with last-layer (layer-normed) targets
# All T-JEPA arms share the architecture: encoder reads [MASK], transformer predictor, EMA teacher.
#
# One command does everything: data → training of every arm → point clouds → downstream
# tables → report. Two separate folders:
#   $CKPT_DIR    runs/scale_<N>      checkpoints, training state, per-arm logs  (large)
#   $RESULTS_DIR results/scale_<N>   fig_points_{tokens,sentences}.png, downstream_tables.md,
#                                    report.md + its figures, logs/<arm>/, run_info.txt
#
# Parallelism: every GPU runs a worker that takes the next free arm from a shared queue
# (claims are atomic directories in $CKPT_DIR/.claims), so arms are load-balanced over GPUs.
#   bash run_scale.sh                            # 1 machine, GPU 0
#   GPUS=0,1,2,3 bash run_scale.sh               # 1 machine, 4 GPUs
#   # several machines sharing $CKPT_DIR (NFS…): run the same command on each machine
#   # several machines WITHOUT a shared filesystem: split the arms statically
#   NUM_NODES=2 NODE_RANK=0 GPUS=0,1,2,3 bash run_scale.sh   # machine A
#   NUM_NODES=2 NODE_RANK=1 GPUS=0,1,2,3 bash run_scale.sh   # machine B
#   # …then copy every runs/scale_<N>/<arm>/ to one machine: ANALYZE_ONLY=1 bash run_scale.sh
#
#   NUM_TRAIN_SENTENCES=10000000 bash run_scale.sh  # 10M sentences, same for all arms → runs/scale_10M, results/scale_10M
#   ARMS="energy_topk mse_topk" bash run_scale.sh   # only some arms
#   CKPT_DIR=/scratch/ckpt RESULTS_DIR=results/run1 bash run_scale.sh   # other folders
# ─────────────────────────────────────────────────────────────────────────────
set -euo pipefail
cd "$(dirname "$0")"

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
CKPT_DIR=${CKPT_DIR:-${RUN_DIR:-runs/scale_$SCALE}}       # checkpoints + per-arm training state (large, gitignored)
RESULTS_DIR=${RESULTS_DIR:-results/scale_$SCALE}          # everything to read: tables, figures, report, logs (small)
DATA_DIR=${DATA_DIR:-data/c4_sentences_$SCALE}
CACHE_DIR=${CACHE_DIR:-data/downstream_cache}
GPUS=${GPUS:-0}
NUM_NODES=${NUM_NODES:-1}
NODE_RANK=${NODE_RANK:-0}
ANALYZE_ONLY=${ANALYZE_ONLY:-0}
EXTRA=${EXTRA:-}
PYTHON=${PYTHON:-python}
HOST=$(hostname)

# longest arms first (energy score: K = 4 predictor passes; InfoNCE: two encoder passes)
read -ra ARMS <<< "${ARMS:-energy_topk energy_last infonce bert_mlm mse_topk mse_last d2v}"
COMMON="data.data_dir=$DATA_DIR eval.cache_dir=$CACHE_DIR optim.epochs=$EPOCHS optim.batch_size=$BATCH_SIZE \
optim.grad_accum=$GRAD_ACCUM eval.every_epochs=$EVAL_EVERY eval.at_start=true model.context=with_mask_tokens"
ES="loss.objective=energy loss.beta=1.0 loss.num_samples=4"

arm_overrides() {
  case $1 in
    energy_topk) echo "$ES model.target=data2vec model.target_top_k=8" ;;
    energy_last) echo "$ES model.target=last_layer" ;;
    mse_topk)    echo "loss.objective=mse model.target=data2vec model.target_top_k=8" ;;
    mse_last)    echo "loss.objective=mse model.target=last_layer" ;;
    d2v)         echo "model.predictor=linear loss.objective=smooth_l1 loss.smooth_l1_beta=4.0 \
model.target=data2vec_ffn model.target_top_k=10 data.masking=bert data.mask_ratio=0.15 \
ema.start=0.999 ema.end=0.9999 ema.ramp_frac=0.1" ;;
    bert_mlm)    echo "model.family=bert_mlm data.masking=bert data.mask_ratio=0.15" ;;
    infonce)     echo "model.family=infonce" ;;
    *) echo "unknown arm $1" >&2; return 1 ;;
  esac
}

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

# reads $CKPT_DIR, writes only to $RESULTS_DIR (paired-test predictions stay next to the checkpoints)
analyze() {
  local first_gpu=${GPUS%%,*} arm f
  mkdir -p "$RESULTS_DIR"
  log "point clouds → $RESULTS_DIR"
  CUDA_VISIBLE_DEVICES=$first_gpu $PYTHON plot_point_clouds.py --run_dir "$CKPT_DIR" --epoch "$EPOCHS" \
    --out_dir "$RESULTS_DIR"
  log "downstream tables → $RESULTS_DIR/downstream_tables.md"
  $PYTHON collect_downstream.py --run_dir "$CKPT_DIR" --epoch "$EPOCHS" --out "$RESULTS_DIR/downstream_tables.md"
  log "paired tests, centroid mechanism, comparisons → $RESULTS_DIR/report.md"
  CUDA_VISIBLE_DEVICES=$first_gpu $PYTHON analyze_scale.py preds --run_dir "$CKPT_DIR" --epoch "$EPOCHS"
  $PYTHON analyze_scale.py report --run_dir "$CKPT_DIR" --epoch "$EPOCHS" --out_dir "$RESULTS_DIR"
  for arm in "${ARMS[@]}"; do   # per-arm logs + resolved config, so the results folder stands alone
    mkdir -p "$RESULTS_DIR/logs/$arm"
    for f in "$CKPT_DIR/$arm"/logs/*.jsonl "$CKPT_DIR/$arm/train.log" "$CKPT_DIR/$arm/config.yaml"; do
      [ -f "$f" ] && cp "$f" "$RESULTS_DIR/logs/$arm/"
    done
  done
  {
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
  log "all results in $RESULTS_DIR (checkpoints stay in $CKPT_DIR)"
}

if [ "$ANALYZE_ONLY" = 1 ]; then
  analyze
  exit 0
fi

# ── 0. data (once, before any arm starts) ──
build_once "$DATA_DIR.lock" "$DATA_DIR/meta.json" prepare_corpus
build_once "$CACHE_DIR.lock" "$CACHE_DIR/READY" prepare_cache
build_once "$DATA_DIR.probe.lock" "$DATA_DIR/centroid_probe_n1024_m8.pt" prepare_probe
mkdir -p "$CLAIMS"

# ── 1. train: one worker per GPU on this machine ──
IFS=, read -ra GPU_LIST <<< "$GPUS"
log "arms for this machine: $(my_arms | tr '\n' ' ')| GPUs: ${GPU_LIST[*]}"
pids=()
for gpu in "${GPU_LIST[@]}"; do
  worker "$gpu" &
  pids+=($!)
  sleep 2          # stagger the first claims
done
failed=0
for pid in "${pids[@]}"; do
  wait "$pid" || failed=1
done
if (( failed )); then
  log "at least one arm failed: re-run this script to resume it" >&2
  exit 1
fi

# ── 2. analysis: only once every arm of the whole grid is finished, by one machine ──
for arm in "${ARMS[@]}"; do
  if ! arm_done "$arm"; then
    log "this machine is done; waiting for other arms ($arm not finished)."
    log "when all are finished (copy $CKPT_DIR/<arm>/ here if machines do not share storage): ANALYZE_ONLY=1 bash run_scale.sh"
    exit 0
  fi
done
if mkdir "$CLAIMS/_analysis" 2>/dev/null; then
  analyze
  rm -rf "$CLAIMS/_analysis"
else
  log "another machine is running the analysis"
fi
