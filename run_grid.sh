#!/usr/bin/env bash
# run_grid.sh
# ─────────────────────────────────────────────────────────────────────────────
# Experiment grid on local GPU machines (see GRID.md):
#
#                      top-8 targets (data2vec)   last-layer targets
#   Energy T-JEPA, EMA   es_top8                    es_last          (β = 1, K = 4, noisy predictor)
#   T-JEPA, point MSE    mse_top8                   mse_last         (same backbone, no ε, K = 1)
#   Energy T-JEPA, SIGReg es_top8_sigreg            es_last_sigreg   (shared encoder, no EMA, + λ·SIGReg)
#   visible-only context  es_top8_vis / mse_top8_vis                  (I-JEPA style: the encoder never sees the
#                                                                      masked spans; the predictor is queried by
#                                                                      mask token + position; top-8 targets, EMA)
#
# plus the baseline `d2v`: data2vec as in the paper (linear head, Smooth L1 β = 4, targets = FFN
# output before the last residual of the top-10 blocks, BERT masking 15% with 80/10/10, EMA
# τ 0.999 → 0.9999 over the first 10% of training) on the same backbone, data and schedule.
#
# Every arm: same seed, 1M sentences, 30 epochs, frozen-backbone eval every 5 epochs.
# Re-running the script resumes unfinished arms and skips finished ones.
#
# Parallelism: every GPU runs a worker that takes the next free arm from a shared queue
# (claims are atomic directories in $GRID_DIR/.claims), so arms are load-balanced over GPUs.
#   bash run_grid.sh                                   # 1 machine, GPU 0
#   GPUS=0,1,2,3 bash run_grid.sh                      # 1 machine, 4 GPUs
#   # several machines that share $GRID_DIR (NFS etc.): run the same command on each machine
#   GPUS=0,1,2,3 bash run_grid.sh                      # machine A
#   GPUS=0,1,2,3 bash run_grid.sh                      # machine B (picks the arms A has not claimed)
#   # several machines WITHOUT a shared filesystem: split the arms statically
#   NUM_NODES=2 NODE_RANK=0 GPUS=0,1,2,3 bash run_grid.sh   # machine A
#   NUM_NODES=2 NODE_RANK=1 GPUS=0,1,2,3 bash run_grid.sh   # machine B
#   # …then copy every runs/grid/<arm>/ to one machine and run:  ANALYZE_ONLY=1 bash run_grid.sh
#
#   EXTRA="optim.batch_size=256" bash run_grid.sh      # same override for every arm
#   ARMS="es_top8 es_top8_sigreg" bash run_grid.sh     # only some arms
# ─────────────────────────────────────────────────────────────────────────────
set -euo pipefail
cd "$(dirname "$0")"

GRID_DIR=${GRID_DIR:-runs/grid}
DATA_DIR=${DATA_DIR:-data/c4_sentences}
CACHE_DIR=${CACHE_DIR:-data/downstream_cache}
GPUS=${GPUS:-0}
NUM_NODES=${NUM_NODES:-1}
NODE_RANK=${NODE_RANK:-0}
ANALYZE_ONLY=${ANALYZE_ONLY:-0}
EXTRA=${EXTRA:-}
PYTHON=${PYTHON:-python}
HOST=$(hostname)

# longest arms first (SIGReg backpropagates through the target pass), so the queue packs well
read -ra ARMS <<< "${ARMS:-es_top8_sigreg es_last_sigreg es_top8 es_last es_top8_vis mse_top8 mse_last mse_top8_vis d2v}"
COMMON="data.data_dir=$DATA_DIR eval.cache_dir=$CACHE_DIR optim.epochs=30 eval.every_epochs=5 \
eval.at_start=true model.context=with_mask_tokens"
ES="loss.objective=energy loss.beta=1.0 loss.num_samples=4"

arm_setting() {
  case $1 in
    *_sigreg) echo sigreg ;;
    *)        echo ema ;;
  esac
}

arm_overrides() {
  case $1 in
    es_top8|es_top8_sigreg) echo "$ES model.target=data2vec" ;;
    es_last|es_last_sigreg) echo "$ES model.target=last_layer" ;;
    mse_top8) echo "loss.objective=mse model.target=data2vec" ;;
    mse_last) echo "loss.objective=mse model.target=last_layer" ;;
    es_top8_vis)  echo "$ES model.target=data2vec model.context=visible_only" ;;   # overrides COMMON's context
    mse_top8_vis) echo "loss.objective=mse model.target=data2vec model.context=visible_only" ;;
    d2v)      echo "model.predictor=linear loss.objective=smooth_l1 loss.smooth_l1_beta=4.0 \
model.target=data2vec_ffn model.target_top_k=10 data.masking=bert data.mask_ratio=0.15 \
ema.start=0.999 ema.end=0.9999 ema.ramp_frac=0.1" ;;
    *) echo "unknown arm $1" >&2; return 1 ;;
  esac
}

log() { echo "$(date '+%F %T') [$HOST] $*"; }

arm_done() {
  local f="$GRID_DIR/$1/logs/downstream.jsonl"
  [ -f "$f" ] && grep -q '"epoch": 30' "$f"
}

# ── claims: an arm is owned by whoever creates $GRID_DIR/.claims/<arm> (mkdir is atomic) ──
CLAIMS="$GRID_DIR/.claims"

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

# arms this machine may take: all of them with a shared $GRID_DIR, or a static shard otherwise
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
    mkdir -p "$GRID_DIR/$arm"
    log "[$arm] GPU $gpu: training ($(arm_setting "$arm"); log $GRID_DIR/$arm/train.log)"
    # shellcheck disable=SC2046  # word splitting of the override lists is intended
    if CUDA_VISIBLE_DEVICES=$gpu $PYTHON pretrain.py --setting "$(arm_setting "$arm")" \
         --out_dir "$GRID_DIR/$arm" --resume \
         --set $COMMON $(arm_overrides "$arm") $EXTRA >> "$GRID_DIR/$arm/train.log" 2>&1; then
      log "[$arm] GPU $gpu: done"
    else
      log "[$arm] GPU $gpu: FAILED (see $GRID_DIR/$arm/train.log)"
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

prepare_corpus() { log "preparing 1M-sentence corpus in $DATA_DIR"; $PYTHON prepare_data.py --out_dir "$DATA_DIR" --num_train 1000000; }

prepare_cache() {
  $PYTHON - "$CACHE_DIR" <<'EOF'
import sys, yaml
from pathlib import Path
from transformers import BertTokenizerFast
from downstream import load_task
cfg = yaml.safe_load(open("configs/default.yaml"))
tok = BertTokenizerFast.from_pretrained(cfg["data"]["tokenizer"])
for t in cfg["eval"]["tasks"]:
    load_task(t, tok, cfg["eval"]["max_length"], sys.argv[1])
(Path(sys.argv[1]) / "READY").touch()
print("downstream cache ready:", sys.argv[1])
EOF
}

analyze() {
  local first_gpu=${GPUS%%,*}
  CUDA_VISIBLE_DEVICES=$first_gpu $PYTHON analyze_grid.py preds --grid_dir "$GRID_DIR"
  $PYTHON analyze_grid.py report --grid_dir "$GRID_DIR"
  CUDA_VISIBLE_DEVICES=$first_gpu $PYTHON plot_point_clouds.py --grid_dir "$GRID_DIR"
  log "report: $GRID_DIR/report/report.md (+ point clouds: $GRID_DIR/report/fig_points{,_last}.png)"
}

if [ "$ANALYZE_ONLY" = 1 ]; then
  analyze
  exit 0
fi

# ── 0. data (once, before any arm starts) ──
build_once "$DATA_DIR.lock" "$DATA_DIR/meta.json" prepare_corpus
build_once "$CACHE_DIR.lock" "$CACHE_DIR/READY" prepare_cache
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
    log "when all are finished (copy runs/grid/<arm>/ here if machines do not share storage): ANALYZE_ONLY=1 bash run_grid.sh"
    exit 0
  fi
done
if mkdir "$CLAIMS/_analysis" 2>/dev/null; then
  analyze
  rm -rf "$CLAIMS/_analysis"
else
  log "another machine is running the analysis"
fi
