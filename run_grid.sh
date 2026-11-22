#!/usr/bin/env bash
# run_grid.sh
# ─────────────────────────────────────────────────────────────────────────────
# 2×2 grid on a local GPU machine (see GRID.md):
#
#                      top-8 targets (data2vec)   last-layer targets
#   Energy T-JEPA        es_top8                    es_last          (β = 1, K = 4, noisy predictor)
#   T-JEPA, point MSE    mse_top8                   mse_last         (same backbone, no ε, K = 1)
#
# plus the baseline `d2v`: data2vec as in the paper (linear head, Smooth L1 β = 4, targets = FFN
# output before the last residual of the top-10 blocks, BERT masking 15% with 80/10/10, EMA
# τ 0.999 → 0.9999 over the first 10% of training) on the same backbone, data and schedule.
#
# Every arm: same seed, 1M sentences, 30 epochs, frozen-backbone eval every 5 epochs.
# Re-running the script resumes unfinished arms and skips finished ones.
#
#   bash run_grid.sh                       # one GPU, arms one after another
#   GPUS=0,1,2,3 bash run_grid.sh          # one arm per GPU, in parallel
#   EXTRA="optim.batch_size=256" bash run_grid.sh   # same override for every arm
#   ARMS="es_top8 es_last d2v" bash run_grid.sh     # only some arms
# ─────────────────────────────────────────────────────────────────────────────
set -euo pipefail
cd "$(dirname "$0")"

GRID_DIR=${GRID_DIR:-runs/grid}
DATA_DIR=${DATA_DIR:-data/c4_sentences}
CACHE_DIR=${CACHE_DIR:-data/downstream_cache}
GPUS=${GPUS:-0}
EXTRA=${EXTRA:-}
PYTHON=${PYTHON:-python}

read -ra ARMS <<< "${ARMS:-es_top8 mse_top8 es_last mse_last d2v}"
COMMON="data.data_dir=$DATA_DIR eval.cache_dir=$CACHE_DIR optim.epochs=30 eval.every_epochs=5 \
eval.at_start=true model.context=with_mask_tokens"

arm_overrides() {
  case $1 in
    es_top8)  echo "loss.objective=energy loss.beta=1.0 loss.num_samples=4 model.target=data2vec" ;;
    mse_top8) echo "loss.objective=mse model.target=data2vec" ;;
    es_last)  echo "loss.objective=energy loss.beta=1.0 loss.num_samples=4 model.target=last_layer" ;;
    mse_last) echo "loss.objective=mse model.target=last_layer" ;;
    d2v)      echo "model.predictor=linear loss.objective=smooth_l1 loss.smooth_l1_beta=4.0 \
model.target=data2vec_ffn model.target_top_k=10 data.masking=bert data.mask_ratio=0.15 \
ema.start=0.999 ema.end=0.9999 ema.ramp_frac=0.1" ;;
    *) echo "unknown arm $1" >&2; return 1 ;;
  esac
}

arm_done() {
  local f="$GRID_DIR/$1/logs/downstream.jsonl"
  [ -f "$f" ] && grep -q '"epoch": 30' "$f"
}

run_arm() {
  local arm=$1 gpu=$2
  if arm_done "$arm"; then
    echo "[$arm] already finished, skipping"
    return 0
  fi
  mkdir -p "$GRID_DIR/$arm"
  echo "[$arm] training on GPU $gpu  (log: $GRID_DIR/$arm/train.log)"
  # shellcheck disable=SC2046  # word splitting of the override lists is intended
  CUDA_VISIBLE_DEVICES=$gpu $PYTHON pretrain.py --setting ema --out_dir "$GRID_DIR/$arm" --resume \
    --set $COMMON $(arm_overrides "$arm") $EXTRA >> "$GRID_DIR/$arm/train.log" 2>&1
  echo "[$arm] done"
}

# ── 0. data: corpus + downstream cache, built once before arms run in parallel ──
if [ ! -f "$DATA_DIR/meta.json" ]; then
  echo "preparing 1M-sentence corpus in $DATA_DIR"
  $PYTHON prepare_data.py --out_dir "$DATA_DIR" --num_train 1000000
fi
$PYTHON - "$CACHE_DIR" <<'EOF'
import sys, yaml
from transformers import BertTokenizerFast
from downstream import load_task
cfg = yaml.safe_load(open("configs/default.yaml"))
tok = BertTokenizerFast.from_pretrained(cfg["data"]["tokenizer"])
for t in cfg["eval"]["tasks"]:
    load_task(t, tok, cfg["eval"]["max_length"], sys.argv[1])
print("downstream cache ready:", sys.argv[1])
EOF

# ── 1. train: arm i goes to GPU i mod #GPUs; each GPU runs its arms sequentially ──
IFS=, read -ra GPU_LIST <<< "$GPUS"
pids=()
for g in "${!GPU_LIST[@]}"; do
  (
    for i in "${!ARMS[@]}"; do
      if (( i % ${#GPU_LIST[@]} == g )); then
        run_arm "${ARMS[$i]}" "${GPU_LIST[$g]}"
      fi
    done
  ) &
  pids+=($!)
done
failed=0
for pid in "${pids[@]}"; do
  wait "$pid" || failed=1
done
if (( failed )); then
  echo "at least one arm failed — see $GRID_DIR/<arm>/train.log; re-run this script to resume" >&2
  exit 1
fi

# ── 2. analysis: per-example test predictions (GPU), then figures + report (CPU) ──
CUDA_VISIBLE_DEVICES=${GPU_LIST[0]} $PYTHON analyze_grid.py preds --grid_dir "$GRID_DIR"
$PYTHON analyze_grid.py report --grid_dir "$GRID_DIR"
echo "report: $GRID_DIR/report/report.md"
