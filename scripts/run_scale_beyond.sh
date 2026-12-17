#!/usr/bin/env bash
# run_scale_beyond.sh
# ─────────────────────────────────────────────────────────────────────────────
# Beyond 10M (see SCALE_BEYOND.md): BERT, T-JEPA MSE top-k and Energy T-JEPA (K = 16, β = 1.5) on 100M C4
# sentences for 3 epochs: the step count of the 10M study (3 × 97,656 ≈ 30 × 9,765 ≈ 293k steps of 1,024
# sentences), so the learning-rate and EMA schedules, which scale with the total steps, match the stable 10M runs
# step for step; only the data change (each sentence seen 3 times instead of 30). A 10-epoch run stretched the
# cosine schedule over 977k steps, kept the learning rate near its peak for ~3.3× longer, and every arm,
# BERT included, diverged inside that phase (SCALE_BEYOND.md, section 6).
# Everything else is the protocol of the other studies (study_lib.sh): the same encoder, optimizer, schedule,
# effective batch, seed 0, the same benchmark (POS, NER, GLUE, SQuAD F1/EM) with frozen backbones and linear
# heads, the same paired tests (5 head seeds, Holm) and the same centroid probes.
#
#   arm                 model                                  overrides (study_lib.sh)
#   energy_topk_K16b15  Energy T-JEPA, top-8 targets, K16 β1.5  energy_topk + loss.num_samples=16 loss.beta=1.5
#   mse_topk            T-JEPA MSE top-k                         mse_topk
#   bert_mlm            BERT (MLM, 15%, 80/10/10)                bert_mlm
#
#   GPUS=0,1,2 bash scripts/run_scale_beyond.sh      # one arm per GPU (the corpus is built first, once)
#   ANALYZE_ONLY=1 bash scripts/run_scale_beyond.sh  # report + the 1M → 10M → 100M trend
#
# Folders: corpus in data/c4_sentences_100M (shared), checkpoints in runs/scale_beyond_100M_ep3, results in
# results/scale_beyond_100M_ep3 (report.md, paired_tests.md, downstream_tables.md, scaling.md, fig_scale.{png,pdf}).
# The folder carries the epoch count: a run with another budget never resumes from, or is mistaken for, this one.
# The trend reads the finished 1M and 10M full-metric runs: SMALL_RUN (runs/full_metric_1M, epoch 50) and
# MID_RUN (runs/full_metric_10M, epoch 30).
# ─────────────────────────────────────────────────────────────────────────────
set -euo pipefail
cd "$(dirname "$0")/.."   # the repository root: configs/, data/, runs/, results/

STUDY=scale_beyond
NUM_TRAIN_SENTENCES=${NUM_TRAIN_SENTENCES:-100000000}
EPOCHS=${EPOCHS:-3}            # 3 × 100M ≈ 30 × 10M sentences seen: the step count (and schedules) of the 10M study
EVAL_EVERY=${EVAL_EVERY:-1}    # benchmark after every epoch (and at epoch 0)
DEFAULT_ARMS="energy_topk_K16b15 mse_topk bert_mlm"   # longest first
TAG=$((NUM_TRAIN_SENTENCES / 1000000))M_ep$EPOCHS
CKPT_DIR=${CKPT_DIR:-runs/${STUDY}_$TAG}
RESULTS_DIR=${RESULTS_DIR:-results/${STUDY}_$TAG}
source scripts/study_lib.sh   # budget, folders, work queue, run_study, scale_arm_overrides

SMALL_RUN=${SMALL_RUN:-runs/full_metric_1M}
SMALL_EPOCH=${SMALL_EPOCH:-50}
MID_RUN=${MID_RUN:-runs/full_metric_10M}
MID_EPOCH=${MID_EPOCH:-30}

# energy_topk_K<n>b<digits>: energy_topk with K = n and β = d.ddd (as in run_full_metric.sh)
arm_overrides() {
  local arm=$1 digits
  if [[ $arm =~ ^energy_topk_K([0-9]+)b([0-9]+)$ ]]; then
    digits=${BASH_REMATCH[2]}
    echo "$(scale_arm_overrides energy_topk) loss.num_samples=${BASH_REMATCH[1]} loss.beta=${digits:0:1}.${digits:1}"
  else
    scale_arm_overrides "$arm"
  fi
}

before_training() {
  local arm
  for arm in "${ARMS[@]}"; do arm_overrides "$arm" > /dev/null; done   # fail fast on a bad arm name
}

# reads $CKPT_DIR, writes only to $RESULTS_DIR (paired-test predictions stay next to the checkpoints)
analyze() {
  local first_gpu=${GPUS%%,*}
  mkdir -p "$RESULTS_DIR"
  log "paired-test predictions (5 head seeds)"
  CUDA_VISIBLE_DEVICES=$first_gpu $PYTHON src/analyze_full_metric.py preds --run_dir "$CKPT_DIR" --epoch "$EPOCHS" \
    --arms "${ARMS[@]}"
  log "report → $RESULTS_DIR/report.md (ours vs BERT, energy vs MSE, centroid mechanism)"
  $PYTHON src/analyze_full_metric.py report --run_dir "$CKPT_DIR" --epoch "$EPOCHS" --arms "${ARMS[@]}" \
    --out_dir "$RESULTS_DIR"
  log "trend 1M → 10M → $SCALE → $RESULTS_DIR/scaling.md, fig_scale.{png,pdf}"
  $PYTHON src/analyze_scale_beyond.py --arms "${ARMS[@]}" --out_dir "$RESULTS_DIR" \
    --runs "1M=$SMALL_RUN@$SMALL_EPOCH" "10M=$MID_RUN@$MID_EPOCH" "$SCALE=$CKPT_DIR@$EPOCHS"
  save_logs_and_info
  log "all results in $RESULTS_DIR (checkpoints stay in $CKPT_DIR)"
}

run_study scripts/run_scale_beyond.sh
