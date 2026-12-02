#!/usr/bin/env bash
# run_full_metric.sh
# ─────────────────────────────────────────────────────────────────────────────
# Full-metric study (see FULL_METRIC.md): every baseline and every T-JEPA variant on the budget of
# the scale study — the same NUM_TRAIN_SENTENCES (default 10M) C4 sentences, EPOCHS (default 30), effective batch
# 1024, seed 0, the benchmark (POS, NER, GLUE, SQuAD F1/EM) every 10 epochs — plus the masking
# ratio 0.4 for the JEPA family.
#
#   baselines (their own recipes and masking, BASELINES.md)
#     bert_mlm spanbert electra d2v bootbert vicreg barlow_twins
#     (BootBERT with its original optimizer, LAMB: it collapses with the shared AdamW recipe)
#   JEPA family, each at the default masking (span, 25%) and at 40% (suffix _m40)
#     naive_tjepa          Naive T-JEPA (I-JEPA-style): visible context, mask-token queries, last layer, MSE
#     mse_last             T-JEPA MSE, last-layer targets
#     energy_last          Energy T-JEPA (K = 4, β = 1), last-layer targets
#     mse_topk             T-JEPA MSE, top-8 targets                      (ours)
#     energy_topk          Energy T-JEPA, top-8 targets, K = 4, β = 1     (ours)
#     energy_topk_K16b15   Energy T-JEPA, top-8 targets, K = 16, β = 1.5  (ours)
#     energy_topk_K16b12   Energy T-JEPA, top-8 targets, K = 16, β = 1.2  (ours)
#     energy_topk_K8b12    Energy T-JEPA, top-8 targets, K = 8,  β = 1.2  (ours)
#   (energy_topk_K<n>b<digits>: any K and β, the digits read as d.ddd, e.g. b15 → 1.5, b12 → 1.2)
#
# Arms already finished in the scale study with EXACTLY the same configuration (model, loss, data,
# optimizer, EMA, seed) are imported from $SOURCE_DIR (runs/scale_<N>, same corpus size) instead of retrained:
# checkpoints, logs, centroid units, paired-test predictions (hard links, else copies).
#
#   bash scripts/run_full_metric.sh                     # GPU 0
#   GPUS=0,1,2,3 bash scripts/run_full_metric.sh        # one worker per GPU, shared queue
#   ANALYZE_ONLY=1 bash scripts/run_full_metric.sh      # report only
#
# Folders: checkpoints in $CKPT_DIR (runs/full_metric_<N>, e.g. 10M), results in $RESULTS_DIR
# (results/full_metric_<N>: report.md, downstream_tables.md, fig_points_*[_2x2].{png,pdf}, default_masking/
# — the scale-study report on the default-masking arms —, logs/<arm>/, run_info.txt).
# ─────────────────────────────────────────────────────────────────────────────
set -euo pipefail
cd "$(dirname "$0")/.."   # the repository root: configs/, data/, runs/, results/

STUDY=full_metric
JEPA="naive_tjepa mse_last energy_last mse_topk energy_topk energy_topk_K16b15 energy_topk_K16b12 energy_topk_K8b12"
# longest arms first
DEFAULT_ARMS="energy_topk_K16b15 energy_topk_K16b15_m40 energy_topk_K16b12 energy_topk_K16b12_m40 \
energy_topk_K8b12 energy_topk_K8b12_m40 energy_topk energy_topk_m40 energy_last energy_last_m40 \
bootbert vicreg barlow_twins electra naive_tjepa naive_tjepa_m40 mse_topk mse_topk_m40 mse_last mse_last_m40 spanbert d2v \
bert_mlm"
source scripts/study_lib.sh   # budget (NUM_TRAIN_SENTENCES, EPOCHS, BATCH_SIZE…), folders, work queue, run_study

SOURCE_DIR=${SOURCE_DIR:-runs/scale_$SCALE}   # finished scale run whose identical arms are imported
MASK_HIGH=0.40

# <scale arm>[_K<n>b<digits>][_m40]: the scale-study arm, then K = n and β = d.ddd (energy_topk only),
# then 40% masking
arm_overrides() {
  local arm=$1 extra="" digits
  if [[ $arm == *_m40 ]]; then
    arm=${arm%_m40}
    [[ " $JEPA " == *" $arm "* ]] || { echo "masking 0.4 is only for the JEPA family, not $arm" >&2; return 1; }
    extra+=" data.mask_ratio=$MASK_HIGH"
  fi
  if [[ $arm =~ ^energy_topk_K([0-9]+)b([0-9]+)$ ]]; then
    digits=${BASH_REMATCH[2]}
    extra="loss.num_samples=${BASH_REMATCH[1]} loss.beta=${digits:0:1}.${digits:1}$extra"
    arm=energy_topk
  fi
  echo "$(scale_arm_overrides "$arm") $extra"
}

before_training() {
  local arm
  for arm in "${ARMS[@]}"; do arm_overrides "$arm" > /dev/null; done   # fail fast on a bad arm name
  for arm in "${ARMS[@]}"; do                       # same name, same config → reuse the scale run
    import_arm "$SOURCE_DIR" "$arm" "$arm"
  done
}

# reads $CKPT_DIR, writes only to $RESULTS_DIR (paired-test predictions stay next to the checkpoints)
analyze() {
  local first_gpu=${GPUS%%,*}
  mkdir -p "$RESULTS_DIR"
  log "point clouds → $RESULTS_DIR"
  CUDA_VISIBLE_DEVICES=$first_gpu $PYTHON src/plot_point_clouds.py --run_dir "$CKPT_DIR" --epoch "$EPOCHS" \
    --out_dir "$RESULTS_DIR"
  log "paired-test predictions (5 head seeds; imported arms reuse theirs)"
  CUDA_VISIBLE_DEVICES=$first_gpu $PYTHON src/analyze_full_metric.py preds --run_dir "$CKPT_DIR" --epoch "$EPOCHS" \
    --arms "${ARMS[@]}"
  log "report → $RESULTS_DIR/report.md (+ downstream_tables.md)"
  $PYTHON src/analyze_full_metric.py report --run_dir "$CKPT_DIR" --epoch "$EPOCHS" --arms "${ARMS[@]}" \
    --out_dir "$RESULTS_DIR"
  log "scale-study view of the default-masking arms → $RESULTS_DIR/default_masking/"
  $PYTHON src/analyze_scale.py report --run_dir "$CKPT_DIR" --epoch "$EPOCHS" --out_dir "$RESULTS_DIR/default_masking"
  save_logs_and_info
  log "all results in $RESULTS_DIR (checkpoints stay in $CKPT_DIR)"
}

run_study scripts/run_full_metric.sh
