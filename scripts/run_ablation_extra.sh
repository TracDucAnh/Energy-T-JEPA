#!/usr/bin/env bash
# run_ablation_extra.sh
# ─────────────────────────────────────────────────────────────────────────────
# The ablations of the paper that were not run yet (ABLATIONS_EXTRA.md), at NUM_TRAIN_SENTENCES (default 1M)
# × EPOCHS (default 50), with the protocol shared by every study (study_lib.sh): same encoder, data,
# optimizer, schedule, effective batch 1024, frozen-encoder benchmark every 10 epochs.
#
#   B  distribution or loss shape   energy_K16_beta1.5, energy_K16_beta1.2       (with noise)
#                                   energy_K2_beta1.5_noise0, energy_K2_beta1.2_noise0
#                                   (noise_dim = 0: identical samples, repulsion 0, i.e. point regression
#                                   with loss d^β; K = 2 is the smallest K the energy score accepts)
#   E  pretraining seeds            <arm>_seed1, <arm>_seed2 for bert_mlm, mse_topk, energy_K16_beta1.5
#                                   (seed 0: the arm without suffix); d2v_seed1, d2v_seed2 on request
#                                   (uncertainty quantification, UNCERTAINTY.md; not in DEFAULT_ARMS)
#   F  predictor                    mse_topk_linear: T-JEPA MSE top-k with Data2vec's linear head
#   references                      mse_topk, bert_mlm, energy_K16_beta1.5: imported from $SOURCE_DIR
#                                   (runs/full_metric_<N>) when their config is identical
#
#   bash scripts/run_ablation_extra.sh                       # GPU 0, every arm
#   GPUS=0,1,2,3 bash scripts/run_ablation_extra.sh          # one worker per GPU, shared queue
#   ARMS="energy_K2_beta1.5_noise0 energy_K16_beta1.5" bash scripts/run_ablation_extra.sh   # a subset
#   ANALYZE_ONLY=1 bash scripts/run_ablation_extra.sh        # paired-test predictions + report_extra.md
#
# Folders: checkpoints in $CKPT_DIR (runs/ablation_extra_<N>), results in $RESULTS_DIR (results/ablation_extra_<N>).
# ─────────────────────────────────────────────────────────────────────────────
set -euo pipefail
cd "$(dirname "$0")/.."   # the repository root: configs/, data/, runs/, results/

STUDY=ablation_extra
NUM_TRAIN_SENTENCES=${NUM_TRAIN_SENTENCES:-1000000}
EPOCHS=${EPOCHS:-50}
# longest arms first
DEFAULT_ARMS="energy_K16_beta1.5_seed1 energy_K16_beta1.5_seed2 energy_K16_beta1.2 energy_K16_beta1.5 \
energy_K2_beta1.5_noise0 energy_K2_beta1.2_noise0 mse_topk_linear mse_topk_seed1 mse_topk_seed2 mse_topk \
bert_mlm_seed1 bert_mlm_seed2 bert_mlm"
source scripts/study_lib.sh   # budget, folders, work queue, run_study, scale_arm_overrides

SOURCE_DIR=${SOURCE_DIR:-runs/full_metric_$SCALE}   # finished arms with the same config are imported

# <base>[_seed<n>] → config overrides; base: bert_mlm | mse_topk | mse_topk_linear | d2v | energy[_K<n>][_beta<b>][_noise<d>]
arm_overrides() {
  local arm=$1 seed="" tok key val out
  if [[ $arm =~ ^(.+)_seed([0-9]+)$ ]]; then
    arm=${BASH_REMATCH[1]}
    seed=" seed=${BASH_REMATCH[2]}"
  fi
  case $arm in
    bert_mlm)        echo "$(scale_arm_overrides bert_mlm)$seed"; return 0 ;;
    mse_topk)        echo "$(scale_arm_overrides mse_topk)$seed"; return 0 ;;
    mse_topk_linear) echo "$(scale_arm_overrides mse_topk) model.predictor=linear$seed"; return 0 ;;
    d2v)             echo "$(scale_arm_overrides d2v)$seed"; return 0 ;;
  esac
  [[ $arm == energy_* ]] || { echo "unknown arm $1" >&2; return 1; }
  out="loss.objective=energy loss.beta=1.0 loss.num_samples=4 model.target=data2vec model.target_top_k=8"
  IFS=_ read -ra toks <<< "${arm#energy}"
  for tok in "${toks[@]}"; do
    [ -z "$tok" ] && continue
    [[ $tok =~ ^([A-Za-z]+)([0-9.]+)$ ]] || { echo "bad token '$tok' in arm $1" >&2; return 1; }
    key=${BASH_REMATCH[1]}; val=${BASH_REMATCH[2]}
    case $key in
      K)     out+=" loss.num_samples=$val" ;;
      beta)  out+=" loss.beta=$val" ;;
      noise) out+=" model.noise_dim=$val" ;;
      *) echo "unknown key '$key' in arm $1" >&2; return 1 ;;
    esac
  done
  echo "$out$seed"
}

before_training() {
  local arm
  for arm in "${ARMS[@]}"; do arm_overrides "$arm" > /dev/null; done   # fail fast on a bad arm name
  import_arm "$SOURCE_DIR" mse_topk mse_topk
  import_arm "$SOURCE_DIR" bert_mlm bert_mlm
  import_arm "$SOURCE_DIR" energy_topk_K16b15 energy_K16_beta1.5
}

# reads $CKPT_DIR, writes only to $RESULTS_DIR (paired-test predictions stay next to the checkpoints)
analyze() {
  local first_gpu=${GPUS%%,*}
  mkdir -p "$RESULTS_DIR"
  log "paired-test predictions (5 head seeds; imported arms reuse theirs)"
  CUDA_VISIBLE_DEVICES=$first_gpu $PYTHON src/analyze_ablation.py preds --run_dir "$CKPT_DIR" --epoch "$EPOCHS" \
    --arms "${ARMS[@]}"
  log "report → $RESULTS_DIR/report_extra.md"
  $PYTHON src/analyze_extra.py --run_dir "$CKPT_DIR" --epoch "$EPOCHS" --out "$RESULTS_DIR/report_extra.md"
  save_logs_and_info
  log "all results in $RESULTS_DIR (checkpoints stay in $CKPT_DIR)"
}

run_study scripts/run_ablation_extra.sh
