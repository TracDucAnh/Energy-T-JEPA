#!/usr/bin/env bash
# run_seeds_10M.sh
# ─────────────────────────────────────────────────────────────────────────────
# Pretraining seeds at 10M (see 10M_SEEDS.md): every model of the main table (tab:main) pretrained again with
# seeds 1 and 2 on the 10M-sentence corpus for 30 epochs (293k steps). Seed 0 is NOT retrained: it is the
# full-metric run, imported from runs/full_metric_10M (hard links) when its config is identical. Budget and
# protocol of the full-metric study (study_lib.sh): same encoder, data, optimizer, schedules, effective batch
# 1024, frozen-encoder benchmark (POS, NER, GLUE, SQuAD F1/EM) at epochs 0, 10, 20, 30, paired tests over
# 5 head seeds with Holm. The seed changes the initialization, the masks and the data order; nothing else.
#
# Every model is reported as seed 0 is in tab:main: at its final epoch (30), except
#   vicreg, barlow_twins   diverged in seed 0 and reported before the onset: the divergence rule runs online
#                          and stops the run once it is confirmed (logging.stop_on_divergence=true), as in seed 0
#   naive_tjepa            collapsed in the first 1.1k steps of seed 0, which was reported at epoch 10 and stopped:
#                          stopped after its epoch-10 evaluation (logging.stop_after_epoch=10), schedules over 30
# Every other model runs without the online rule (logging.divergence=false), so it always has its final epoch;
# analyze_seeds.py replays the rule from the logs and only reports whether it would flag a run.
#
#   models (tab:main)   bert_mlm spanbert electra d2v bootbert vicreg barlow_twins naive_tjepa
#                       mse_topk energy_topk_K16b12 energy_topk_K16b15
#   arms                <model>_seed1, <model>_seed2      (seed 0 = <model>, imported)
#
#   GPUS=0,1,2,3 bash scripts/run_seeds_10M.sh              # one worker per GPU, shared queue, resumes
#   ARMS="bert_mlm_seed1 energy_topk_K16b15_seed1" bash scripts/run_seeds_10M.sh   # a subset
#   ANALYZE_ONLY=1 bash scripts/run_seeds_10M.sh            # paired-test predictions + report_seeds.md
#
# Folders: checkpoints in runs/seeds_10M, results in results/seeds_10M (report_seeds.md, logs/<arm>/,
# run_info.txt). Corpus data/c4_sentences_10M and the downstream cache are those of the full-metric study.
# ─────────────────────────────────────────────────────────────────────────────
set -euo pipefail
cd "$(dirname "$0")/.."   # the repository root: configs/, data/, runs/, results/

STUDY=seeds
NUM_TRAIN_SENTENCES=${NUM_TRAIN_SENTENCES:-10000000}
EPOCHS=${EPOCHS:-30}
EVAL_EVERY=${EVAL_EVERY:-10}
SEEDS=${SEEDS:-"1 2"}
# the models of tab:main (GPU-hours per seed at 10M: 10M_SEEDS.md, section 2): BERT first (≈ 10 h, the early read
# on its cone), then the headline Energy T-JEPA, then the rest longest first; on 2 GPUs the total time is the same
MODELS=${MODELS:-"bert_mlm energy_topk_K16b15 energy_topk_K16b12 bootbert mse_topk electra d2v spanbert \
vicreg naive_tjepa barlow_twins"}
NAIVE_REPORT_EPOCH=10
DEFAULT_ARMS=""
for m in $MODELS; do for s in $SEEDS; do DEFAULT_ARMS+="${m}_seed$s "; done; done
source scripts/study_lib.sh   # budget, folders, work queue, run_study, scale_arm_overrides

SOURCE_DIR=${SOURCE_DIR:-runs/full_metric_$SCALE}   # seed 0 of every model, trained there

# <model>[_seed<n>] → config overrides (model as in run_full_metric.sh), plus seed=<n> and the per-model
# stopping of seed 0 (logging.*: not part of the config identity, config_matches ignores it)
arm_overrides() {
  local arm=$1 seed="" digits base
  if [[ $arm =~ ^(.+)_seed([0-9]+)$ ]]; then
    arm=${BASH_REMATCH[1]}
    seed=" seed=${BASH_REMATCH[2]}"
  fi
  if [[ $arm =~ ^energy_topk_K([0-9]+)b([0-9]+)$ ]]; then
    digits=${BASH_REMATCH[2]}
    base="$(scale_arm_overrides energy_topk) loss.num_samples=${BASH_REMATCH[1]} loss.beta=${digits:0:1}.${digits:1}"
  else
    base=$(scale_arm_overrides "$arm") || return 1
  fi
  case $arm in   # the online divergence rule only where seed 0 is reported before an onset
    vicreg|barlow_twins) base+=" logging.stop_on_divergence=true" ;;
    naive_tjepa)         base+=" logging.divergence=false logging.stop_after_epoch=$NAIVE_REPORT_EPOCH" ;;
    *)                   base+=" logging.divergence=false" ;;   # reported at the final epoch, as seed 0
  esac
  echo "$base$seed"
}

# naive_tjepa ends after its epoch-10 evaluation: done once that is logged (study_lib.sh waits for epoch 30)
arm_done() {
  local d=$CKPT_DIR/$1
  if [[ $1 == naive_tjepa* ]]; then
    { [ -f "$d/logs/downstream.jsonl" ] && grep -q "\"epoch\": $NAIVE_REPORT_EPOCH[,}]" "$d/logs/downstream.jsonl"; } ||
      finished "$d"
  else
    finished "$d"
  fi
}

before_training() {
  local arm m
  for arm in "${ARMS[@]}"; do arm_overrides "$arm" > /dev/null; done   # fail fast on a bad arm name
  for m in $MODELS; do                                                 # seed 0: reuse, never retrain
    import_arm "$SOURCE_DIR" "$m" "$m"
    arm_done "$m" || log "[$m] WARNING: seed 0 not imported from $SOURCE_DIR (missing or another config); it is NOT retrained here"
  done
}

all_arms() {
  local m s
  for m in $MODELS; do
    echo "$m"
    for s in $SEEDS; do echo "${m}_seed$s"; done
  done
}

# reads $CKPT_DIR, writes only to $RESULTS_DIR (paired-test predictions stay next to the checkpoints)
analyze() {
  local first_gpu=${GPUS%%,*} all=() a
  while read -r a; do all+=("$a"); done < <(all_arms)
  mkdir -p "$RESULTS_DIR"
  local naive=() rest=()
  for a in "${all[@]}"; do if [[ $a == naive_tjepa_seed* ]]; then naive+=("$a"); else rest+=("$a"); fi; done
  log "paired-test predictions at the reported epoch (5 head seeds; imported seed-0 arms reuse theirs)"
  CUDA_VISIBLE_DEVICES=$first_gpu $PYTHON src/analyze_ablation.py preds --run_dir "$CKPT_DIR" --epoch "$EPOCHS" \
    --arms "${rest[@]}"
  if (( ${#naive[@]} )); then
    CUDA_VISIBLE_DEVICES=$first_gpu $PYTHON src/analyze_ablation.py preds --run_dir "$CKPT_DIR" \
      --epoch "$NAIVE_REPORT_EPOCH" --arms "${naive[@]}"
  fi
  log "report → $RESULTS_DIR/report_seeds.md (mean ± sd over seeds, paired tests per seed, LaTeX of tab:main)"
  # shellcheck disable=SC2086
  $PYTHON src/analyze_seeds.py --run_dir "$CKPT_DIR" --epoch "$EPOCHS" --seeds 0 $SEEDS --models $MODELS \
    --naive_epoch "$NAIVE_REPORT_EPOCH" --out "$RESULTS_DIR/report_seeds.md"
  log "paper-wide revision list → $RESULTS_DIR/revision.md (every quoted seed-0 number of tab:main and its mean)"
  $PYTHON src/find_seed0_numbers.py --table "$RESULTS_DIR/seed_table.json" --out "$RESULTS_DIR/revision.md"
  ARMS=("${all[@]}")                               # logs of every seed, seed 0 included
  save_logs_and_info
  log "all results in $RESULTS_DIR (checkpoints stay in $CKPT_DIR)"
}

run_study scripts/run_seeds_10M.sh
