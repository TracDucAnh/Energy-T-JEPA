#!/usr/bin/env bash
# run_ablation.sh
# ─────────────────────────────────────────────────────────────────────────────
# Ablation of Energy T-JEPA (top-8 targets) on the budget of the scale study: the same
# NUM_TRAIN_SENTENCES (1M) C4 sentences, 50 epochs, effective batch 1024, seed 0, benchmark
# every 10 epochs. Goal: the strongest Energy T-JEPA setting on the downstream benchmark.
#
# Reference arms are NOT retrained: they are imported (hard links, else copies) from the
# finished scale run $SOURCE_DIR (runs/scale_1M):
#     mse_topk    ← mse_topk      T-JEPA MSE, top-8 targets
#     energy_K4   ← energy_topk   Energy T-JEPA, β = 1, K = 4 (the scale-study main model)
#
# Arm names encode their setting: "energy" followed by _<key><value> changes to the
# reference (energy score, β = 1, K = 4, top-8 layer-normed targets):
#     K<n>        loss.num_samples        ε samples per context         energy_K16
#     beta<b>     loss.beta               energy-score exponent, (0, 2) energy_K4_beta0.5
#     noise<d>    model.noise_dim         ε dimension                   energy_K4_noise64
#     mask<r>     data.mask_ratio         fraction of tokens masked     energy_K4_mask0.4
#     span<n>     data.max_span_length    longest masked span
#     lr<x>       optim.lr                peak learning rate
#     ema<t>      ema.start               EMA momentum at the start (→ 1.0)
# The predictor (architecture and size) and the target (top-8 layer-normed) stay fixed and identical
# for T-JEPA MSE and Energy T-JEPA: they are not ablated.
# Default sweep: K = 8, 16, 32 (+ the imported K = 4 and MSE). Cost grows with K (K predictor
# passes per step; the auto gradient accumulation keeps the effective batch at 1024).
#
#   bash run_ablation.sh                                          # K sweep, GPU 0
#   GPUS=0,1,2 bash run_ablation.sh                               # one K per GPU
#   ARMS="energy_K4_beta0.5 energy_K4_beta1.5" bash run_ablation.sh   # more arms, same folders
#   ANALYZE_ONLY=1 bash run_ablation.sh                           # report only
#
# Folders: checkpoints in $CKPT_DIR (runs/ablation_1M), results in $RESULTS_DIR
# (results/ablation_1M: report.md with downstream tables, paired tests vs energy_K4,
# mechanism and cost; fig_ablation_*.png; logs/<arm>/; run_info.txt). See ABLATION.md.
# ─────────────────────────────────────────────────────────────────────────────
set -euo pipefail
cd "$(dirname "$0")"

STUDY=ablation
DEFAULT_ARMS="energy_K32 energy_K16 energy_K8 energy_K4 mse_topk"   # longest first
source study_lib.sh   # budget (NUM_TRAIN_SENTENCES, EPOCHS, BATCH_SIZE…), folders, work queue, run_study

SOURCE_DIR=${SOURCE_DIR:-runs/scale_$SCALE}   # finished scale run the reference arms come from
REFERENCE=energy_K4
for ref in mse_topk "$REFERENCE"; do   # the two reference arms are always part of the study (imported if possible)
  [[ " ${ARMS[*]} " == *" $ref "* ]] || ARMS+=("$ref")
done

# energy[_<key><value>]… → config overrides (see the header); mse_topk is the MSE reference
arm_overrides() {
  local arm=$1 tok key val out="model.target=data2vec model.target_top_k=8"
  if [ "$arm" = mse_topk ]; then
    echo "loss.objective=mse $out"
    return 0
  fi
  [[ $arm == energy || $arm == energy_* ]] || { echo "unknown arm $arm" >&2; return 1; }
  out="loss.objective=energy loss.beta=1.0 loss.num_samples=4 $out"
  IFS=_ read -ra toks <<< "${arm#energy}"
  for tok in "${toks[@]}"; do
    [ -z "$tok" ] && continue
    [[ $tok =~ ^([A-Za-z]+)([0-9.eE-]+)$ ]] || { echo "bad token '$tok' in arm $arm" >&2; return 1; }
    key=${BASH_REMATCH[1]}; val=$(awk "BEGIN { print ${BASH_REMATCH[2]} + 0 }")   # 1e-4 → 0.0001 (YAML reads 1e-4 as a string)
    case $key in
      K)      out+=" loss.num_samples=$val" ;;
      beta)   out+=" loss.beta=$val" ;;
      noise)  out+=" model.noise_dim=$val" ;;
      mask)   out+=" data.mask_ratio=$val" ;;
      span)   out+=" data.max_span_length=$val" ;;
      lr)     out+=" optim.lr=$val" ;;
      ema)    out+=" ema.start=$val" ;;
      *) echo "unknown key '$key' in arm $arm" >&2; return 1 ;;
    esac
  done
  echo "$out"
}

# import a finished scale-run arm as a reference arm (checkpoints, logs, centroid units, paired-test
# predictions) only when it was trained with exactly the config this study would use for it
# (model, loss, data, optimizer, EMA, seed; paths, logging and evaluation settings aside);
# otherwise the arm is trained here
import_arm() {
  local src=$SOURCE_DIR/$1 dst=$CKPT_DIR/$2 f
  arm_done "$2" && return 0
  if [ ! -f "$src/logs/downstream.jsonl" ] || ! grep -q "\"epoch\": $EPOCHS[,}]" "$src/logs/downstream.jsonl"; then
    log "[$2] no finished $src: it will be trained here"
    return 0
  fi
  # shellcheck disable=SC2046  # word splitting of the override lists is intended
  if ! $PYTHON - "$src/config.yaml" $COMMON $(arm_overrides "$2") $EXTRA <<'EOF'
import sys, yaml
from pretrain import load_config
src = yaml.safe_load(open(sys.argv[1]))
want = load_config("configs/default.yaml", "ema", sys.argv[2:])
IGNORE = {"data.data_dir", "data.num_workers", "optim.grad_accum"}   # paths and memory-only settings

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
  then
    log "[$2] $src was trained with another config: it will be trained here"
    return 0
  fi
  mkdir -p "$dst/logs"
  for f in "$src"/logs/*.jsonl "$src"/config.yaml "$src"/train.log "$src"/backbone_ep*.pt "$src"/centroid_ep*.pt; do
    [ -f "$f" ] || continue
    case $f in */logs/*) ln -f "$f" "$dst/logs/" 2>/dev/null || cp -p "$f" "$dst/logs/" ;;
                      *) ln -f "$f" "$dst/" 2>/dev/null || cp -p "$f" "$dst/" ;; esac
  done
  for f in "$SOURCE_DIR"/units_ep*_"$1".pt; do   # paired-test predictions (5 head seeds), if computed
    [ -f "$f" ] && { ln -f "$f" "$CKPT_DIR/$(basename "${f%_"$1".pt}")_$2.pt" 2>/dev/null || cp -p "$f" "$CKPT_DIR/$(basename "${f%_"$1".pt}")_$2.pt"; }
  done
  echo "imported from $src on $(date '+%F %T')" > "$dst/IMPORTED"
  log "[$2] imported from $src"
}

before_training() {
  local arm
  for arm in "${ARMS[@]}"; do arm_overrides "$arm" > /dev/null; done   # fail fast on a bad arm name
  import_arm mse_topk mse_topk
  import_arm energy_topk "$REFERENCE"
}

# reads $CKPT_DIR, writes only to $RESULTS_DIR (paired-test predictions stay next to the checkpoints)
analyze() {
  local first_gpu=${GPUS%%,*}
  mkdir -p "$RESULTS_DIR"
  log "paired-test predictions (5 head seeds; imported arms reuse theirs)"
  CUDA_VISIBLE_DEVICES=$first_gpu $PYTHON analyze_ablation.py preds --run_dir "$CKPT_DIR" --epoch "$EPOCHS" \
    --arms "${ARMS[@]}"
  log "report → $RESULTS_DIR/report.md"
  $PYTHON analyze_ablation.py report --run_dir "$CKPT_DIR" --epoch "$EPOCHS" --reference "$REFERENCE" \
    --arms "${ARMS[@]}" --out_dir "$RESULTS_DIR"
  save_logs_and_info
  log "all results in $RESULTS_DIR (checkpoints stay in $CKPT_DIR)"
}

run_study run_ablation.sh
