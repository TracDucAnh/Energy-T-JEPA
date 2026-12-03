#!/usr/bin/env bash
# run_image.sh
# ─────────────────────────────────────────────────────────────────────────────
# Image experiment (docs/IMAGE_EXPERIMENT.md): I-JEPA ViT-S/16 on ImageNet-1K (src/image, the official code with
# flag-gated changes), one objective per arm, then frozen evaluation (probe.py) and mechanism metrics
# (src/mechanism.py). One worker per GPU; arms are claimed with mkdir (atomic), finished arms are skipped and
# interrupted ones resume from jepa-latest.pth.tar.
#
#   arm               objective            pred_mask_scale
#   img_sl1           smooth L1 (I-JEPA)   0.15–0.20
#   img_mse           MSE (beta = 2)       0.15–0.20
#   img_energy        energy K16 b1.5      0.15–0.20
#   img_{mse,energy}_s30                   0.25–0.30
#   img_{mse,energy}_s40                   0.35–0.40
#
#   IMAGENET_ROOT=/data bash scripts/run_image.sh            # <root>/imagenet/{train,val}/<class>/*.JPEG
#   GPUS=0,1,2,3 IMAGENET_ROOT=/data bash scripts/run_image.sh
#   BENCH=1 IMAGENET_ROOT=/data bash scripts/run_image.sh    # 5 min per objective: memory, ms/step, GPU-hours
#   TEXT_ONLY=1 bash scripts/run_image.sh                    # mechanism metrics of the 10M text runs
#   ANALYZE_ONLY=1 bash scripts/run_image.sh                 # results/image_in1k/report_image.md
#
# Env: ARMS (subset), EPOCHS (100), ACCUM_POINT / ACCUM_ENERGY (micro-batches per step of 2048; check with
# BENCH=1), IMAGE_FOLDER (imagenet), TEXT_RUNS (runs/full_metric_10M), TEXT_DATA (data/c4_sentences_10M).
# ─────────────────────────────────────────────────────────────────────────────
set -euo pipefail
cd "$(dirname "$0")/.."   # repository root
ROOT=$PWD

GPUS=${GPUS:-0}
EPOCHS=${EPOCHS:-100}
ACCUM_POINT=${ACCUM_POINT:-2}
ACCUM_ENERGY=${ACCUM_ENERGY:-8}
IMAGE_FOLDER=${IMAGE_FOLDER:-imagenet}
RUN_DIR=${RUN_DIR:-runs/image_in1k}
RES_DIR=${RES_DIR:-results/image_in1k}
TEXT_RUNS=${TEXT_RUNS:-runs/full_metric_10M}
TEXT_DATA=${TEXT_DATA:-data/c4_sentences_10M}
# longest arms first
ARMS=${ARMS:-"img_energy img_energy_s30 img_energy_s40 img_mse img_mse_s30 img_mse_s40 img_sl1"}
mkdir -p "$RUN_DIR/.claims" "$RES_DIR"
log() { echo "[$(date '+%F %T')] $*"; }

# <arm> → objective and target-block scale
arm_objective() { case $1 in img_sl1) echo smooth_l1 ;; img_mse*) echo mse ;; img_energy*) echo energy ;;
                    *) echo "unknown arm $1" >&2; return 1 ;; esac; }
arm_scale() { case $1 in *_s30) echo "0.25 0.30" ;; *_s40) echo "0.35 0.40" ;; *) echo "0.15 0.20" ;; esac; }

# write <run>/params.yaml from the base config
write_config() {   # arm out_dir epochs
  local arm=$1 out=$2 epochs=$3 obj accum
  obj=$(arm_objective "$arm")
  accum=$([ "$obj" = energy ] && echo "$ACCUM_ENERGY" || echo "$ACCUM_POINT")
  python - "$out" "$obj" "$accum" "$epochs" $(arm_scale "$arm") <<'EOF'
import sys, yaml
from pathlib import Path
out, obj, accum, epochs, lo, hi = sys.argv[1], sys.argv[2], int(sys.argv[3]), int(sys.argv[4]), *map(float, sys.argv[5:7])
import os
c = yaml.safe_load(open("src/image/configs/in1k_vits16_ep100.yaml"))
c["data"]["root_path"] = os.environ["IMAGENET_ROOT"]
c["data"]["image_folder"] = os.environ.get("IMAGE_FOLDER", "imagenet")
c["logging"]["folder"] = str(Path(out).resolve())
c["loss"]["objective"] = obj
c["optimization"]["grad_accum"] = accum
c["optimization"]["epochs"] = epochs
c["optimization"]["warmup"] = max(1, round(40 / 300 * epochs))
c["mask"]["pred_mask_scale"] = [lo, hi]
c["meta"]["load_checkpoint"] = (Path(out) / "jepa-latest.pth.tar").exists()   # resume
yaml.safe_dump(c, open(Path(out) / "params.yaml", "w"), sort_keys=False)
EOF
}

finished() {   # arm: the latest checkpoint has reached EPOCHS
  local ck="$RUN_DIR/$1/jepa-latest.pth.tar"
  [ -f "$ck" ] && python -c "import torch,sys; sys.exit(0 if torch.load('$ck',map_location='cpu')['epoch']>=$EPOCHS else 1)"
}

# a claim records its worker's PID; a claim left by a dead process (killed run) is taken over
claim() {
  local d="$RUN_DIR/.claims/$1"
  if mkdir "$d" 2>/dev/null; then echo "$BASHPID" > "$d/pid"; return 0; fi
  local pid; pid=$(cat "$d/pid" 2>/dev/null || echo 0)
  if ! kill -0 "$pid" 2>/dev/null; then echo "$BASHPID" > "$d/pid"; return 0; fi
  return 1
}
release() { rm -rf "$RUN_DIR/.claims/$1"; }

run_arm() {   # arm gpu
  local arm=$1 gpu=$2 out="$RUN_DIR/$1"
  mkdir -p "$out"
  if ! finished "$arm"; then
    write_config "$arm" "$out" "$EPOCHS"
    log "GPU $gpu: train $arm"
    (cd src/image && CUDA_VISIBLE_DEVICES=$gpu python main.py --fname "$ROOT/$out/params.yaml" \
        --devices cuda:0 --port $((40112 + gpu))) > "$out/train.log" 2>&1
    finished "$arm" || { log "GPU $gpu: $arm did not finish (see $out/train.log)"; return 1; }
  fi
  if [ ! -f "$out/correct_linear_s0.npy" ]; then
    log "GPU $gpu: probe $arm"
    (cd src/image && CUDA_VISIBLE_DEVICES=$gpu python probe.py --run_dir "$ROOT/$out" \
        --out "$ROOT/$RES_DIR/probe.jsonl") > "$out/probe.log" 2>&1
  fi
  if ! grep -q "\"arm\": \"$arm\"" "$RES_DIR/mechanism.jsonl" 2>/dev/null; then
    log "GPU $gpu: mechanism $arm"
    CUDA_VISIBLE_DEVICES=$gpu python src/mechanism.py image --run_dir "$out" --out "$RES_DIR/mechanism.jsonl" \
        > "$out/mechanism.log" 2>&1
  fi
}

worker() {   # gpu
  local gpu=$1 arm
  for arm in $ARMS; do
    claim "$arm" || continue
    run_arm "$arm" "$gpu" || true
    release "$arm"
  done
}

bench() {   # 5 minutes per objective at the default scale: peak memory and ms per micro-step
  local gpu=${GPUS%%,*} arm out
  for arm in img_sl1 img_mse img_energy; do
    out="$RUN_DIR/_bench/$arm"; rm -rf "$out"; mkdir -p "$out"
    write_config "$arm" "$out" 1
    log "bench $arm (GPU $gpu, 300 s)"
    (cd src/image && CUDA_VISIBLE_DEVICES=$gpu timeout 300 python main.py --fname "$ROOT/$out/params.yaml" \
        --devices cuda:0 --port $((40112 + gpu))) > "$out/train.log" 2>&1 || true
    python - "$out/train.log" "$arm" <<'EOF'
import re, sys, yaml
from pathlib import Path
text = Path(sys.argv[1]).read_text()
m = re.findall(r"\[mem: ([\d.e+]+)\] \(([\d.]+) ms\)", text)
c = yaml.safe_load(open(Path(sys.argv[1]).parent / "params.yaml"))
accum = c["optimization"]["grad_accum"]
if not m:
    print(f"{sys.argv[2]}: no step logged (out of memory? see {sys.argv[1]})"); sys.exit()
mem, ms = float(m[-1][0]) / 1024, float(m[-1][1])
steps = 1281167 // 2048 * 100
print(f"{sys.argv[2]}: grad_accum {accum}, peak {mem:.1f} GB, {ms:.0f} ms per micro-step "
      f"→ about {ms * accum * steps / 3.6e6:.0f} GPU-hours for 100 epochs")
EOF
  done
}

text_mechanism() {
  local arm
  for arm in mse_topk energy_topk_K16b15; do
    grep -q "\"arm\": \"$arm\"" "$RES_DIR/mechanism.jsonl" 2>/dev/null && continue
    log "text mechanism $arm"
    CUDA_VISIBLE_DEVICES=${GPUS%%,*} python src/mechanism.py text --ckpt "$TEXT_RUNS/$arm/last.pt" \
        --data_dir "$TEXT_DATA" --out "$RES_DIR/mechanism.jsonl"
  done
}

if [ "${BENCH:-0}" = 1 ]; then bench; exit 0; fi
if [ "${TEXT_ONLY:-0}" = 1 ]; then text_mechanism; exit 0; fi
if [ "${ANALYZE_ONLY:-0}" != 1 ]; then
  : "${IMAGENET_ROOT:?set IMAGENET_ROOT to the folder that contains $IMAGE_FOLDER/train and $IMAGE_FOLDER/val}"
  IFS=, read -ra GPU_LIST <<< "$GPUS"
  for gpu in "${GPU_LIST[@]}"; do worker "$gpu" & sleep 2; done
  wait
  text_mechanism
fi
python src/analyze_image.py --res_dir "$RES_DIR" --run_dir "$RUN_DIR"
