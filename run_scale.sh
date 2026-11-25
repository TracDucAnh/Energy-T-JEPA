#!/usr/bin/env bash
# run_scale.sh
# ─────────────────────────────────────────────────────────────────────────────
# Scale study (see SCALE.md). Every arm: BERT-base backbone, the SAME
# NUM_TRAIN_SENTENCES C4 sentences, EPOCHS epochs, effective batch BATCH_SIZE (gradient
# accumulation chosen automatically if a full batch does not fit), the same optimizer and
# schedule, seed 0, and the benchmark (POS, NER, GLUE, SQuAD) every EVAL_EVERY epochs.
#
#   baselines (settings, papers and repos: BASELINES.md)
#     MLM
#       bert_mlm      BERT masked language modelling (15% tokens, 80/10/10)
#       spanbert      SpanBERT: whole-word geometric spans + span boundary objective, no NSP
#     latent prediction
#       d2v           data2vec (linear head, Smooth L1, top-10 FFN targets, BERT masking, EMA 0.999→0.9999)
#       bootbert      BootBERT: masked autoencoder, EMA teacher's last layer (Smooth L1) + 0.1·MLM
#     joint embedding (two independently span-masked views, mean-pooled; prior text work fine-tunes
#     pretrained encoders, here they are trained from scratch)
#       vicreg        VICReg (8192-8192-8192 expander, 25/25/1)
#       barlow_twins  Barlow Twins (8192-8192-8192 projector, λ = 0.005)
#     naive_tjepa   Naive T-JEPA (I-JEPA-style): the context encoder never sees the target span, the
#                   predictor is queried by a mask token + position, last-layer LN targets, MSE
#                   ← centroid degeneracy
#   ours
#     energy_topk   Energy T-JEPA: energy score β = 1, K = 4 samples, top-8 layer-normed targets
#     mse_topk      T-JEPA MSE: the same with a point predictor and squared error
#   target ablation (variants of the two above)
#     mse_last      T-JEPA MSE with last-layer targets
#     energy_last   Energy T-JEPA with last-layer targets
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

STUDY=scale
# longest arms first (energy score: K = 4 predictor passes; BootBERT: teacher + decoder; VICReg / Barlow
# Twins: two encoder passes)
DEFAULT_ARMS="energy_topk energy_last bootbert vicreg barlow_twins spanbert mse_topk mse_last naive_tjepa d2v bert_mlm"
source study_lib.sh   # budget (NUM_TRAIN_SENTENCES, EPOCHS, BATCH_SIZE…), folders, work queue, run_study

ES="loss.objective=energy loss.beta=1.0 loss.num_samples=4"

arm_overrides() {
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
    bootbert)    echo "model.family=bootbert data.masking=bootbert data.mask_ratio=0.15 \
ema.start=0.996 ema.end=1.0 ema.ramp_frac=1.0" ;;
    vicreg)      echo "model.family=vicreg data.masking=two_views data.mask_ratio=0.15 \
data.mask_ratio_max=0.20 data.max_span_length=5" ;;
    barlow_twins) echo "model.family=barlow_twins data.masking=two_views data.mask_ratio=0.15 \
data.mask_ratio_max=0.20 data.max_span_length=5" ;;
    *) echo "unknown arm $1" >&2; return 1 ;;
  esac
}

# reads $CKPT_DIR, writes only to $RESULTS_DIR (paired-test predictions stay next to the checkpoints)
analyze() {
  local first_gpu=${GPUS%%,*}
  mkdir -p "$RESULTS_DIR"
  log "point clouds → $RESULTS_DIR"
  CUDA_VISIBLE_DEVICES=$first_gpu $PYTHON plot_point_clouds.py --run_dir "$CKPT_DIR" --epoch "$EPOCHS" \
    --out_dir "$RESULTS_DIR"
  log "downstream tables → $RESULTS_DIR/downstream_tables.md"
  $PYTHON collect_downstream.py --run_dir "$CKPT_DIR" --epoch "$EPOCHS" --out "$RESULTS_DIR/downstream_tables.md"
  log "paired tests, centroid mechanism, comparisons → $RESULTS_DIR/report.md"
  CUDA_VISIBLE_DEVICES=$first_gpu $PYTHON analyze_scale.py preds --run_dir "$CKPT_DIR" --epoch "$EPOCHS"
  $PYTHON analyze_scale.py report --run_dir "$CKPT_DIR" --epoch "$EPOCHS" --out_dir "$RESULTS_DIR"
  save_logs_and_info
  log "all results in $RESULTS_DIR (checkpoints stay in $CKPT_DIR)"
}

run_study run_scale.sh
