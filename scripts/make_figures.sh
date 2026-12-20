#!/usr/bin/env bash
# make_figures.sh
# ─────────────────────────────────────────────────────────────────────────────
# Redraw every figure of the paper from finished runs (CPU only, no training), then copy the PDFs the
# .tex files include into one folder, ready to upload to the figure/ folder on Overleaf.
#
#   bash scripts/make_figures.sh                   # every figure but the sphere (minutes)
#   SPHERE=1 bash scripts/make_figures.sh          # also the sphere figure (CPU heavy: ~5-10 min)
#   PYTHON=.venv/bin/python bash scripts/make_figures.sh
#
# Inputs (override with the variables below):
#   RUN_10M     runs/full_metric_10M                       main results, ablations, divergence onsets
#   RUN_1M      runs/full_metric_1M/logs                   small-scale study (appendix)
#   ABL_1M      runs/ablation_1M                           K and β sweep
#   DIV_LOGS    runs/vicreg_barlow_logs/original_8192_collapsed   full VICReg / Barlow Twins runs
#   SPHERE_NPZ  modal_runs/results/sphere_1M_10ep/sphere_embeddings_pos.npz   (sphere_embeddings.py --source ud)
# Output: results/paper_figures/{main,ablations,small_scale,sphere}/ and results/paper_figures/overleaf/*.pdf
# ─────────────────────────────────────────────────────────────────────────────
set -euo pipefail
cd "$(dirname "$0")/.."   # the repository root
export PYTHONPATH="$PWD/src${PYTHONPATH:+:$PYTHONPATH}"

PYTHON=${PYTHON:-python}
RUN_10M=${RUN_10M:-runs/full_metric_10M}
RUN_1M=${RUN_1M:-runs/full_metric_1M/logs}
ABL_1M=${ABL_1M:-runs/ablation_1M}
DIV_LOGS=${DIV_LOGS:-runs/vicreg_barlow_logs/original_8192_collapsed}
SPHERE_NPZ=${SPHERE_NPZ:-modal_runs/results/sphere_1M_10ep/sphere_embeddings_pos.npz}
OUT=${OUT:-results/paper_figures}

log() { echo "$(date '+%T') $*"; }

log "main results → $OUT/main"
$PYTHON src/plot_main_results.py --run_dir "$RUN_10M" --out_dir "$OUT/main"
$PYTHON src/plot_divergence.py --logs "$DIV_LOGS" --reported "$RUN_10M/logs" --out_dir "$OUT/main"

log "ablations → $OUT/ablations"
$PYTHON src/plot_ablations.py --abl "$ABL_1M" --main "$RUN_10M" --out_dir "$OUT/ablations"

log "small-scale study → $OUT/small_scale"
$PYTHON src/plot_small_scale.py --logs_dir "$RUN_1M" --out_dir "$OUT/small_scale"

if [ "${SPHERE:-0}" = 1 ]; then
  log "sphere (POS-balanced LDA, MSE vs energy) → $OUT/sphere"
  $PYTHON src/plot_sphere.py --npz "$SPHERE_NPZ" --no_probes --projection lda \
    --arms mse_topk energy_topk_K16b15 --kappa 100 --max_points 40000 --n_kde 300 --out_dir "$OUT/sphere"
  log "Figure 1 (annotated spheres, MSE top-k vs energy) → $OUT/sphere"
  $PYTHON src/plot_sphere_slide.py --npz "$SPHERE_NPZ" --hook --out "$OUT/sphere/fig_sphere_hook_annotated.png"
fi

log "images and text as the context leaves more open → $OUT/image"
$PYTHON src/plot_ambiguity.py --probe runs/image_in1k/probe.jsonl --out "$OUT/image/fig_ambiguity.png"

# the PDFs included by paper/*.tex, flat, for figure/ on Overleaf
mkdir -p "$OUT/overleaf"
for f in main/fig_main_delta main/fig_main_centroid main/fig_divergence \
         ablations/fig_abl_mechanism ablations/fig_abl_merge ablations/fig_abl_compute \
         small_scale/fig_small_dynamics small_scale/fig_small_centroid sphere/fig_sphere_hook_annotated image/fig_ambiguity; do
  [ -f "$OUT/$f.pdf" ] && cp "$OUT/$f.pdf" "$OUT/overleaf/"
done
log "PDFs for Overleaf: $OUT/overleaf/ ($(ls "$OUT/overleaf" | wc -l | tr -d ' ') files)"
