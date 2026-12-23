#!/usr/bin/env bash
# anonymize.sh
# ─────────────────────────────────────────────────────────────────────────────
# Refresh the anonymous release in ../anonymize (next to this repository) from this repository, then scan it for anything that
# identifies the authors. The release is its own git repository, pushed to GitHub and served through
# Anonymous GitHub (tools/ANONYMIZE.md). The English docs (README.md, docs/*.md of the release) are
# written by hand and are not touched. Override the folder with OUT=<path>.
#
#   bash tools/anonymize.sh            # sync code + figures, strip image metadata, scan
#   bash tools/anonymize.sh --check    # scan only
#   bash tools/anonymize.sh --zip      # sync + scan + ../energy_tjepa_code.zip (supplementary material)
#
# This script and tools/ANONYMIZE.md stay outside the release: the scan patterns below name the authors.
# ─────────────────────────────────────────────────────────────────────────────
set -euo pipefail
cd "$(dirname "$0")/.."   # the repository root
OUT=${OUT:-../anonymize}

# ── identifying strings: names, accounts, machines, local paths, own prior work, git history ──
PATTERNS=(
  'dinh' 'tracducanh' 'anhtracducdinh' 'gmail' '@[a-z0-9.-]+\.(com|edu|org|vn)'
  'croissant' '/Users/' '/home/[a-z]' 'MODAL_PROFILE=[a-z]'
  'paradox' 'ICLR 2027' 'under review' 'our previous' 'our prior'
  'commit `?[0-9a-f]{7}'
)
VI='[àáạảãâầấậẩẫăằắặẳẵèéẹẻẽêềếệểễìíịỉĩòóọỏõôồốộổỗơờớợởỡùúụủũưừứựửữỳýỵỷỹđĐ]'

# figures shown in README.md: <published name>=<source>
FIGURES=(
  banner.png=results/paper_figures/banner.png
  architecture.png=docs/ETJEPA.png
  fig_main_delta.png=results/paper_figures/main/fig_main_delta.png
  fig_main_centroid.png=results/paper_figures/main/fig_main_centroid.png
  fig_divergence.png=results/paper_figures/main/fig_divergence.png
  fig_abl_mechanism.png=results/paper_figures/ablations/fig_abl_mechanism.png
  fig_abl_merge.png=results/paper_figures/ablations/fig_abl_merge.png
  fig_abl_compute.png=results/paper_figures/ablations/fig_abl_compute.png
  fig_small_dynamics.png=results/full_metric_1M/paper_figures/fig_small_dynamics.png
  fig_small_centroid.png=results/full_metric_1M/paper_figures/fig_small_centroid.png
  fig_sphere.png=results/paper_figures/figures_pos/fig_sphere_global_lda_mse_energy.png
  fig_sphere_annotated.png=results/paper_figures/figures_pos/fig_sphere_annotated.png
  fig_cone.png=results/paper_figures/anisotropy/fig_cone.png
  fig_anisotropy.png=results/paper_figures/anisotropy/fig_anisotropy.png
  fig_uncertainty_scales.png=results/paper_figures/uncertainty/fig_uncertainty_scales.png
  threebody.gif=results/paper_figures/sphere_video/threebody.gif
)

# drop every PNG text / time / EXIF chunk (draw.io embeds its whole source, file name and browser in tEXt)
strip_png() {
  python3 - "$@" <<'EOF'
import struct, sys, zlib
for f in sys.argv[1:]:
    b = open(f, 'rb').read(); out = [b[:8]]; i = 8
    while i < len(b):
        n, = struct.unpack('>I', b[i:i + 4]); t = b[i + 4:i + 8]
        if t not in (b'tEXt', b'iTXt', b'zTXt', b'eXIf', b'tIME'):
            out.append(b[i:i + 12 + n])
        i += 12 + n
    open(f, 'wb').write(b''.join(out))
EOF
}

scan() {
  local bad=0 hits
  for p in "${PATTERNS[@]}"; do
    if hits=$(grep -rniIE --exclude-dir=.git "$p" "$OUT" 2>/dev/null); then echo "!! /$p/"; echo "$hits" | head -5; bad=1; fi
  done
  if hits=$(grep -rnIE --exclude-dir=.git "$VI" "$OUT" 2>/dev/null); then echo "!! Vietnamese text"; echo "$hits" | head -5; bad=1; fi
  # files that must never ship
  hits=$(find "$OUT" -path "$OUT/.git" -prune -o \( -name '.DS_Store' -o -name '__pycache__' -o -name '*.pt' \
           -o -name '*.tex' -o -name '*.ttf' -o -name '.env' -o -name '*.jsonl' -o -name 'run_info.txt' \) -print)
  [ -n "$hits" ] && { echo "!! files that must not ship:"; echo "$hits"; bad=1; }
  # image metadata: any text chunk left in a PNG, any author field in a PDF
  for f in $(find "$OUT" -path "$OUT/.git" -prune -o -name '*.png' -print); do
    grep -qaE 'tEXt|iTXt|zTXt|eXIf' "$f" && { echo "!! PNG metadata: $f"; bad=1; }
  done
  for f in $(find "$OUT" -path "$OUT/.git" -prune -o -name '*.pdf' -print); do
    grep -qa '/Author' "$f" && { echo "!! PDF author: $f"; bad=1; }
  done
  # commit identity of the release repository (Anonymous GitHub hides commits, but a zip or a mirror may not)
  if [ -d "$OUT/.git" ]; then
    # the neutral identity of tools/ANONYMIZE.md is fine; anything else is checked against the patterns
    ids=$(git -C "$OUT" log --format='%an <%ae>%n%cn <%ce>' 2>/dev/null | sort -u \
          | grep -vx 'Anonymous <anonymous@example.com>' || true)
    for p in "${PATTERNS[@]}"; do
      echo "$ids" | grep -qiE "$p" && { echo "!! commit identity: $ids"; bad=1; break; }
    done
  fi
  if [ $bad = 0 ]; then echo "scan: clean ($(find "$OUT" -path "$OUT/.git" -prune -o -type f -print | wc -l | tr -d ' ') files)"
  else echo "scan: FIX THE HITS ABOVE"; fi
  return $bad
}

if [ "${1:-}" != "--check" ]; then
  mkdir -p "$OUT/assets" "$OUT/modal_runs"
  # code: verbatim copies, no logic change
  # src/image: the official I-JEPA code; its LICENSE and README stay, Meta's repository-governance files do not
  rsync -a --delete --delete-excluded --exclude '__pycache__' --exclude '.DS_Store' \
    --exclude 'image/CODE_OF_CONDUCT.md' --exclude 'image/CONTRIBUTING.md' src/ "$OUT/src/"
  rsync -a --delete --exclude '.DS_Store' configs/ "$OUT/configs/"
  rsync -a --delete --exclude '.DS_Store' scripts/ "$OUT/scripts/"
  cp requirements.txt "$OUT/"
  # Modal launcher: only the account profile in the header comment changes
  sed -E 's/MODAL_PROFILE=[A-Za-z0-9_-]+/MODAL_PROFILE=<your-profile>/' modal_runs/app.py > "$OUT/modal_runs/app.py"
  for pair in "${FIGURES[@]}"; do
    src=${pair#*=}; dst=$OUT/assets/${pair%%=*}
    if [ -f "$src" ]; then cp "$src" "$dst"; else echo "missing figure: $src (kept the old copy)"; fi
  done
  strip_png "$OUT"/assets/*.png
  # project page (static site for GitHub Pages): verbatim copy, PNG metadata stripped
  rsync -a --delete --exclude '.DS_Store' project_page/ "$OUT/project_page/"
  mkdir -p "$OUT/.github/workflows"; cp tools/pages.yml "$OUT/.github/workflows/pages.yml"
  strip_png "$OUT"/project_page/static/*.png
  echo "synced src/ configs/ scripts/ requirements.txt modal_runs/app.py assets/ project_page/ → $OUT/"
fi

scan

if [ "${1:-}" = "--zip" ]; then
  zipf=$(cd "$OUT/.." && pwd)/energy_tjepa_code.zip
  rm -f "$zipf"
  # -X: no extra file attributes (uid/gid, macOS resource forks)
  (cd "$OUT" && zip -qrX "$zipf" . -x '.git/*' -x '*.DS_Store' -x '__MACOSX/*')
  echo "→ $zipf ($(du -h "$zipf" | cut -f1))"
fi
