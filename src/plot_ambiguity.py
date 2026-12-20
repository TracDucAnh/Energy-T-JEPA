# plot_ambiguity.py
# ─────────────────────────────────────────────────────────────────────────────
# The energy score as the context leaves more open, in both modalities (appendix app:image-exp, fig_ambiguity):
#   (a) images: I-JEPA ViT-S/16 on ImageNet-1K, linear-probe top-1 against the scale of the target blocks
#       (0.15-0.20 is the I-JEPA default), squared error and energy score (K = 16, beta = 1.5) with the same masks,
#       smooth L1 (the official I-JEPA loss) at the default scale; mean over the head seeds (runs/image_in1k)
#   (b) text: SQuAD F1 of the 10M models at 25% and 40% masked tokens (Table tab:full-10m, head seed 0)
#
#   python src/plot_ambiguity.py --probe runs/image_in1k/probe.jsonl --out results/paper_figures/image/fig_ambiguity.png
# ─────────────────────────────────────────────────────────────────────────────

from __future__ import annotations

import argparse
import json
from collections import defaultdict
from pathlib import Path

import numpy as np

from analyze_run import C1, C2, COL_W, LW, MS, MUTED, finish, paper_grid, style

SCALES = ["", "_s30", "_s40"]
SCALE_LABELS = ["15–20", "25–30", "35–40"]           # block area, % of the image (15-20: I-JEPA)
TEXT = {"mse": (16.4, 8.0), "energy": (17.6, 15.9)}        # SQuAD F1 at 25% / 40% (Table tab:full-10m)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--probe", default="runs/image_in1k/probe.jsonl")
    p.add_argument("--eval", default="linear")
    p.add_argument("--out", default="results/paper_figures/image/fig_ambiguity.png")
    args = p.parse_args()
    top1 = defaultdict(list)
    for line in open(args.probe):
        r = json.loads(line)
        if r["eval"] == args.eval:
            top1[r["arm"]].append(r["top1"])
    mean = {a: float(np.mean(v)) for a, v in top1.items()}

    fig, ax = paper_grid(2, 2, width=COL_W, aspect=0.95, extra=0.22)
    x = np.arange(len(SCALES))
    ax[0].plot(x, [mean[f"img_mse{s}"] for s in SCALES], "-s", color=C2, lw=LW, ms=MS + 0.5, label="squared error")
    ax[0].plot(x, [mean[f"img_energy{s}"] for s in SCALES], "-o", color=C1, lw=LW, ms=MS + 0.5, label="energy score")
    if "img_sl1" in mean:
        ax[0].plot([0], [mean["img_sl1"]], "^", color=MUTED, ms=MS + 1, label="smooth $\\ell_1$ (I-JEPA)")
    ax[0].set_xticks(x, SCALE_LABELS)
    ax[0].set_xlim(-0.4, len(SCALES) - 0.6)
    style(ax[0], "(a) Images: ImageNet-1K", xlabel="target block (% of image)", ylabel="linear top-1 (%)")

    xt = np.arange(2)
    ax[1].plot(xt, TEXT["mse"], "-s", color=C2, lw=LW, ms=MS + 0.5)
    ax[1].plot(xt, TEXT["energy"], "-o", color=C1, lw=LW, ms=MS + 0.5)
    ax[1].set_xticks(xt, ["25%", "40%"])
    ax[1].set_xlim(-0.4, 1.4)
    style(ax[1], "(b) Text: 10M sentences", xlabel="masked tokens", ylabel="SQuAD F1")
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    finish(fig, out, legend_from=ax[0], ncol=3)
    print({a: round(v, 2) for a, v in sorted(mean.items())}, "→", out)


if __name__ == "__main__":
    main()
