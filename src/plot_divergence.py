# plot_divergence.py
# ─────────────────────────────────────────────────────────────────────────────
# Appendix figure (paper/divergence_appendix.tex): the divergence of VICReg and Barlow Twins at 10M under
# the shared optimizer, from the logs of their original 30-epoch runs (no GPU).
#   fig_divergence.{pdf,png}   (a) gradient norm (log scale), (b) training loss relative to its value
#                              before the onset, (c) effective rank and (d) mean pairwise cosine of
#                              the sentence embeddings; dotted line = onset under the rule of
#                              divergence.py, hollow ring = the checkpoint reported in Table 1
# Drawn at the printed width (analyze_run.TEXT_W), Times New Roman, no figure title.
#
#   python src/plot_divergence.py --logs runs/vicreg_barlow_logs/original_8192_collapsed \
#       --reported runs/full_metric_10M/logs --out_dir results/paper_figures/main
# ─────────────────────────────────────────────────────────────────────────────

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from analyze_run import C1, C2, LW, MUTED, TEXT_W, finish, paper_grid, read_jsonl, style
from divergence import from_logs

RUNS = {"vicreg": ("VICReg", C1), "barlow_twins": ("Barlow Twins", C2)}


def smooth(y, w=20):
    """Running median over w logged steps (the raw gradient norm spans nine orders of magnitude)."""
    y = np.asarray(y, float)
    return np.array([np.median(y[max(0, i - w + 1):i + 1]) for i in range(len(y))])


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--logs", default="runs/vicreg_barlow_logs/original_8192_collapsed")
    p.add_argument("--reported", default="runs/full_metric_10M/logs", help="<arm>/divergence.json of the table")
    p.add_argument("--out_dir", default="results/paper_figures/main")
    args = p.parse_args()
    out = Path(args.out_dir)
    out.mkdir(parents=True, exist_ok=True)

    fig, axes = paper_grid(4, 4, width=TEXT_W, aspect=0.9, extra=0.45)
    for arm, (label, color) in RUNS.items():
        root = Path(args.logs) / arm
        train, diag = read_jsonl(root / "logs" / "train.jsonl"), read_jsonl(root / "logs" / "diag.jsonl")
        verdict = from_logs(root)                       # the rule, recomputed from the logs
        onset = verdict["onset_epoch"]
        rep = json.loads((Path(args.reported) / arm / "divergence.json").read_text())["report_epoch"]
        tr = [r for r in train if "grad_norm" in r]
        ep = np.array([r["epoch"] for r in tr])
        loss = np.array([r["loss"] for r in tr])
        before = np.median(loss[(ep > onset - 1) & (ep < onset)])
        de = np.array([r["epoch"] for r in diag])
        for ax, x, y in ((axes[0], ep, smooth([r["grad_norm"] for r in tr])), (axes[1], ep, smooth(loss) / before),
                         (axes[2], de, [r["backbone_sent/eff_rank"] for r in diag]),
                         (axes[3], de, [r["backbone_sent/cos"] for r in diag])):
            ax.plot(x, y, color=color, lw=LW, label=label)
            ax.axvline(onset, color=color, ls=":", lw=0.9)
        for ax, x, y in ((axes[2], de, [r["backbone_sent/eff_rank"] for r in diag]),
                         (axes[3], de, [r["backbone_sent/cos"] for r in diag])):
            i = int(np.argmin(np.abs(de - rep)))
            ax.scatter(de[i], y[i], s=40, facecolors="none", edgecolors=color, linewidths=1.0, zorder=4)
    axes[0].set_yscale("log")
    axes[3].set_ylim(0, 1.03)
    style(axes[0], "(a) Gradient norm", xlabel="epoch")
    style(axes[1], "(b) Loss, relative", xlabel="epoch")
    style(axes[2], "(c) Effective rank", xlabel="epoch")
    style(axes[3], "(d) Mean cosine", xlabel="epoch")
    finish(fig, out / "fig_divergence.png", legend_from=axes[0],
           note="dotted: onset under the divergence rule; hollow ring: checkpoint reported in the main table")
    print(f"saved {out}/fig_divergence.{{pdf,png}}")


if __name__ == "__main__":
    main()
