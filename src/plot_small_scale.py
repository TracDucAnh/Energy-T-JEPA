# plot_small_scale.py
# ─────────────────────────────────────────────────────────────────────────────
# Paper figures of the small-scale study (appendix, paper/small_scale_study.tex), from the logs only
# (no checkpoint, no GPU). The rows of its table: every baseline and the strongest configuration of
# each of our objectives.
#   fig_small_dynamics.{pdf,png}  GLUE average and POS over pretraining, and the sentence-embedding
#                                 effective rank and mean pairwise cosine (collapse diagnostics)
#   fig_small_centroid.{pdf,png}  centroid degeneracy over training, T-JEPA MSE vs Energy T-JEPA
#                                 (the more ambiguous half of the probes, as in the text)
# Drawn at the printed width (analyze_run.TEXT_W), Times New Roman, no figure title (the caption
# carries it).
#
#   python src/plot_small_scale.py --logs_dir runs/full_metric_1M          # <arm>/logs/*.jsonl or <arm>/*.jsonl
# ─────────────────────────────────────────────────────────────────────────────

from __future__ import annotations

import argparse
from pathlib import Path

from analyze_run import C1, C2, C3, C4, INK, LW, MS, MUTED, col, finish, paper_grid, read_jsonl, style
from collect_downstream import glue_avg

# arm → (label, color, line style, marker): colors by family as in analyze_scale.py
ARMS = {
    "bert_mlm":           ("BERT",                        C4, "-", "P"),
    "spanbert":           ("SpanBERT",                    C4, "--", "v"),
    "electra":            ("ELECTRA",                     C4, "-.", "h"),
    "d2v":                ("Data2vec",                    C3, "-", "D"),
    "bootbert":           ("BootBERT",                    C3, "--", "^"),
    "vicreg":             ("VICReg",                      MUTED, "-", "X"),
    "barlow_twins":       ("Barlow Twins",                MUTED, "--", "*"),
    "naive_tjepa":        ("Naive T-JEPA",                C2, ":", "x"),
    "mse_topk":           ("T-JEPA MSE top-$k$ (ours)",   C2, "-", "s"),
    "energy_topk_K16b15": ("Energy T-JEPA (ours)",        C1, "-", "o"),
}
CENTROID_ARMS = ["mse_topk", "energy_topk_K16b15"]


def logs_of(root: Path, arm: str, name: str) -> list[dict]:
    for p in (root / arm / "logs" / name, root / arm / name):
        if p.exists():
            return read_jsonl(p)
    return []


def draw(ax, arm, x, y, markers=False):
    label, color, ls, marker = ARMS[arm]
    ax.plot(x, y, ls, color=color, lw=LW, marker=marker if markers else None, ms=MS, label=label)


def fig_dynamics(root: Path, out: Path):
    fig, axes = paper_grid(4, 4, aspect=0.85, extra=0.75)
    untrained = None
    for arm in ARMS:
        down = sorted(logs_of(root, arm, "downstream.jsonl"), key=lambda r: r["epoch"])
        diag = logs_of(root, arm, "diag.jsonl")
        if down:
            draw(axes[0], arm, [r["epoch"] for r in down], [100 * glue_avg(r) for r in down], markers=True)
            draw(axes[1], arm, [r["epoch"] for r in down], [100 * r["pos/test_score"] for r in down], markers=True)
            untrained = untrained or next((r for r in down if r["epoch"] == 0), None)
        if arm == "bootbert":                       # legend columns by family: MLM · latent · joint + naive · ours
            axes[0].plot([], [], ls="", label=" ")
        for ax, key in ((axes[2], "backbone_sent/eff_rank"), (axes[3], "backbone_sent/cos")):
            x, y = col(diag, key)
            if x:
                draw(ax, arm, x, y)
    if untrained:                                   # the encoder every model starts from (legend entry)
        for ax, v in ((axes[0], glue_avg(untrained)), (axes[1], untrained["pos/test_score"])):
            ax.axhline(100 * v, color=INK, ls=":", lw=0.8, label="untrained encoder" if ax is axes[0] else None)
    style(axes[0], "(a) GLUE average", xlabel="epoch")
    style(axes[1], "(b) POS accuracy", xlabel="epoch")
    style(axes[2], "(c) Effective rank", xlabel="epoch")
    style(axes[3], "(d) Mean pairwise cosine", xlabel="epoch")
    axes[3].set_ylim(0, 1.03)
    finish(fig, out, legend_from=axes[0], ncol=4, spread=True)   # 11 entries spread over the width


def fig_centroid(root: Path, out: Path):
    fig, axes = paper_grid(3, 3, aspect=0.75, extra=0.45)
    for arm in CENTROID_ARMS:
        diag = logs_of(root, arm, "diag.jsonl")
        for ax, key in zip(axes, ("cd/centroid_gap_hi", "cd/sample_norm_hi", "cd/n_modes_hi")):
            x, y = col(diag, key)
            if x:
                draw(ax, arm, x, y)
    axes[0].axhline(0, color=MUTED, lw=0.8)
    axes[1].axhline(1, color=MUTED, ls=":", lw=0.8)
    style(axes[0], "(a) Centroid gap", xlabel="epoch")
    style(axes[1], "(b) Output norm / target norm", xlabel="epoch")
    style(axes[2], "(c) Completions covered", xlabel="epoch")
    finish(fig, out, legend_from=axes[0])


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--logs_dir", default="runs/full_metric_1M")
    p.add_argument("--out_dir", default=None, help="default: <logs_dir>/paper_figures")
    args = p.parse_args()
    root = Path(args.logs_dir)
    out = Path(args.out_dir or root / "paper_figures")
    out.mkdir(parents=True, exist_ok=True)
    fig_dynamics(root, out / "fig_small_dynamics.png")
    fig_centroid(root, out / "fig_small_centroid.png")
    print(f"saved in {out}: fig_small_dynamics.{{pdf,png}}, fig_small_centroid.{{pdf,png}}")


if __name__ == "__main__":
    main()
