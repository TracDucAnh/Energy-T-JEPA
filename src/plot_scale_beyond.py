# plot_scale_beyond.py
# ─────────────────────────────────────────────────────────────────────────────
# Repeated against fresh data at equal steps (run_scale_beyond.sh): the 10M × 30-epoch run against the
# 100M × 3-epoch run, which share the steps and the learning-rate and EMA schedules, so epochs 10/20/30
# of the first end where epochs 1/2/3 of the second end. Four panels against optimizer steps:
#   (a) GLUE average and (b) SQuAD F1 of the frozen encoders (linear head of seed 0, as logged);
#   (c) mean cosine of the sentence embeddings (training diagnostics; 0.95 = the divergence rule);
#   (d) centroid gap on the ambiguous half of the probes (> 0: the output sits at the centroid).
#
#   python src/plot_scale_beyond.py --r10 runs/full_metric_10M --r100 results/scale_beyond_100M_ep3 \
#       --onset 164000 --out results/scale_beyond_100M_ep3/fig_scale_beyond.png
#   → fig_scale_beyond.{png,pdf} (paper: figure/fig_scale_beyond.pdf, Appendix app:scale-beyond)
# ─────────────────────────────────────────────────────────────────────────────

from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib.pyplot as plt

from analyze_run import C1, C2, GRID, LW, MS, MUTED, TEXT_W, finish, paper_grid, style
from collect_downstream import glue_avg

ARMS = [("energy_topk_K16b15", "Energy T-JEPA", C1, "o"), ("mse_topk", "T-JEPA MSE top-$k$", C2, "s"),
        ("bert_mlm", "BERT", MUTED, "^")]
RUNS = [("100M", "-", "100M × 3 epochs (fresh data)"), ("10M", "--", "10M × 30 epochs (repeated data)")]


def jsonl(path: Path) -> list[dict]:
    return [json.loads(line) for line in open(path) if line.strip()] if path.exists() else []


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--r10", required=True, help="run dir of the 10M × 30-epoch study (with logs/<arm>/)")
    p.add_argument("--r100", required=True, help="run dir of the 100M × 3-epoch study (with logs/<arm>/)")
    p.add_argument("--onset", type=int, default=None, help="divergence onset of BERT at 100M (step)")
    p.add_argument("--out", required=True)
    args = p.parse_args()
    runs = {"10M": Path(args.r10) / "logs", "100M": Path(args.r100) / "logs"}

    fig, axes = paper_grid(4, 4, width=TEXT_W, aspect=0.95, extra=0.35)
    a_glue, a_squad, a_cos, a_gap = axes
    for arm, _, color, marker in ARMS:
        for tag, ls, _ in RUNS:
            down = sorted(jsonl(runs[tag] / arm / "downstream.jsonl"), key=lambda r: r["step"])
            diag = sorted(jsonl(runs[tag] / arm / "diag.jsonl"), key=lambda r: r["step"])
            kw = dict(color=color, ls=ls, lw=LW, alpha=1.0 if ls == "-" else 0.75)
            if down:
                x = [r["step"] / 1e3 for r in down]
                g = [(xi, 100 * glue_avg(r)) for xi, r in zip(x, down) if r["step"] > 0]   # epoch 0: untrained, 55.8
                a_glue.plot(*zip(*g), marker=marker, ms=MS,
                            mfc=color if ls == "-" else "white", **kw)
                a_squad.plot(x, [100 * r["squad/test_score"] for r in down], marker=marker, ms=MS,
                             mfc=color if ls == "-" else "white", **kw)
            if diag:
                x = [r["step"] / 1e3 for r in diag]
                a_cos.plot(x, [r["backbone_sent/cos"] for r in diag], **kw)
                gap = [(r["step"] / 1e3, r["cd/centroid_gap_hi"]) for r in diag
                       if isinstance(r.get("cd/centroid_gap_hi"), (int, float))]
                if gap:
                    a_gap.plot(*zip(*gap), **kw)

    if args.onset:
        for ax in (a_glue, a_squad, a_cos):
            ax.axvline(args.onset / 1e3, color=MUTED, lw=0.8, ls=":", zorder=0)
        a_cos.annotate("BERT onset\n(100M)", (args.onset / 1e3, 0.30), xytext=(3, 0), textcoords="offset points",
                       ha="left", va="bottom", fontsize=7, color=MUTED)
    a_cos.axhline(0.95, color=MUTED, lw=0.8, ls=":", zorder=0)
    a_cos.annotate("rule: 0.95", (5, 0.95), xytext=(0, 3), textcoords="offset points", fontsize=7, color=MUTED)
    a_gap.axhline(0.0, color=GRID, lw=1.0, zorder=0)

    style(a_glue, "(a) GLUE average", xlabel="steps (k)", ylabel="frozen, ×100")
    style(a_squad, "(b) SQuAD v1.1 F1", xlabel="steps (k)", ylabel="frozen, ×100")
    style(a_cos, "(c) Sentence cosine", xlabel="steps (k)")
    style(a_gap, "(d) Centroid gap", xlabel="steps (k)")
    a_cos.set_ylim(0.25, 1.0)

    for _, name, color, marker in ARMS:                       # legend: models by color, data by line style
        a_glue.plot([], [], color=color, marker=marker, ms=MS, lw=LW, label=name)
    for _, ls, label in RUNS:
        a_glue.plot([], [], color="black", ls=ls, lw=LW, label=label)
    finish(fig, args.out, legend_from=a_glue, ncol=5, columnspacing=1.0, handlelength=1.8)


if __name__ == "__main__":
    main()
