# plot_training_loss.py
# ─────────────────────────────────────────────────────────────────────────────
# Training curves of BERT, T-JEPA MSE top-k and Energy T-JEPA at 1M × 50, 10M × 30 and 100M × 3 epochs
# (the last two share 293k steps and the schedules). Six panels against optimizer steps:
#   (a–c) training loss of each objective (mean over 1k steps; BERT over 200 steps, to keep its spikes);
#         the latent losses are not comparable across scales or with BERT: their targets move (EMA);
#   (d) BERT held-out MLM loss and (e) accuracy, once per epoch (fixed masks);
#   (f) BERT mean sentence cosine (training diagnostics), 0.95 = the divergence rule; vertical lines: onsets of BERT's loss spikes.
#
#   python src/plot_training_loss.py --r1 runs/full_metric_1M --r10 runs/full_metric_10M \
#       --r100 results/scale_beyond_100M_ep3 --out results/paper_figures/fig_training_loss.png
# ─────────────────────────────────────────────────────────────────────────────

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
from matplotlib.colors import to_rgb

from analyze_run import C1, C2, LW, MUTED, TEXT_W, finish, paper_grid, style

ARMS = [("bert_mlm", "BERT: MLM cross-entropy", MUTED), ("mse_topk", "MSE top-$k$: squared error", C2),
        ("energy_topk_K16b15", "Energy T-JEPA: energy score", C1)]
SCALES = [("1M", ":", 0.42, "1M × 50 epochs"), ("10M", "--", 0.7, "10M × 30 epochs"),
          ("100M", "-", 1.0, "100M × 3 epochs")]
BERT_SHADES = {"1M": "#b3b1a9", "10M": "#7a7870", "100M": "#1f1f1e"}   # one gray ramp, well-separated steps


def jsonl(path: Path) -> list[dict]:
    return [json.loads(line) for line in open(path) if line.strip()] if path.exists() else []


def shade(color: str, k: float):
    """k = 1: the color; smaller k: mixed toward white (lighter = less data)."""
    return tuple(1 - k * (1 - c) for c in to_rgb(color))


def smooth(y: np.ndarray, n: int) -> np.ndarray:
    c = np.cumsum(np.insert(y, 0, 0.0))
    out = (c[n:] - c[:-n]) / n
    return np.concatenate([np.full(n - 1, np.nan), out])


def spikes(rows: list[dict], jump: float = 0.25) -> list[int]:
    """Onsets of loss spikes: log points above the median of the previous 20 by > jump; hits within
    5k steps of the previous hit belong to the same spike (its aftershocks)."""
    loss = np.array([r["loss"] for r in rows])
    hits = [rows[i]["step"] for i in range(20, len(rows)) if loss[i] > np.median(loss[i - 20:i]) + jump]
    return [s for i, s in enumerate(hits) if i == 0 or s - hits[i - 1] > 5000]


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--r1", required=True)
    p.add_argument("--r10", required=True)
    p.add_argument("--r100", required=True)
    p.add_argument("--out", required=True)
    args = p.parse_args()
    runs = {"1M": Path(args.r1) / "logs", "10M": Path(args.r10) / "logs", "100M": Path(args.r100) / "logs"}

    fig, axes = paper_grid(6, 3, width=TEXT_W, aspect=0.72, extra=0.3)
    a_loss, (a_vl, a_va, a_cos) = axes[:3], axes[3:]
    for ax, (arm, title, color) in zip(a_loss, ARMS):
        for tag, ls, k, label in SCALES:
            rows = sorted(jsonl(runs[tag] / arm / "train.jsonl"), key=lambda r: r["step"])
            x = np.array([r["step"] for r in rows]) / 1e3
            y = np.array([r["loss"] for r in rows])
            c = BERT_SHADES[tag] if arm == "bert_mlm" else shade(color, k)
            n = 4 if arm == "bert_mlm" else 20          # BERT: 200 steps, so that its spikes keep their height
            ax.plot(x, smooth(y, n), color=c, ls=ls, lw=LW, zorder=3 if tag == "100M" else 2, label=label)
        style(ax, f"({'abc'[ARMS.index((arm, title, color))]}) {title}", xlabel="steps (k)",
              ylabel="training loss" if arm == "bert_mlm" else None)
    a_loss[0].set_ylim(1.9, 4.6)

    for tag, ls, k, label in SCALES:
        c = BERT_SHADES[tag]
        val = sorted(jsonl(runs[tag] / "bert_mlm" / "val.jsonl"), key=lambda r: r["step"])
        x = [r["step"] / 1e3 for r in val]
        mk = dict(marker="o", ms=2.2 if len(val) > 10 else 3.5, mfc=c, mec=c)
        a_vl.plot(x, [r["val/loss"] for r in val], color=c, ls=ls, lw=LW, **mk, label=label)
        a_va.plot(x, [100 * r["val/mlm_acc"] for r in val], color=c, ls=ls, lw=LW, **mk)
        diag = sorted(jsonl(runs[tag] / "bert_mlm" / "diag.jsonl"), key=lambda r: r["step"])
        a_cos.plot([r["step"] / 1e3 for r in diag], [r["backbone_sent/cos"] for r in diag], color=c, ls=ls, lw=LW)
        on = [s / 1e3 for s in spikes(sorted(jsonl(runs[tag] / "bert_mlm" / "train.jsonl"), key=lambda r: r["step"]))]
        if on:                                             # direct labels: which scale each spike belongs to
            a_loss[0].plot(on, [4.38] * len(on), ls="none", marker="v", ms=4, color=c, mec="white", mew=0.5, zorder=4)
            a_loss[0].annotate(f"{tag} spike" + ("s" if len(on) > 1 else ""),   # 10M a row lower, clear of 100M
                               (max(on) + 6, 4.1 if tag == "10M" else 4.38), va="center", fontsize=7, color=c)
            for s in on:
                a_cos.axvline(s, color=c, ls=ls, lw=0.7, zorder=0)
            a_cos.annotate(f"{tag} spike" + ("s" if len(on) > 1 else ""),
                           (max(on) + 4, 0.43 if tag == "10M" else 0.32), fontsize=7, color=c)
    a_cos.set_ylim(0.3, 1.0)
    a_cos.axhline(0.95, color=MUTED, lw=0.8, ls=":", zorder=0)
    a_cos.annotate("rule: 0.95", (85, 0.95), xytext=(0, -9), textcoords="offset points", fontsize=7, color=MUTED)
    style(a_vl, "(d) BERT held-out MLM loss", xlabel="steps (k)", ylabel="per epoch")
    style(a_va, "(e) BERT held-out MLM accuracy (%)", xlabel="steps (k)")
    style(a_cos, "(f) BERT sentence cosine", xlabel="steps (k)")

    finish(fig, args.out, legend_from=a_loss[0], ncol=3, handlelength=2.6)


if __name__ == "__main__":
    main()
