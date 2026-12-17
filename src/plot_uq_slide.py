# plot_uq_slide.py
# ─────────────────────────────────────────────────────────────────────────────
# Energy T-JEPA against BERT on the ambiguous half of the uncertainty probes, for a 16:9 slide:
#   (a) where the probes fall: share of probes per confidence bin
#   (b) overconfidence: confidence minus accuracy per bin (points), bins with at least 20 probes
# Reads the reliability bins written by uncertainty.py analyze (metrics.json, seed 0).
#
#   python src/plot_uq_slide.py --metrics results/uncertainty_1M/metrics.json --out slide/figures/fig_uq_bert.pdf
# ─────────────────────────────────────────────────────────────────────────────

from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

from analyze_run import INK, MUTED

ARMS = {"energy_topk_K16b15": ("Energy T-JEPA", "#2A78D6"), "bert_mlm": ("BERT", "#6B6A64")}
MIN_N = 20


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--metrics", required=True)
    p.add_argument("--out", required=True)
    args = p.parse_args()
    m = json.load(open(args.metrics))
    m = m[0] if isinstance(m, list) else m
    rel = {a: np.array(m["reliability"][a], dtype=float) for a in ARMS}       # rows: bin, conf, acc, n

    rc = {"font.size": 12, "axes.titlesize": 13, "axes.labelsize": 12, "xtick.labelsize": 11, "ytick.labelsize": 11,
          "axes.spines.top": False, "axes.spines.right": False, "axes.edgecolor": MUTED, "xtick.color": INK,
          "ytick.color": INK, "axes.labelcolor": INK}
    with plt.rc_context(rc):
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10.5, 3.4), gridspec_kw={"wspace": 0.28})
        w = 0.04
        for i, (a, (name, c)) in enumerate(ARMS.items()):
            r = rel[a]
            share = 100 * r[:, 3] / r[:, 3].sum()
            x = (r[:, 0] + 0.5) / 10 + (i - 0.5) * (w + 0.004)
            ax1.bar(x, share, width=w, color=c, label=name)
        ax1.set_xlim(0, 1)
        ax1.set_xlabel("confidence (most probable completion)")
        ax1.set_ylabel("share of probes (%)")
        ax1.set_title("(a) Where the probes fall", loc="left", color=INK)
        ax1.legend(frameon=False, loc="upper right")
        ax1.grid(axis="y", color="#e4e3df", lw=0.6)
        ax1.set_axisbelow(True)

        ax2.axvspan(0.3, 0.6, color="#f1f0ec", lw=0)
        ax2.axhline(0, color=MUTED, lw=1, ls=":")
        for a, (name, c) in ARMS.items():
            share = rel[a][:, 3] / rel[a][:, 3].sum()
            keep = rel[a][:, 3] >= MIN_N
            r, share = rel[a][keep], share[keep]
            gap = 100 * (r[:, 1] - r[:, 2])
            ax2.plot(r[:, 1], gap, "-", color=c, lw=2, label=name)
            ax2.scatter(r[:, 1], gap, s=900 * share + 15, color=c, edgecolor="white", lw=1.5, zorder=3)   # area ∝ share
            ax2.annotate(name, (r[-1, 1], gap[-1]), xytext=(6, 0), textcoords="offset points", va="center",
                         fontsize=11, color=INK)
        ax2.set_xlim(0, 1.12)
        ax2.set_xticks([0, 0.25, 0.5, 0.75, 1])
        ax2.set_xlabel("confidence")
        ax2.set_ylabel("confidence $-$ accuracy (points)")
        ax2.set_title("(b) Overconfidence (dot area = share of probes)", loc="left", color=INK)
        ax2.text(0.45, ax2.get_ylim()[1] * 0.92, "60% of BERT's probes", ha="center", va="top", fontsize=10, color=MUTED)
        ax2.grid(axis="y", color="#e4e3df", lw=0.6)
        ax2.set_axisbelow(True)

        out = Path(args.out)
        out.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(out, bbox_inches="tight")
        fig.savefig(out.with_suffix(".png"), dpi=200, bbox_inches="tight")
    print(f"→ {out}")


if __name__ == "__main__":
    main()
