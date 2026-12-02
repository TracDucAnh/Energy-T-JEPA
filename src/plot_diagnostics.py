# plot_diagnostics.py
# ─────────────────────────────────────────────────────────────────────────────
# Plot loss, collapse diagnostics and downstream accuracy over time for one or
# more runs (color = run, line style = metric inside a panel).
#
#   python src/plot_diagnostics.py runs/ema runs/ema_beta2 --out diagnostics.png
# ─────────────────────────────────────────────────────────────────────────────

from __future__ import annotations

import argparse
import json
from pathlib import Path

from analyze_run import METRIC_NAMES, TASK_NAMES, score, tasks_in
from analyze_run import chance as chance_of

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

RUN_COLORS = ["#2a78d6", "#eb6834", "#1baf7a", "#eda100"]   # fixed categorical order
INK, MUTED, GRID = "#1f1f1e", "#6b6a64", "#e4e3dd"


def read_jsonl(path: Path) -> list[dict]:
    if not path.exists():
        return []
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()]


def series(records, x, key):
    pts = [(r[x], r[key]) for r in records if r.get(key) is not None]
    return [p[0] for p in pts], [p[1] for p in pts]


# (title, source, [(key, label, linestyle)], log_y)
PANELS = [
    ("Energy score", "train+val", [("energy_score", "train", "-"), ("val/energy_score", "val", "--")], False),
    ("Sample dispersion  E d(X,X′) / E d(X,z*)", "diag", [("diag/disp_ratio", "", "-")], False),
    ("Normalized effective rank", "diag", [("target_tok/norm_rank", "target tokens", "-"),
                                           ("backbone_sent/norm_rank", "sentences", "--")], False),
    ("Participation ratio", "diag", [("target_tok/pr", "target tokens", "-"),
                                     ("backbone_sent/pr", "sentences", "--")], True),
    ("Std of L2-normalized emb. × √D  (→0 = collapse)", "diag", [("target_tok/std", "target tokens", "-"),
                                                                ("backbone_sent/std", "sentences", "--")], False),
    ("Mean pairwise cosine  (→1 = collapse)", "diag", [("target_tok/cos", "target tokens", "-"),
                                                       ("backbone_sent/cos", "sentences", "--")], False),
    ("Normalized effective rank", "diag", [("target_tok/norm_rank", "target tokens", "-"),
                                           ("backbone_sent/norm_rank", "sentences", "--")], False),
    ("Gradient norm", "train", [("grad_norm", "", "-")], True),
]


def style(ax, title, xlabel):
    ax.set_title(title, fontsize=10, color=INK, loc="left")
    ax.set_xlabel(xlabel, fontsize=8, color=MUTED)
    ax.grid(True, color=GRID, linewidth=0.6)
    ax.tick_params(colors=MUTED, labelsize=8)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color(GRID)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("runs", nargs="+")
    p.add_argument("--out", default="diagnostics.png")
    args = p.parse_args()

    runs = []
    for i, r in enumerate(args.runs):
        logs = Path(r) / "logs"
        runs.append(dict(name=Path(r).name, color=RUN_COLORS[i % len(RUN_COLORS)],
                         train=read_jsonl(logs / "train.jsonl"), val=read_jsonl(logs / "val.jsonl"),
                         diag=read_jsonl(logs / "diag.jsonl"), down=read_jsonl(logs / "downstream.jsonl")))

    present = {t for run in runs for rec in run["down"] for t in tasks_in(rec)}
    tasks = [t for t in TASK_NAMES if t in present]
    n = len(PANELS) + len(tasks)
    cols = 4
    rows = -(-n // cols)
    fig, axes = plt.subplots(rows, cols, figsize=(4.2 * cols, 3.2 * rows), squeeze=False)
    axes = axes.ravel()

    for ax, (title, source, metrics, log_y) in zip(axes, PANELS):
        for run in runs:
            for key, label, ls in metrics:
                recs = run["val"] if key.startswith("val/") else run["train" if source.startswith("train") else "diag"]
                xs, ys = series(recs, "epoch", key)
                if xs:
                    name = f"{run['name']} {label}".strip()
                    ax.plot(xs, ys, ls, color=run["color"], linewidth=1.6, label=name,
                            marker="o" if key.startswith("val/") else None, markersize=4)
        if log_y:
            ax.set_yscale("log")
        style(ax, title, "epoch")
        if ax.lines:
            ax.legend(fontsize=7, frameon=False, labelcolor=INK)

    for ax, task in zip(axes[len(PANELS):], tasks):
        for run in runs:
            recs = [d for d in run["down"] if score(d, task) is not None]
            xs, ys = [d["epoch"] for d in recs], [score(d, task) for d in recs]
            if xs:
                ax.plot(xs, ys, "-", color=run["color"], linewidth=1.6, marker="o", markersize=5,
                        label=run["name"])
                ax.annotate(f"{ys[-1]:.3f}", (xs[-1], ys[-1]), textcoords="offset points",
                            xytext=(4, 0), fontsize=7, color=INK, va="center")
        chance = next((chance_of(r, task) for run in runs for r in run["down"]
                       if chance_of(r, task) is not None), None)
        if chance is not None:
            ax.axhline(chance, color=MUTED, linewidth=1.0, linestyle=":", label=f"chance {chance:.3f}")
        style(ax, f"Downstream {TASK_NAMES[task]} — frozen backbone, {METRIC_NAMES[task]}", "pretraining epoch")
        if ax.lines:
            ax.legend(fontsize=7, frameon=False, labelcolor=INK)

    for ax in axes[n:]:
        ax.set_visible(False)
    fig.tight_layout()
    fig.savefig(args.out, dpi=130, facecolor="white")
    print(f"saved {args.out}")


if __name__ == "__main__":
    main()
