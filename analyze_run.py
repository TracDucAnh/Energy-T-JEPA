# analyze_run.py
# ─────────────────────────────────────────────────────────────────────────────
# Figures + summary for ONE finished run:
#   fig_loss.png            pretraining loss over time (+ its components, optimisation)
#   fig_downstream.png      frozen-backbone accuracy over pretraining epochs
#   fig_representation.png  collapse / representation diagnostics over time
#
#   python analyze_run.py runs/ema --out_dir runs/ema/figures
# ─────────────────────────────────────────────────────────────────────────────

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import yaml

C1, C2, C3, C4 = "#2a78d6", "#eb6834", "#1baf7a", "#eda100"   # fixed categorical order
INK, MUTED, GRID, SHADE = "#1f1f1e", "#6b6a64", "#e4e3dd", "#f3f2ee"
TASK_COLORS = {"sst2": C1, "ag_news": C2, "snli": C3}
TASK_NAMES = {"sst2": "SST-2", "ag_news": "AG News", "snli": "SNLI"}
NOISE_ES = math.sqrt(2) / 2    # ES when targets and samples are independent N(0, I) noise (β = 1)


def read_jsonl(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()]


def col(recs, key):
    return [r["epoch"] for r in recs if key in r], [r[key] for r in recs if key in r]


def smooth(ys, alpha=0.1):
    out, s = [], ys[0]
    for y in ys:
        s = alpha * y + (1 - alpha) * s
        out.append(s)
    return out


def style(ax, title, xlabel="pretraining epoch", ylabel=None, warmup=None):
    ax.set_title(title, fontsize=10, color=INK, loc="left")
    ax.set_xlabel(xlabel, fontsize=8, color=MUTED)
    if ylabel:
        ax.set_ylabel(ylabel, fontsize=8, color=MUTED)
    if warmup:
        ax.axvspan(0, warmup, color=SHADE, zorder=0, lw=0)
    ax.grid(True, color=GRID, linewidth=0.6)
    ax.tick_params(colors=MUTED, labelsize=8)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color(GRID)


def legend(ax, **kw):
    ax.legend(fontsize=7.5, frameon=False, labelcolor=INK, **kw)


def end_label(ax, x, y, text, dy=0):
    """Direct label at the end of a line, in text ink (never the series color)."""
    ax.annotate(text, (x, y), textcoords="offset points", xytext=(5, dy), fontsize=7.5, color=INK, va="center")


# ── figure 1: loss ────────────────────────────────────────────────────────────

def fig_loss(train, val, warmup, out):
    fig, axes = plt.subplots(2, 3, figsize=(15, 7.6))
    a = axes.ravel()

    x, y = col(train, "energy_score")
    a[0].plot(x, y, color=C1, lw=0.6, alpha=0.3)
    a[0].plot(x, smooth(y), color=C1, lw=1.8, label="train (EMA-smoothed)")
    xv, yv = col(val, "val/energy_score")
    a[0].plot(xv, yv, "o-", color=C2, lw=1.4, ms=3.5, label="val (fixed masks & noise)")
    a[0].axhline(NOISE_ES, color=MUTED, ls=":", lw=1)
    a[0].text(29.5, NOISE_ES + 0.01, "pure-noise level √2/2", fontsize=7.5, color=MUTED, ha="right", va="bottom")
    end_label(a[0], xv[-1], yv[-1], f"{yv[-1]:.3f}")
    style(a[0], "Energy score (lower = better; targets move, so not monotone)", warmup=warmup)
    legend(a[0], loc="lower right")

    xa, ya = col(val, "val/attraction")
    xp, yp = col(val, "val/pair")
    a[1].plot(xa, ya, "o-", color=C1, lw=1.6, ms=3, label="attraction  E d(X, z*)")
    a[1].plot(xp, yp, "o-", color=C3, lw=1.6, ms=3, label="pair spread  E d(X, X′)")
    style(a[1], "Energy-score terms (val): ES = attraction − ½ · pair", ylabel="RMS distance", warmup=warmup)
    legend(a[1], loc="lower right")

    xc, yc = col(val, "val/pred_cos")
    a[2].plot(xc, yc, "o-", color=C1, lw=1.6, ms=3)
    end_label(a[2], xc[-1], yc[-1], f"{yc[-1]:.3f}")
    style(a[2], "cos(mean of K samples, target)  (val)", warmup=warmup)

    xd, yd = col(val, "val/disp_ratio")
    a[3].plot(xd, yd, "o-", color=C1, lw=1.6, ms=3)
    a[3].axhline(1.0, color=MUTED, ls=":", lw=1)
    a[3].text(29.5, 1.0, "calibrated (F = P)", fontsize=7.5, color=MUTED, ha="right", va="bottom")
    a[3].set_ylim(min(yd) - 0.05, 1.05)
    style(a[3], "Dispersion ratio E d(X,X′) / E d(X,z*)  (→0 = ignores ε)", warmup=warmup)

    xg, yg = col(train, "grad_norm")
    a[4].plot(xg, yg, color=C1, lw=0.8)
    a[4].set_yscale("log")
    style(a[4], "Gradient norm (before clipping at 1.0)", warmup=warmup)

    xl, yl = col(train, "lr")
    a[5].plot(xl, yl, color=C1, lw=1.6)
    style(a[5], "Learning rate (warmup shaded)", warmup=warmup)

    fig.suptitle("Energy T-JEPA [ema] — pretraining loss over time", fontsize=12, color=INK, x=0.01, ha="left")
    fig.tight_layout()
    fig.savefig(out, dpi=140, facecolor="white")
    plt.close(fig)


# ── figure 2: downstream ──────────────────────────────────────────────────────

def fig_downstream(down, tasks, test_sizes, out):
    fig, axes = plt.subplots(1, 2, figsize=(13, 4.6))
    ax, bx = axes
    base = down[0]
    for t in tasks:
        xs = [d["epoch"] for d in down]
        ys = [d[f"{t}/test_acc"] for d in down]
        c = TASK_COLORS[t]
        ax.plot(xs, ys, "o-", color=c, lw=1.8, ms=5, label=TASK_NAMES[t])
        ax.axhline(base[f"{t}/chance_acc"], color=c, ls=":", lw=1, alpha=0.8)
        end_label(ax, xs[-1], ys[-1], f"{TASK_NAMES[t]} {ys[-1]:.3f}")
        ax.text(0.3, base[f"{t}/chance_acc"] + 0.005, f"chance {TASK_NAMES[t]} {base[f'{t}/chance_acc']:.3f}",
                fontsize=7, color=MUTED, va="bottom")

        gains = [100 * (y - ys[0]) for y in ys]
        n = test_sizes.get(t)
        err = [100 * 1.96 * math.sqrt(y * (1 - y) / n) for y in ys] if n else None
        bx.errorbar(xs, gains, yerr=err, fmt="o-", color=c, lw=1.8, ms=5, capsize=3, label=TASK_NAMES[t])
        end_label(bx, xs[-1], gains[-1], f"+{gains[-1]:.1f}")
    ax.set_xlim(-1, 34)
    bx.set_xlim(-1, 33)
    bx.axhline(0, color=MUTED, lw=1)
    style(ax, "Test accuracy — frozen backbone + linear probe (dotted = chance)")
    style(bx, "Gain over random-init backbone (epoch 0); bars = 95% CI of each accuracy", ylabel="accuracy points")
    legend(ax, loc="center right")
    legend(bx, loc="upper left")
    fig.tight_layout()
    fig.savefig(out, dpi=140, facecolor="white")
    plt.close(fig)


# ── figure 3: representation ──────────────────────────────────────────────────

def fig_representation(diag, down, tasks, warmup, out):
    fig, axes = plt.subplots(2, 3, figsize=(15, 7.6))
    a = axes.ravel()
    series = [("target_tok", "target tokens (loss space)", C1), ("context_tok", "context-encoder tokens", C4),
              ("backbone_tok", "backbone tokens", C3), ("backbone_sent", "sentences (mean-pool)", C2)]

    for prefix, label, c in series:
        x, y = col(diag, f"{prefix}/norm_rank")
        if x:
            a[0].plot(x, y, color=c, lw=1.6, label=label)
    style(a[0], "Normalized effective rank (exp-entropy / D)", warmup=warmup)
    legend(a[0], loc="lower right")

    for prefix, label, c in (series[0], series[3]):
        x, y = col(diag, f"{prefix}/pr")
        a[1].plot(x, y, color=c, lw=1.6, label=label)
        end_label(a[1], x[-1], y[-1], f"{y[-1]:.0f}")
    style(a[1], "Participation ratio (# dims carrying variance)", warmup=warmup)
    legend(a[1], loc="lower right")

    for prefix, label, c in (series[0], series[3]):
        x, y = col(diag, f"{prefix}/std")
        a[2].plot(x, y, color=c, lw=1.6, label=label)
    a[2].set_ylim(0, 1.05)
    style(a[2], "Std of L2-normalized embeddings × √D  (→0 = collapse)", warmup=warmup)
    legend(a[2], loc="lower right")

    for prefix, label, c in (series[0], series[3]):
        x, y = col(diag, f"{prefix}/cos")
        a[3].plot(x, y, color=c, lw=1.6, label=label)
    a[3].set_ylim(0, 1.0)
    style(a[3], "Mean cosine between random pairs  (→1 = collapse)", warmup=warmup)
    legend(a[3], loc="upper right")

    x, y = col(diag, "target_tok/sigreg_stat")
    a[4].plot(x, y, color=C1, lw=1.6)
    a[4].set_yscale("log")
    style(a[4], "SIGReg statistic of target marginal (higher = less Gaussian)", warmup=warmup)

    pr = {round(r["epoch"]): r["backbone_sent/pr"] for r in diag}
    for t in tasks:
        pts = [(pr[d["epoch"]], d[f"{t}/test_acc"]) for d in down if d["epoch"] in pr]
        a[5].plot([p[0] for p in pts], [p[1] for p in pts], "o-", color=TASK_COLORS[t], lw=1.2, ms=5,
                  label=TASK_NAMES[t])
        for (px, py), d in zip(pts, down):
            a[5].annotate(f"ep{d['epoch']}", (px, py), textcoords="offset points", xytext=(4, -9),
                          fontsize=6.5, color=MUTED)
    style(a[5], "Downstream accuracy vs sentence participation ratio",
          xlabel="sentence participation ratio at eval epoch")
    legend(a[5], loc="upper left")

    fig.suptitle("Energy T-JEPA [ema] — representation & collapse diagnostics (eval mode, 2048 fixed val sentences)",
                 fontsize=12, color=INK, x=0.01, ha="left")
    fig.tight_layout()
    fig.savefig(out, dpi=140, facecolor="white")
    plt.close(fig)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("run_dir")
    p.add_argument("--out_dir", default=None)
    args = p.parse_args()

    run = Path(args.run_dir)
    out = Path(args.out_dir or run / "figures")
    out.mkdir(parents=True, exist_ok=True)
    logs = run / "logs"
    train, val = read_jsonl(logs / "train.jsonl"), read_jsonl(logs / "val.jsonl")
    diag, down = read_jsonl(logs / "diag.jsonl"), read_jsonl(logs / "downstream.jsonl")
    tasks = [t for t in TASK_COLORS if f"{t}/test_acc" in down[0]]

    steps_per_epoch = train[-1]["step"] / train[-1]["epoch"]
    cfg_path = run / "config.yaml"
    warmup = yaml.safe_load(cfg_path.read_text())["optim"]["warmup_steps"] / steps_per_epoch if cfg_path.exists() else None
    test_sizes = {"sst2": 872, "ag_news": 7600, "snli": 9824}

    fig_loss(train, val, warmup, out / "fig_loss.png")
    fig_downstream(down, tasks, test_sizes, out / "fig_downstream.png")
    fig_representation(diag, down, tasks, warmup, out / "fig_representation.png")
    print(f"saved figures to {out}")


if __name__ == "__main__":
    main()
