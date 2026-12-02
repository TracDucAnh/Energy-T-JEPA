# analyze_run.py
# ─────────────────────────────────────────────────────────────────────────────
# Figures + summary for ONE finished run:
#   fig_loss.png            pretraining loss over time (+ its components, optimisation)
#   fig_downstream.png      frozen-backbone accuracy over pretraining epochs
#   fig_representation.png  collapse / representation diagnostics over time
#
#   python src/analyze_run.py runs/ema --out_dir runs/ema/figures
# ─────────────────────────────────────────────────────────────────────────────

from __future__ import annotations

import argparse
import json
import math
import os
import textwrap
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.font_manager
import matplotlib.pyplot as plt
import yaml

# every figure of the project (all plotting scripts import this module): Times New Roman for
# text, STIX (Times-like) for math; the later families only supply glyphs Times New Roman lacks,
# or replace it on machines without it (Nimbus Roman / Liberation Serif are metric-compatible).
# Linux servers rarely have Times New Roman: copy its .ttf files (macOS:
# /System/Library/Fonts/Supplemental/Times New Roman*.ttf) into fonts/ at the repository root (gitignored)
# or into $FIGURE_FONT_DIR. Fonts installed after matplotlib built its cache (ttf-mscorefonts-installer)
# are picked up from the system folders too.
_font_dirs = [Path(__file__).resolve().parent.parent / "fonts", *filter(None, [os.environ.get("FIGURE_FONT_DIR")]),
              Path("/usr/share/fonts/truetype/msttcorefonts"), Path("/usr/share/fonts/msttcore")]
for _d in _font_dirs:
    for _f in sorted(_d.glob("*.[tT][tT][fF]")) if _d.is_dir() else []:
        if "times" in _f.name.lower():
            matplotlib.font_manager.fontManager.addfont(str(_f))
_installed = {f.name for f in matplotlib.font_manager.fontManager.ttflist}
plt.rcParams.update({
    "font.family": [f for f in ("Times New Roman", "Times", "Nimbus Roman", "Liberation Serif", "STIXGeneral",
                                "DejaVu Serif") if f in _installed] or ["serif"],
    "mathtext.fontset": "stix",
    # text sizes in pt as printed: the paper figures (analyze_scale / _full_metric / _ablation) are drawn at
    # their printed size (TEXT_W, COL_W), so these are the sizes on the page (ICML captions are 9 pt)
    "font.size": 8, "axes.titlesize": 8.5, "axes.labelsize": 8, "xtick.labelsize": 7.5, "ytick.labelsize": 7.5,
    "legend.fontsize": 7.5, "figure.titlesize": 9,
    "pdf.fonttype": 42, "ps.fonttype": 42,           # embed TrueType, not Type 3 (conference PDF checks)
})
if "Times New Roman" not in _installed:
    print("analyze_run: Times New Roman is not installed, figures fall back to "
          f"{plt.rcParams['font.family'][0]} (Debian/Ubuntu: apt install ttf-mscorefonts-installer)")

C1, C2, C3, C4 = "#2a78d6", "#eb6834", "#1baf7a", "#eda100"   # fixed categorical order
INK, MUTED, GRID, SHADE = "#1f1f1e", "#6b6a64", "#e4e3dd", "#f3f2ee"
# downstream test sets, in display order (new benchmark first; AG News / SNLI only in older runs)
TASK_NAMES = {"pos": "POS", "ner": "NER", "cola": "CoLA", "sst2": "SST-2", "mrpc": "MRPC", "stsb": "STS-B",
              "qqp": "QQP", "mnli_m": "MNLI-m", "mnli_mm": "MNLI-mm", "qnli": "QNLI", "rte": "RTE",
              "squad": "SQuAD", "squad_em": "SQuAD", "ag_news": "AG News", "snli": "SNLI"}
METRIC_NAMES = {"pos": "accuracy", "ner": "entity F1", "cola": "MCC", "sst2": "accuracy", "mrpc": "F1",
                "stsb": "Spearman", "qqp": "F1", "mnli_m": "accuracy", "mnli_mm": "accuracy", "qnli": "accuracy",
                "rte": "accuracy", "squad": "F1", "squad_em": "EM", "ag_news": "accuracy", "snli": "accuracy"}
LEGACY_TEST_N = {"sst2": 872, "ag_news": 7600, "snli": 9824}
HEADLINE = ["mnli_m", "ner", "squad", "sst2"]          # tasks shown when a panel has room for only a few


def score(rec: dict, t: str):
    """Primary test metric of task t in a downstream record (old logs: accuracy)."""
    if t == "squad_em":                                   # SQuAD is reported with both F1 and exact match
        return rec.get("squad/test_em")
    return rec.get(f"{t}/test_score", rec.get(f"{t}/test_acc"))


def chance(rec: dict, t: str):
    return rec.get(f"{t}/chance_score", rec.get(f"{t}/chance_acc"))


def tasks_in(rec: dict) -> list[str]:
    return [t for t in TASK_NAMES if score(rec, t) is not None]


def ci95_score(rec: dict, t: str) -> float | None:
    """Binomial 95% half-width for accuracy metrics (None for F1 / MCC / Spearman: use paired tests)."""
    n = rec.get(f"{t}/n_test", LEGACY_TEST_N.get(t))
    s = score(rec, t)
    if METRIC_NAMES.get(t) != "accuracy" or not n or s is None:
        return None
    return 1.96 * math.sqrt(max(s * (1 - s), 0) / n)


# ── paper figures: drawn at the printed width (ICML: text 6.75 in, column 3.25 in) ─────────────
TEXT_W, COL_W = 6.75, 3.25
LW, MS = 1.2, 3          # line width and marker size at print size


def paper_grid(n: int, ncols: int, width: float = TEXT_W, aspect: float = 0.75, extra: float = 0.0):
    """n panels, `ncols` per row, at the printed `width` (in); `aspect` = row height / panel width;
    `extra` = inches added for a figure title, legend or note."""
    nrows = math.ceil(n / ncols)
    fig, axes = plt.subplots(nrows, ncols, figsize=(width, nrows * width / ncols * aspect + extra), squeeze=False)
    for ax in axes.ravel()[n:]:
        ax.axis("off")
    return fig, axes.ravel()[:n]


def wrap(text: str, width_in: float, size: float) -> str:
    """Wrap `text` to `width_in` inches at `size` pt (Times: ≈ 0.45 em per character)."""
    return textwrap.fill(text, max(12, int(width_in * 72 / (0.45 * size))))


def suptitle(fig, text):
    size = plt.rcParams["figure.titlesize"]
    fig.suptitle(wrap(text, fig.get_figwidth() - 0.2, size), fontsize=size, color=INK, x=0.01, ha="left")


def finish(fig, out, legend_from=None, note=None, ncol=None, spread=False, **legend_kw):
    """Figure legend (the handles of `legend_from`; `ncol` columns, default: as many as fit; `spread`:
    columns spread evenly over the full width) and a note under the panels, tight layout, then <out> as
    PNG (300 dpi) and a vector PDF next to it."""
    H, W, pt = fig.get_figheight(), fig.get_figwidth(), 1 / 72
    bottom = 0.04 / H
    if note:
        fs = plt.rcParams["legend.fontsize"] - 0.5
        fig.text(0.99, bottom, note, ha="right", va="bottom", fontsize=fs, color=MUTED)
        bottom += 1.5 * fs * pt / H
    if legend_from is not None:
        handles, labels = legend_from.get_legend_handles_labels()
        if handles:
            fs = plt.rcParams["legend.fontsize"]
            col_w = max(map(len, labels)) * 0.48 * fs * pt + 0.45
            ncol = ncol or max(1, min(len(labels), int((W - 0.2) / col_w)))
            where = (dict(loc="lower left", bbox_to_anchor=(0.01, bottom, 0.98, 0), mode="expand") if spread
                     else dict(loc="lower center", bbox_to_anchor=(0.5, bottom)))
            fig.legend(handles, labels, ncol=ncol, frameon=False, labelcolor=INK, **where,
                       **{"columnspacing": 1.2, "handlelength": 2.2, **legend_kw})
            bottom += (math.ceil(len(labels) / ncol) * 1.55 * fs * pt + 0.04) / H
    fig.tight_layout(rect=(0, bottom, 1, 1), pad=0.5, h_pad=0.6, w_pad=0.6)
    fig.savefig(out, dpi=300, facecolor="white")
    fig.savefig(Path(out).with_suffix(".pdf"), facecolor="white")
    plt.close(fig)


def small_multiples(n: int, ncols: int = 4, w: float = 4.0, h: float = 3.2):
    nrows = math.ceil(n / ncols)
    fig, axes = plt.subplots(nrows, ncols, figsize=(w * ncols, h * nrows), squeeze=False)
    for ax in axes.ravel()[n:]:
        ax.axis("off")
    return fig, axes.ravel()[:n]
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
    """Panel title (wrapped to the panel width), labels, grid; sizes from rcParams (printed pt)."""
    spec = ax.get_subplotspec()                      # the panel's share of the figure, less its tick labels
    ncols = spec.get_gridspec().ncols if spec else 1
    width = ax.figure.get_figwidth() / ncols - 0.35
    ax.set_title(wrap(title, width, plt.rcParams["axes.titlesize"]), color=INK, loc="left")
    ax.set_xlabel(xlabel, color=MUTED)
    if ylabel:
        ax.set_ylabel(ylabel, color=MUTED)
    if warmup:
        ax.axvspan(0, warmup, color=SHADE, zorder=0, lw=0)
    ax.grid(True, color=GRID, linewidth=0.6)
    ax.tick_params(colors=MUTED)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color(GRID)


def legend(ax, **kw):
    ax.legend(frameon=False, labelcolor=INK, **kw)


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

def fig_downstream(down, tasks, out):
    """One panel per test set: primary metric over pretraining epochs, chance level dotted."""
    fig, axes = small_multiples(len(tasks))
    for ax, t in zip(axes, tasks):
        recs = [d for d in down if score(d, t) is not None]
        xs, ys = [d["epoch"] for d in recs], [score(d, t) for d in recs]
        err = [ci95_score(d, t) for d in recs]
        if all(e is not None for e in err):
            ax.errorbar(xs, ys, yerr=err, fmt="o-", color=C1, lw=1.8, ms=4, capsize=2)
        else:
            ax.plot(xs, ys, "o-", color=C1, lw=1.8, ms=4)
        c = chance(recs[0], t)
        if c is not None:
            ax.axhline(c, color=MUTED, ls=":", lw=1)
        end_label(ax, xs[-1], ys[-1], f"{ys[-1]:.3f}")
        style(ax, f"{TASK_NAMES[t]} — {METRIC_NAMES[t]}")
    fig.suptitle("Frozen backbone + linear probe over pretraining (dotted = majority-class baseline; "
                 "bars = 95% CI for accuracy)", fontsize=12, color=INK, x=0.01, ha="left")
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

    x, y = col(diag, "diag/disp_ratio")
    a[4].plot(x, y, color=C1, lw=1.6)
    a[4].axhline(1.0, color=MUTED, ls=":", lw=1)
    style(a[4], "Dispersion ratio, eval-mode diag (1 = calibrated, 0 = point predictor)", warmup=warmup)

    pr = {round(r["epoch"]): r["backbone_sent/pr"] for r in diag}
    shown = [t for t in HEADLINE if t in tasks] or tasks[:4]
    for t, c in zip(shown, (C1, C2, C3, C4)):
        pts = [(pr[d["epoch"]], score(d, t)) for d in down if d["epoch"] in pr and score(d, t) is not None]
        a[5].plot([p[0] for p in pts], [p[1] for p in pts], "o-", color=c, lw=1.2, ms=5,
                  label=f"{TASK_NAMES[t]} ({METRIC_NAMES[t]})")
        for (px, py), d in zip(pts, down):
            a[5].annotate(f"ep{d['epoch']}", (px, py), textcoords="offset points", xytext=(4, -9),
                          fontsize=6.5, color=MUTED)
    style(a[5], "Downstream score vs sentence participation ratio",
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
    tasks = tasks_in(down[0])

    steps_per_epoch = train[-1]["step"] / train[-1]["epoch"]
    cfg_path = run / "config.yaml"
    warmup = yaml.safe_load(cfg_path.read_text())["optim"]["warmup_steps"] / steps_per_epoch if cfg_path.exists() else None

    fig_loss(train, val, warmup, out / "fig_loss.png")
    fig_downstream(down, tasks, out / "fig_downstream.png")
    fig_representation(diag, down, tasks, warmup, out / "fig_representation.png")
    print(f"saved figures to {out}")


if __name__ == "__main__":
    main()
