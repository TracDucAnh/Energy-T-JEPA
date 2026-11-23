# compare_runs.py
# ─────────────────────────────────────────────────────────────────────────────
# Side-by-side comparison of runs that differ in one setting (e.g. K = 4 vs 8):
#   cmp_loss.png            val loss terms, gradient-noise proxy, throughput
#   cmp_representation.png  collapse / representation diagnostics
#   cmp_downstream.png      accuracy per task (± 95% CI) and the difference
# plus a Markdown summary table on stdout.
#
#   python compare_runs.py runs/ema:K=4 runs/ema_K8:K=8 --out_dir figures/k4_vs_k8
# ─────────────────────────────────────────────────────────────────────────────

from __future__ import annotations

import argparse
import math
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import yaml

from analyze_run import (C1, C2, C3, C4, INK, MUTED, NOISE_ES, METRIC_NAMES, TASK_NAMES, ci95_score, col, legend,
                         read_jsonl, score, small_multiples, smooth, style, tasks_in)

RUN_COLORS = [C1, C2, C3, C4]      # fixed categorical order: run i always gets slot i


B1_KEYS = {"energy_score": "es_b1", "attraction": "attraction_b1", "pair": "pair_b1", "disp_ratio": "disp_b1"}


def load(spec: str, i: int) -> dict:
    """RUN_DIR[:LABEL]; missing log files (run still in progress) load as empty.

    Loss terms are compared at β = 1 (`*_b1` keys). Runs trained at β = 1 before
    those keys existed get them filled in from their own loss terms.
    """
    path, _, label = spec.partition(":")
    logs = Path(path) / "logs"
    read = lambda name: read_jsonl(logs / name) if (logs / name).exists() else []
    cfg = Path(path) / "config.yaml"
    loss_cfg = yaml.safe_load(cfg.read_text())["loss"] if cfg.exists() else {}
    beta = 2.0 if loss_cfg.get("objective") == "mse" else loss_cfg.get("beta", 1.0)   # mse = point mass at β = 2
    r = dict(label=label or Path(path).name, color=RUN_COLORS[i % len(RUN_COLORS)], beta=beta,
             train=read("train.jsonl"), val=read("val.jsonl"),
             diag=read("diag.jsonl"), down=read("downstream.jsonl"))
    if beta == 1.0:
        for source, prefix in (("train", ""), ("val", "val/"), ("diag", "diag/")):
            for rec in r[source]:
                for k, k1 in B1_KEYS.items():
                    if prefix + k in rec:
                        rec.setdefault(prefix + k1, rec[prefix + k])
    return r


def ci95(acc: float, n: int) -> float:
    return 1.96 * math.sqrt(acc * (1 - acc) / n)


def plot_metric(ax, runs, source, key, title, ls="-", label_suffix="", marker=None, smooth_alpha=None):
    for r in runs:
        x, y = col(r[source], key)
        if not x:
            continue
        if smooth_alpha:
            ax.plot(x, y, color=r["color"], lw=0.5, alpha=0.25)
            y = smooth(y, smooth_alpha)
        ax.plot(x, y, ls, color=r["color"], lw=1.6, marker=marker, ms=3, label=f"{r['label']}{label_suffix}")
    style(ax, title)


# ── figures ───────────────────────────────────────────────────────────────────

def fig_loss(runs, out):
    fig, axes = plt.subplots(2, 3, figsize=(15, 7.6))
    a = axes.ravel()

    plot_metric(a[0], runs, "val", "val/es_b1", "Val energy score at β = 1 (strictly proper; each run has its own targets)",
                marker="o")
    a[0].axhline(NOISE_ES, color=MUTED, ls=":", lw=1)
    a[0].set_ylim(0.2, 0.75)
    legend(a[0], loc="lower right")

    base = {v["epoch"]: v["val/es_b1"] for v in runs[0]["val"] if "val/es_b1" in v}
    for r in runs[1:]:
        xs = [v["epoch"] for v in r["val"] if v["epoch"] in base and "val/es_b1" in v]
        ys = [v["val/es_b1"] - base[v["epoch"]] for v in r["val"] if v["epoch"] in base and "val/es_b1" in v]
        a[1].plot(xs, ys, "o-", color=r["color"], lw=1.6, ms=3, label=f"{r['label']} − {runs[0]['label']}")
    a[1].axhline(0, color=MUTED, lw=1)
    style(a[1], f"Δ val energy score (β = 1) vs {runs[0]['label']}  (< 0 = better)")
    legend(a[1], loc="best")

    # the mean of K samples has variance ∝ 1/K, so this rises with K even for an identical predictor
    plot_metric(a[2], runs, "val", "val/pred_cos", "Val cos(mean of K samples, target)  (↑ with K by construction)",
                marker="o")
    legend(a[2], loc="lower right")

    plot_metric(a[3], runs, "val", "val/disp_b1", "Val dispersion ratio E d(X,X′)/E d(X,z*)  (1 = calibrated, →0 = ignores ε)",
                marker="o")
    a[3].axhline(1.0, color=MUTED, ls=":", lw=1)
    legend(a[3], loc="lower right")

    same_beta = len({r["beta"] for r in runs}) == 1
    plot_metric(a[4], runs, "train", "grad_norm", "Gradient norm (smoothed) — higher ⇒ noisier gradient" if same_beta
                else "Gradient norm (smoothed) — scale depends on β, not comparable", smooth_alpha=0.05)
    a[4].set_yscale("log")
    legend(a[4], loc="upper right")

    plot_metric(a[5], runs, "train", "tok_per_s", "Throughput (real tokens / s)", smooth_alpha=0.05)
    legend(a[5], loc="lower right")

    fig.suptitle("Energy T-JEPA — pretraining loss: " + " vs ".join(r["label"] for r in runs),
                 fontsize=12, color=INK, x=0.01, ha="left")
    fig.tight_layout()
    fig.savefig(out, dpi=140, facecolor="white")
    plt.close(fig)


def fig_representation(runs, out):
    fig, axes = plt.subplots(2, 3, figsize=(15, 7.6))
    a = axes.ravel()
    plot_metric(a[0], runs, "diag", "target_tok/norm_rank", "Normalized effective rank — target tokens")
    legend(a[0], loc="lower right")
    plot_metric(a[1], runs, "diag", "backbone_sent/pr", "Participation ratio — sentences (mean-pool)")
    legend(a[1], loc="lower right")
    plot_metric(a[2], runs, "diag", "backbone_tok/cos", "Mean pairwise cosine", label_suffix=" tokens")
    plot_metric(a[2], runs, "diag", "backbone_sent/cos", "Mean pairwise cosine  (→1 = collapse)", ls="--",
                label_suffix=" sentences")
    a[2].set_ylim(0, 1)
    legend(a[2], loc="center right")
    plot_metric(a[3], runs, "diag", "target_tok/std", "Std of L2-normalized emb. × √D", label_suffix=" target tokens")
    plot_metric(a[3], runs, "diag", "backbone_sent/std", "Std of L2-normalized emb. × √D  (→0 = collapse)", ls="--",
                label_suffix=" sentences")
    a[3].set_ylim(0, 1.05)
    legend(a[3], loc="lower right")
    plot_metric(a[4], runs, "diag", "diag/disp_b1", "Dispersion ratio at β = 1 (eval-mode diag, every 1000 steps)")
    a[4].axhline(1.0, color=MUTED, ls=":", lw=1)
    legend(a[4], loc="lower right")
    plot_metric(a[5], runs, "diag", "target_tok/sigreg_stat", "SIGReg statistic of target marginal")
    a[5].set_yscale("log")
    legend(a[5], loc="lower right")
    fig.suptitle("Energy T-JEPA — representation & collapse diagnostics: " + " vs ".join(r["label"] for r in runs),
                 fontsize=12, color=INK, x=0.01, ha="left")
    fig.tight_layout()
    fig.savefig(out, dpi=140, facecolor="white")
    plt.close(fig)


def fig_downstream(runs, tasks, out):
    """One panel per test set (score over epochs, 95% CI for accuracy) + a Δ panel (last run − first run)."""
    fig, axes = small_multiples(len(tasks) + 1)
    for ax, t in zip(axes, tasks):
        for k, r in enumerate(runs):
            recs = [d for d in r["down"] if score(d, t) is not None]
            xs = [d["epoch"] + 0.4 * (k - (len(runs) - 1) / 2) for d in recs]   # dodge overlapping bars
            ys = [score(d, t) for d in recs]
            err = [ci95_score(d, t) for d in recs]
            if recs and all(e is not None for e in err):
                ax.errorbar(xs, ys, yerr=err, fmt="o-", color=r["color"], lw=1.6, ms=4, capsize=3, label=r["label"])
            else:
                ax.plot(xs, ys, "o-", color=r["color"], lw=1.6, ms=4, label=r["label"])
        style(ax, f"{TASK_NAMES[t]} — {METRIC_NAMES[t]}")
    legend(axes[0], loc="lower right")

    # Δ panel: x = task, color = the compared run, marker = eval epoch; CI only for accuracy (else: paired_test.py)
    ax = axes[-1]
    base = {d["epoch"]: d for d in runs[0]["down"]}
    r = runs[-1]
    epochs = [d["epoch"] for d in r["down"] if d["epoch"] in base and d["epoch"] > 0][-3:]
    for k, (ep, marker) in enumerate(zip(epochs, "osD")):
        d = next(x for x in r["down"] if x["epoch"] == ep)
        pts = [(j, 100 * (score(d, t) - score(base[ep], t)), ci95_score(d, t), ci95_score(base[ep], t))
               for j, t in enumerate(tasks) if score(d, t) is not None and score(base[ep], t) is not None]
        xs = [p[0] + 0.18 * (k - (len(epochs) - 1) / 2) for p in pts]
        err = [100 * math.hypot(p[2], p[3]) if p[2] is not None and p[3] is not None else 0 for p in pts]
        ax.errorbar(xs, [p[1] for p in pts], yerr=err, fmt=marker, color=r["color"], ms=5, capsize=3, label=f"epoch {ep}")
    ax.axhline(0, color=MUTED, lw=1)
    ax.set_xticks(range(len(tasks)), [TASK_NAMES[t] for t in tasks], rotation=45, ha="right")
    style(ax, f"Δ score ({r['label']} − {runs[0]['label']}), points", xlabel="")
    if epochs:
        legend(ax, loc="best")
    fig.tight_layout()
    fig.savefig(out, dpi=140, facecolor="white")
    plt.close(fig)


# ── summary table ─────────────────────────────────────────────────────────────

def summary(runs, tasks) -> str:
    """Every row compares the runs at the latest point they ALL reached (safe while a run is in progress)."""
    def common(source, field):
        ends = [max((x[field] for x in r[source]), default=None) for r in runs]
        return None if None in ends else min(ends)

    def at(r, source, field, point, key):
        if point is None:
            return float("nan")
        vals = [x[key] for x in r[source] if key in x and x[field] <= point]
        return vals[-1] if vals else float("nan")

    def at_score(r, point, t):
        recs = [x for x in r["down"] if point is not None and x["epoch"] <= point and score(x, t) is not None]
        return score(recs[-1], t) if recs else float("nan")

    def median(xs):
        xs = sorted(xs)
        return xs[len(xs) // 2] if xs else float("nan")

    ev, sd, ed = common("val", "epoch"), common("diag", "step"), common("down", "epoch")
    rows = [("pretraining epochs done", lambda r: f"{r['train'][-1]['epoch']:.1f}"),
            (f"val energy score (β = 1) @ epoch {ev}", lambda r: f"{at(r, 'val', 'epoch', ev, 'val/es_b1'):.4f}"),
            (f"val attraction E d(X,z*) @ epoch {ev}", lambda r: f"{at(r, 'val', 'epoch', ev, 'val/attraction_b1'):.4f}"),
            (f"val pred_cos @ epoch {ev}", lambda r: f"{at(r, 'val', 'epoch', ev, 'val/pred_cos'):.4f}"),
            (f"val disp_ratio (β = 1) @ epoch {ev}", lambda r: f"{at(r, 'val', 'epoch', ev, 'val/disp_b1'):.4f}"),
            ("grad norm (median, after epoch 5)",
             lambda r: f"{median([x['grad_norm'] for x in r['train'] if x['epoch'] > 5]):.4f}"),
            (f"target token norm_rank @ step {sd}",
             lambda r: f"{at(r, 'diag', 'step', sd, 'target_tok/norm_rank'):.3f}"),
            (f"sentence participation ratio @ step {sd}",
             lambda r: f"{at(r, 'diag', 'step', sd, 'backbone_sent/pr'):.1f}"),
            (f"sentence cos @ step {sd}", lambda r: f"{at(r, 'diag', 'step', sd, 'backbone_sent/cos'):.3f}"),
            ("throughput, tok/s (median)", lambda r: f"{median([x['tok_per_s'] for x in r['train']]):,.0f}")]
    for t in tasks:
        rows.append((f"{TASK_NAMES[t]} {METRIC_NAMES[t]} @ epoch {ed}",
                     lambda r, t=t: f"{at_score(r, ed, t):.4f}"))
    lines = ["| metric | " + " | ".join(r["label"] for r in runs) + " |", "|---|" + "---|" * len(runs)]
    lines += [f"| {name} | " + " | ".join(fn(r) for r in runs) + " |" for name, fn in rows]
    return "\n".join(lines)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("runs", nargs="+", help="RUN_DIR[:LABEL]; the first one is the reference")
    p.add_argument("--out_dir", default="figures/compare")
    args = p.parse_args()

    runs = [load(spec, i) for i, spec in enumerate(args.runs)]
    tasks = [t for t in TASK_NAMES if all(t in tasks_in(r["down"][0]) for r in runs if r["down"])]
    out = Path(args.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    fig_loss(runs, out / "cmp_loss.png")
    fig_representation(runs, out / "cmp_representation.png")
    fig_downstream(runs, tasks, out / "cmp_downstream.png")
    print(summary(runs, tasks))
    print(f"\nsaved figures to {out}")


if __name__ == "__main__":
    main()
