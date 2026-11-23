# analyze_grid.py
# ─────────────────────────────────────────────────────────────────────────────
# Analysis of the 2×2 grid {Energy T-JEPA, point-MSE T-JEPA} × {top-8, last-layer
# targets} produced by run_grid.sh (see GRID.md), plus the data2vec baseline `d2v`
# against both Energy T-JEPA arms, and EMA vs SIGReg for Energy T-JEPA.
#
#   python analyze_grid.py preds  --grid_dir runs/grid    # GPU: per-example test predictions
#   python analyze_grid.py report --grid_dir runs/grid    # CPU: figures + report.md
#
# report writes to <grid_dir>/report/:
#   fig_grid_training.png    val loss terms and representation diagnostics over training
#   fig_grid_downstream.png  every benchmark score over training (one panel per test set)
#   fig_grid_interaction.png 2×2 objective × target interaction plots at the last epoch
#   fig_vs_d2v_*.png         data2vec vs Energy T-JEPA: collapse diagnostics; accuracy + paired Δ
#   fig_ema_vs_sigreg_*.png  EMA vs SIGReg Energy T-JEPA: collapse diagnostics; accuracy + paired Δ
#   report.md                tables: per-arm summary, collapse status, accuracy over time,
#                            paired McNemar contrasts (Holm), objective × target interaction,
#                            Energy T-JEPA vs data2vec, EMA vs SIGReg
# ─────────────────────────────────────────────────────────────────────────────

from __future__ import annotations

import argparse
import math
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
import yaml

from analyze_run import (C1, C2, C3, C4, INK, MUTED, NOISE_ES, METRIC_NAMES, TASK_NAMES, chance, ci95_score, col,
                         legend, read_jsonl, score, small_multiples, style, tasks_in)
from downstream import unit_score
from paired_test import holm, n_units, paired_bootstrap, paired_compare

# name → (label, objective, target)
ARMS = {
    "es_top8":  ("Energy T-JEPA · top-8",   "energy", "data2vec"),
    "mse_top8": ("MSE point · top-8",        "mse",    "data2vec"),
    "es_last":  ("Energy T-JEPA · last layer", "energy", "last_layer"),
    "mse_last": ("MSE point · last layer",   "mse",    "last_layer"),
}
# arms outside the 2×2 grid: the data2vec baseline and the SIGReg (no-EMA) Energy T-JEPA
BASELINES = {
    "d2v":            ("data2vec (paper recipe)",          "data2vec",      "data2vec_ffn"),
    "es_top8_sigreg": ("Energy T-JEPA · SIGReg · top-8",     "energy_sigreg", "data2vec"),
    "es_last_sigreg": ("Energy T-JEPA · SIGReg · last layer", "energy_sigreg", "last_layer"),
    "es_top8_vis":    ("Energy T-JEPA · visible-only · top-8", "energy", "data2vec_vis"),
    "mse_top8_vis":   ("MSE point · visible-only · top-8",     "mse",    "data2vec_vis"),
}
ALL_ARMS = {**ARMS, **BASELINES}

# extra comparisons: key → (heading, intro, members, pairs (reference, compared), reference name)
COMPARISONS = {
    "vs_d2v": (
        "Energy T-JEPA vs data2vec",
        "data2vec follows the paper recipe (linear head, Smooth L1 with β = 4, targets = FFN output before the "
        "last residual of the top-10 blocks, BERT masking 15% with 80/10/10, EMA τ 0.999 → 0.9999 over the first "
        "10% of training) on the same backbone, data, optimizer and schedule. Loss values are not comparable "
        "across methods, so the comparison uses the backbone's representation and downstream accuracy.",
        ["d2v", "es_top8", "es_last"],
        [("d2v", "es_top8"), ("d2v", "es_last")],
        "data2vec"),
    "ema_vs_sigreg": (
        "EMA vs SIGReg (Energy T-JEPA)",
        "Same Energy T-JEPA (encoder reading [MASK], noisy predictor, energy score, same target recipe); only the "
        "anti-collapse mechanism differs: EMA teacher + stop-gradient versus a shared encoder whose eval-mode "
        "targets carry gradient, with λ·SIGReg on those targets. Proposal §4 predicts that only a marginal-budget "
        "constraint (SIGReg) makes collapse neutral, so the decisive case is the last-layer target.",
        ["es_top8", "es_top8_sigreg", "es_last", "es_last_sigreg"],
        [("es_top8", "es_top8_sigreg"), ("es_last", "es_last_sigreg")],
        "EMA"),
    "mask_vs_visible": (
        "[MASK] in the encoder vs visible-only context (top-8 targets, EMA)",
        "Same objective, targets and EMA; only the context side differs. Default: the encoder reads [MASK] in place "
        "and the predictor reads its states (BERT / data2vec style). Visible-only: the encoder never sees the masked "
        "spans and the predictor is queried by a learned mask token + position (I-JEPA style). A 3-epoch pilot with "
        "visible-only + last-layer targets collapsed; this tests visible-only with the stabilizing top-8 targets.",
        ["es_top8", "es_top8_vis", "mse_top8", "mse_top8_vis"],
        [("es_top8", "es_top8_vis"), ("mse_top8", "mse_top8_vis")],
        "[MASK] context"),
}

# color = objective / anti-collapse (the comparison the paper is about)
OBJ_COLOR = {"energy": C1, "mse": C2, "data2vec": C3, "energy_sigreg": C4}
# line style + marker = target (and context: dotted ▲ = visible-only context, top-8 targets)
TARGET_LS = {"data2vec": "-", "last_layer": "--", "data2vec_ffn": "-", "data2vec_vis": ":"}
TARGET_MARKER = {"data2vec": "o", "last_layer": "s", "data2vec_ffn": "D", "data2vec_vis": "^"}
TARGET_NAME = {"data2vec": "top-8", "last_layer": "last layer", "data2vec_ffn": "top-10 FFN",
               "data2vec_vis": "top-8, visible-only"}

# contrasts: (title, A = reference, B); Δ = acc(B) − acc(A)
CONTRASTS = [
    ("objective (top-8 targets)",      "mse_top8", "es_top8"),
    ("objective (last-layer targets)", "mse_last", "es_last"),
    ("target (Energy T-JEPA)",         "es_top8",  "es_last"),
    ("target (point MSE)",             "mse_top8", "mse_last"),
]


def load_arm(grid: Path, name: str) -> dict | None:
    logs = grid / name / "logs"
    if not (logs / "train.jsonl").exists():
        return None
    read = lambda f: read_jsonl(logs / f) if (logs / f).exists() else []
    label, obj, tgt = ALL_ARMS[name]
    return dict(name=name, label=label, objective=obj, target=tgt,
                color=OBJ_COLOR[obj], ls=TARGET_LS[tgt], marker=TARGET_MARKER[tgt],
                train=read("train.jsonl"), val=read("val.jsonl"),
                diag=read("diag.jsonl"), down=read("downstream.jsonl"))


def last_epoch(arms: dict) -> int | None:
    ends = [max((d["epoch"] for d in a["down"]), default=None) for a in arms.values()]
    return None if not ends or None in ends else min(ends)


# ── preds (GPU) ───────────────────────────────────────────────────────────────

def units_path(grid: Path, epoch: int, name: str) -> Path:
    return grid / f"units_ep{epoch:03d}_{name}.pt"


def cmd_preds(args):
    from transformers import BertTokenizerFast
    from paired_test import predictions

    grid = Path(args.grid_dir)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    for name in ALL_ARMS:
        ckpt = grid / name / f"backbone_ep{args.epoch:03d}.pt"
        out = units_path(grid, args.epoch, name)
        if out.exists():
            print(f"[{name}] per-unit outcomes already at {out}")
            continue
        if not ckpt.exists():
            print(f"[{name}] missing {ckpt}, skipped")
            continue
        cfg = yaml.safe_load(open(grid / name / "config.yaml"))      # the arm's own eval protocol
        tok = BertTokenizerFast.from_pretrained(cfg["data"]["tokenizer"])
        units = predictions(str(ckpt), tok, cfg["eval"], args.head_seeds, device)
        torch.save(dict(units=units, epoch=args.epoch), out)
        print(f"[{name}] saved {out}")


# ── report (CPU) ──────────────────────────────────────────────────────────────

def collapse_status(diag: list[dict]) -> tuple[str, str]:
    """Final-state classification (thresholds stated in GRID.md) + the worst transient dip."""
    if not diag:
        return "n/a", ""
    ref, end = diag[0], diag[-1]
    min_pr = min(d["backbone_sent/pr"] for d in diag)
    dip = f"min sentence PR {min_pr:.1f} (start {ref['backbone_sent/pr']:.1f})"
    if end["target_tok/std"] < 0.1 or end["backbone_sent/cos"] > 0.99:
        return "complete collapse", dip
    if (end["backbone_sent/pr"] < 0.25 * ref["backbone_sent/pr"]
            or end["target_tok/norm_rank"] < 0.25 * ref["target_tok/norm_rank"]):
        return "dimensional collapse", dip
    return "no collapse", dip


def fmt(x, nd=4):
    return "—" if x is None or (isinstance(x, float) and math.isnan(x)) else f"{x:.{nd}f}"


def rec_at(arm, ep):
    return next((d for d in arm["down"] if d["epoch"] == ep), None)


def plot_lines(ax, arms, source, key, title, markers=False):
    for a in arms.values():
        x, y = col(a[source], key)
        if x:
            ax.plot(x, y, a["ls"], color=a["color"], lw=1.8, marker=a["marker"] if markers else None, ms=4,
                    label=a["label"])
    style(ax, title)


def fig_training(arms, out):
    fig, axes = plt.subplots(2, 3, figsize=(15, 7.6))
    a = axes.ravel()
    plot_lines(a[0], arms, "val", "val/es_b1", "Val energy score at β = 1 (point predictor: E‖ŷ − z‖)", markers=True)
    a[0].axhline(NOISE_ES, color=MUTED, ls=":", lw=1)
    legend(a[0], loc="lower right")
    plot_lines(a[1], arms, "val", "val/es_b2", "Val squared error of the mean prediction ‖μ − z‖²/D", markers=True)
    plot_lines(a[2], arms, "val", "val/disp_b1", "Val dispersion ratio (1 = calibrated, 0 = point predictor)",
               markers=True)
    a[2].axhline(1.0, color=MUTED, ls=":", lw=1)
    plot_lines(a[3], arms, "diag", "target_tok/norm_rank", "Normalized effective rank — target tokens")
    plot_lines(a[4], arms, "diag", "backbone_sent/pr", "Participation ratio — sentences (downstream features)")
    plot_lines(a[5], arms, "diag", "backbone_sent/cos", "Mean pairwise cosine — sentences (→1 = collapse)")
    a[5].set_ylim(0, 1.02)
    fig.suptitle("Objective × target grid — color: objective (blue = energy score, orange = point MSE); "
                 "line/marker: target (solid ● = top-8, dashed ■ = last layer)", fontsize=11, color=INK, x=0.01, ha="left")
    fig.tight_layout()
    fig.savefig(out, dpi=140, facecolor="white")
    plt.close(fig)


def fig_scores(arms, tasks, title, out, extra=None):
    """Small multiples: each test set's primary metric over pretraining; `extra` = (fn(ax), label) for one more panel."""
    fig, axes = small_multiples(len(tasks) + (1 if extra else 0))
    for ax, t in zip(axes, tasks):
        for a in arms.values():
            recs = [d for d in a["down"] if score(d, t) is not None]
            ax.plot([d["epoch"] for d in recs], [score(d, t) for d in recs], a["ls"], color=a["color"], lw=1.8,
                    marker=a["marker"], ms=4, label=a["label"])
        c = next((chance(d, t) for a in arms.values() for d in a["down"] if chance(d, t) is not None), None)
        if c is not None:
            ax.axhline(c, color=MUTED, ls=":", lw=1)
        style(ax, f"{TASK_NAMES[t]} — {METRIC_NAMES[t]}")
    legend(axes[0], loc="lower right")
    if extra:
        extra(axes[-1])
    fig.suptitle(title, fontsize=12, color=INK, x=0.01, ha="left")
    fig.tight_layout()
    fig.savefig(out, dpi=140, facecolor="white")
    plt.close(fig)


def fig_interaction(arms, tasks, ep, out):
    """Small multiples of the 2×2 interaction plot at the last epoch: x = target, one line per objective."""
    fig, axes = small_multiples(len(tasks))
    for ax, t in zip(axes, tasks):
        for obj in ("energy", "mse"):
            pts = []
            for k, tgt in enumerate(("data2vec", "last_layer")):
                arm = next((a for a in arms.values() if a["objective"] == obj and a["target"] == tgt), None)
                rec = rec_at(arm, ep) if arm else None
                if rec and score(rec, t) is not None:
                    pts.append((k, score(rec, t), ci95_score(rec, t) or 0))
            if pts:
                off = -0.04 if obj == "energy" else 0.04
                ax.errorbar([p[0] + off for p in pts], [p[1] for p in pts], yerr=[p[2] for p in pts], fmt="o-",
                            color=OBJ_COLOR[obj], lw=1.8, ms=6, capsize=3,
                            label="energy score" if obj == "energy" else "point MSE")
        ax.set_xticks([0, 1], [TARGET_NAME["data2vec"], TARGET_NAME["last_layer"]])
        ax.set_xlim(-0.4, 1.4)
        style(ax, f"{TASK_NAMES[t]} — {METRIC_NAMES[t]}", xlabel="target")
    legend(axes[0], loc="best")
    fig.suptitle(f"Objective × target at epoch {ep} (parallel lines = no interaction; bars = 95% CI for accuracy)",
                 fontsize=12, color=INK, x=0.01, ha="left")
    fig.tight_layout()
    fig.savefig(out, dpi=140, facecolor="white")
    plt.close(fig)


def interaction_bootstrap(u: dict, n_boot=2000, seed=0):
    """(ES − MSE)|last − (ES − MSE)|top-8 on the same test units, paired bootstrap 95% CI."""
    f = lambda idx=None: ((unit_score(u["es_last"], idx) - unit_score(u["mse_last"], idx))
                          - (unit_score(u["es_top8"], idx) - unit_score(u["mse_top8"], idx)))
    boots = paired_bootstrap(f, n_units(u["es_top8"]), n_boot, seed)
    lo, hi = np.percentile(boots, [2.5, 97.5])
    return f(), float(lo), float(hi)


def contrast_rows(pairs, units, tests):
    """[(A, B, test, primary paired_compare, Δ per head seed)] for every pair with units for both arms."""
    rows = []
    for A, B in pairs:
        if A not in units or B not in units:
            continue
        for t in tests:
            if t not in units[A] or t not in units[B]:
                continue
            ds = [unit_score(ub) - unit_score(ua) for ua, ub in zip(units[A][t], units[B][t])]
            rows.append((A, B, t, paired_compare(units[A][t][0], units[B][t][0]), ds))
    return rows


def contrast_table(rows, label_of, title_of=None):
    adj = holm([r[3]["p"] for r in rows])
    head = "| contrast " if title_of else ""
    L = [head + "| compared | reference | task | metric | reference | compared | Δ [95% CI] | p | p (Holm) | Δ over head seeds |",
         ("|---" if title_of else "") + "|---|---|---|---|---|---|---|---|---|---|"]
    for (A, B, t, r, ds), ph in zip(rows, adj):
        L.append((f"| {title_of(A, B)} " if title_of else "")
                 + f"| {label_of(B)} | {label_of(A)} | {TASK_NAMES[t]} | {METRIC_NAMES[t]} | {100 * r['score_a']:.2f} | "
                 f"{100 * r['score_b']:.2f} | {100 * r['delta']:+.2f} [{100 * r['ci_lo']:+.2f}, {100 * r['ci_hi']:+.2f}] | "
                 f"{r['p']:.3g} | {ph:.3g} | {100 * np.mean(ds):+.2f} [{100 * min(ds):+.2f}, {100 * max(ds):+.2f}] |")
    return L + ["", "p: exact McNemar for per-example accuracy, otherwise paired bootstrap over test units "
                "(examples, sentences or questions). Scores × 100."]


# ── extra comparisons (data2vec baseline, EMA vs SIGReg) ─────────────────────

def fig_compare_training(arms, heading, out):
    """Diagnostics in the downstream feature space (the backbone): comparable across methods.
    The target-space panel is indicative only, since methods may build different targets."""
    fig, axes = plt.subplots(2, 3, figsize=(15, 7.6))
    a = axes.ravel()
    plot_lines(a[0], arms, "diag", "backbone_sent/pr", "Participation ratio — sentences (downstream features)")
    legend(a[0], loc="lower right")
    plot_lines(a[1], arms, "diag", "backbone_sent/norm_rank", "Normalized effective rank — sentences")
    plot_lines(a[2], arms, "diag", "backbone_sent/cos", "Mean pairwise cosine — sentences (→1 = collapse)")
    a[2].set_ylim(0, 1.02)
    plot_lines(a[3], arms, "diag", "backbone_tok/cos", "Mean pairwise cosine — backbone tokens")
    a[3].set_ylim(0, 1.02)
    plot_lines(a[4], arms, "diag", "backbone_sent/std", "Std of L2-normalized sentences × √D (→0 = collapse)")
    a[4].set_ylim(0, 1.05)
    plot_lines(a[5], arms, "diag", "target_tok/norm_rank", "Normalized effective rank — targets")
    fig.suptitle(f"{heading} — representation and collapse diagnostics (eval mode, 2048 fixed val sentences)",
                 fontsize=11, color=INK, x=0.01, ha="left")
    fig.tight_layout()
    fig.savefig(out, dpi=140, facecolor="white")
    plt.close(fig)


def delta_panel(arms, pairs, tasks, units, ep, pred_epoch, ref_name):
    """Draws Δ (compared − reference) per task: paired bootstrap CI when units exist, else accuracy CIs."""
    def draw(ax):
        paired_any = False
        for k, (ref, other) in enumerate(pairs):
            xs, ys, lo, hi = [], [], [], []
            for j, t in enumerate(tasks):
                if ref in units and other in units and t in units[ref] and t in units[other]:
                    r = paired_compare(units[ref][t][0], units[other][t][0])
                    d, l, h = r["delta"], r["ci_lo"], r["ci_hi"]
                    paired_any = True
                else:
                    a, b = rec_at(arms[ref], ep), rec_at(arms[other], ep)
                    if not a or not b or score(a, t) is None or score(b, t) is None:
                        continue
                    d = score(b, t) - score(a, t)
                    ca, cb = ci95_score(a, t), ci95_score(b, t)
                    half = math.hypot(ca, cb) if ca is not None and cb is not None else 0.0
                    l, h = d - half, d + half
                xs.append(j + 0.15 * (k - (len(pairs) - 1) / 2)), ys.append(100 * d)
                lo.append(100 * (d - l)), hi.append(100 * (h - d))
            ax.errorbar(xs, ys, yerr=[lo, hi], fmt=arms[other]["marker"], color=arms[other]["color"], ms=6,
                        capsize=3, label=f"{arms[other]['label']} − {ref_name}")
        ax.axhline(0, color=MUTED, lw=1)
        ax.set_xticks(range(len(tasks)), [TASK_NAMES[t] for t in tasks], rotation=45, ha="right")
        style(ax, f"Δ score vs {ref_name} @ epoch {pred_epoch if paired_any else ep} (× 100, 95% CI"
                  f"{', paired' if paired_any else ''})", xlabel="")
        legend(ax, loc="best")
    return draw


def section_compare(key, number, all_arms, units, tasks, epoch, out_dir) -> tuple[list[str], list[str]]:
    """Report lines + figure names for one entry of COMPARISONS (skipped unless ≥ 1 pair has both arms)."""
    heading, intro, members, pairs, ref_name = COMPARISONS[key]
    arms = {n: all_arms[n] for n in members if n in all_arms}
    pairs = [(r, o) for r, o in pairs if r in arms and o in arms]
    if not pairs:
        return [], []
    ep = last_epoch(arms)
    fig_compare_training(arms, heading, out_dir / f"fig_{key}_training.png")
    fig_scores(arms, tasks, f"{heading} — downstream over pretraining (dotted = majority-class baseline)",
               out_dir / f"fig_{key}_downstream.png", extra=delta_panel(arms, pairs, tasks, units, ep, epoch, ref_name))

    L = [f"## {number}. {heading}", "", intro, "",
         f"**End of training** (last common downstream epoch {ep}; scores × 100)", "",
         "| arm | sentence PR | sentence cos | token cos | collapse | " + " | ".join(TASK_NAMES[t] for t in tasks) + " |",
         "|---|---|---|---|---|" + "---|" * len(tasks)]
    for a in arms.values():
        d = a["diag"][-1] if a["diag"] else {}
        rec = rec_at(a, ep)
        vals = [f"{100 * score(rec, t):.2f}" if rec and score(rec, t) is not None else "—" for t in tasks]
        L.append(f"| {a['label']} | {fmt(d.get('backbone_sent/pr'), 1)} | {fmt(d.get('backbone_sent/cos'), 3)} | "
                 f"{fmt(d.get('backbone_tok/cos'), 3)} | {collapse_status(a['diag'])[0]} | " + " | ".join(vals) + " |")
    L.append("")
    rows = contrast_rows(pairs, units, tasks)
    if rows:
        L += [f"**Paired tests** at epoch {epoch} (head seed 0; Holm over {len(rows)} tests)", ""]
        L += contrast_table(rows, lambda n: arms[n]["label"]) + [""]
    else:
        L += ["Paired tests need per-unit outcomes for these arms (`python analyze_grid.py preds`).", ""]
    return L, [f"`fig_{key}_training.png`", f"`fig_{key}_downstream.png`"]


def cmd_report(args):
    grid = Path(args.grid_dir)
    out_dir = Path(args.out_dir or grid / "report")
    out_dir.mkdir(parents=True, exist_ok=True)
    arms = {n: a for n in ARMS if (a := load_arm(grid, n))}
    if not arms:
        raise SystemExit(f"no arm logs under {grid}")
    tasks = [t for t in TASK_NAMES if all(a["down"] and t in tasks_in(a["down"][0]) for a in arms.values())]
    ep = last_epoch(arms)
    units = {n: torch.load(p, weights_only=False)["units"] for n in ALL_ARMS
             if (p := units_path(grid, args.epoch, n)).exists()}

    fig_training(arms, out_dir / "fig_grid_training.png")
    fig_scores(arms, tasks, "Objective × target grid — downstream over pretraining (dotted = majority-class baseline)",
               out_dir / "fig_grid_downstream.png")
    fig_interaction(arms, tasks, ep, out_dir / "fig_grid_interaction.png")

    L = [f"# Objective × target grid — report", "",
         f"Arms found: {', '.join(arms)}. Last common downstream epoch: {ep}. "
         f"Paired tests use the epoch-{args.epoch} backbones.", ""]

    # 1. per-arm summary at the end of training
    L += ["## 1. End of training", "",
          "| arm | objective | target | val ES (β=1) | val ‖μ−z‖²/D | val disp (β=1) | target rank | "
          "sentence PR | sentence cos | collapse | worst dip |",
          "|---|---|---|---|---|---|---|---|---|---|---|"]
    for a in arms.values():
        v = a["val"][-1] if a["val"] else {}
        d = a["diag"][-1] if a["diag"] else {}
        status, dip = collapse_status(a["diag"])
        L.append(f"| {a['name']} | {a['objective']} | {TARGET_NAME[a['target']]} | {fmt(v.get('val/es_b1'))} | "
                 f"{fmt(v.get('val/es_b2'))} | {fmt(v.get('val/disp_b1'), 3)} | {fmt(d.get('target_tok/norm_rank'), 3)} | "
                 f"{fmt(d.get('backbone_sent/pr'), 1)} | {fmt(d.get('backbone_sent/cos'), 3)} | {status} | {dip} |")
    L += ["", "val ES (β=1) and ‖μ−z‖²/D are comparable across all arms (for a point predictor they are "
          "E‖ŷ−z‖ and ‖ŷ−z‖²/D). Each arm has its own EMA target space, so loss gaps are indicative only.", ""]

    # 2. benchmark at the last epoch (the curves over training are in fig_grid_downstream.png)
    first = next(iter(arms.values()))["down"][0]
    L += [f"## 2. Benchmark at epoch {ep} (frozen backbone + linear probe; scores × 100)", "",
          "| task | metric | majority baseline | " + " | ".join(arms) + " |", "|---|---|---|" + "---|" * len(arms)]
    for t in tasks:
        vals = [f"{100 * score(r, t):.2f}" if (r := rec_at(a, ep)) and score(r, t) is not None else "—"
                for a in arms.values()]
        c = chance(first, t)
        L.append(f"| {TASK_NAMES[t]} | {METRIC_NAMES[t]} | {fmt(None if c is None else 100 * c, 2)} | " + " | ".join(vals) + " |")
    L.append("")

    # 3. paired contrasts
    titles = {(A, B): title for title, A, B in CONTRASTS}
    rows = contrast_rows([(A, B) for _, A, B in CONTRASTS], units, tasks)
    if rows:
        L += [f"## 3. Paired contrasts at epoch {args.epoch} (head seed 0; Holm over all {len(rows)} tests)", ""]
        L += contrast_table(rows, lambda n: n, lambda A, B: titles[A, B]) + [""]

    # 4. interaction
    if all(k in units for k in ARMS):
        L += ["## 4. Objective × target interaction (paired bootstrap over test units, head seed 0)", "",
              "Interaction = (ES − MSE) with last-layer targets − (ES − MSE) with top-8 targets. "
              "Positive: the energy score helps more when the target is the last layer. Scores × 100.", "",
              "| task | metric | ES − MSE, top-8 | ES − MSE, last layer | interaction [95% CI] |", "|---|---|---|---|---|"]
        for t in tasks:
            u = {k: units[k][t][0] for k in ARMS}
            top8 = unit_score(u["es_top8"]) - unit_score(u["mse_top8"])
            last = unit_score(u["es_last"]) - unit_score(u["mse_last"])
            point, lo, hi = interaction_bootstrap(u)
            L.append(f"| {TASK_NAMES[t]} | {METRIC_NAMES[t]} | {100 * top8:+.2f} | {100 * last:+.2f} | "
                     f"{100 * point:+.2f} [{100 * lo:+.2f}, {100 * hi:+.2f}] |")
        L.append("")
    elif units:
        L += ["## 4. Interaction", "", "Needs per-unit outcomes for all four arms (run `analyze_grid.py preds`).", ""]
    else:
        L += ["## 3–4. Paired tests", "", "No per-unit outcomes yet: run `python analyze_grid.py preds`.", ""]

    all_arms = {**arms, **{n: a for n in BASELINES if (a := load_arm(grid, n))}}
    figs = ["`fig_grid_training.png`", "`fig_grid_downstream.png`", "`fig_grid_interaction.png`"]
    for number, key in enumerate(COMPARISONS, start=5):
        lines, names = section_compare(key, number, all_arms, units, tasks, args.epoch, out_dir)
        L += lines
        figs += names
    L += [f"Figures: {', '.join(figs)}."]
    (out_dir / "report.md").write_text("\n".join(L) + "\n")
    print("\n".join(L))
    print(f"\nsaved to {out_dir}")


def main():
    p = argparse.ArgumentParser()
    sub = p.add_subparsers(dest="cmd", required=True)
    for name in ("preds", "report"):
        s = sub.add_parser(name)
        s.add_argument("--grid_dir", default="runs/grid")
        s.add_argument("--epoch", type=int, default=30, help="backbone epoch used for the paired tests")
        if name == "preds":
            s.add_argument("--head_seeds", type=int, default=5)
        else:
            s.add_argument("--out_dir", default=None)
    args = p.parse_args()
    cmd_preds(args) if args.cmd == "preds" else cmd_report(args)


if __name__ == "__main__":
    main()
