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
#   fig_grid_downstream.png  accuracy over training + 2×2 interaction plots at the last epoch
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

from analyze_run import C1, C2, C3, C4, INK, MUTED, NOISE_ES, TASK_NAMES, col, legend, read_jsonl, style
from paired_test import holm, paired_stats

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
}

# color = objective / anti-collapse (the comparison the paper is about)
OBJ_COLOR = {"energy": C1, "mse": C2, "data2vec": C3, "energy_sigreg": C4}
TARGET_LS = {"data2vec": "-", "last_layer": "--", "data2vec_ffn": "-"}       # line style = target
TARGET_MARKER = {"data2vec": "o", "last_layer": "s", "data2vec_ffn": "D"}    # + marker, readable without color
TARGET_NAME = {"data2vec": "top-8", "last_layer": "last layer", "data2vec_ffn": "top-10 FFN"}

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

def cmd_preds(args):
    from transformers import BertTokenizerFast
    from downstream import load_task
    from paired_test import predictions

    grid = Path(args.grid_dir)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    for name in ALL_ARMS:
        ckpt = grid / name / f"backbone_ep{args.epoch:03d}.pt"
        out = grid / f"preds_ep{args.epoch:03d}_{name}.pt"
        if out.exists():
            print(f"[{name}] predictions already at {out}")
            continue
        if not ckpt.exists():
            print(f"[{name}] missing {ckpt}, skipped")
            continue
        cfg = yaml.safe_load(open(grid / name / "config.yaml"))      # the arm's own eval protocol
        eval_cfg = cfg["eval"]
        tok = BertTokenizerFast.from_pretrained(cfg["data"]["tokenizer"])
        preds = predictions(str(ckpt), tok, eval_cfg, args.head_seeds, device)
        labels = {t: load_task(t, tok, eval_cfg["max_length"], eval_cfg["cache_dir"])["test"]["labels"]
                  for t in eval_cfg["tasks"]}
        torch.save(dict(preds=preds, labels=labels, epoch=args.epoch), out)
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


def ci95(acc: float, n: int) -> float:
    return 1.96 * math.sqrt(acc * (1 - acc) / n)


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


def fig_downstream(arms, tasks, test_n, ep, out):
    fig, axes = plt.subplots(2, len(tasks), figsize=(4.8 * len(tasks), 8.2))
    for j, t in enumerate(tasks):
        ax = axes[0, j]
        for a in arms.values():
            xs = [d["epoch"] for d in a["down"]]
            ys = [100 * d[f"{t}/test_acc"] for d in a["down"]]
            ax.plot(xs, ys, a["ls"], color=a["color"], lw=1.8, marker=a["marker"], ms=5, label=a["label"])
        chance = next(iter(arms.values()))["down"][0][f"{t}/chance_acc"]
        ax.axhline(100 * chance, color=MUTED, ls=":", lw=1)
        style(ax, f"{TASK_NAMES[t]} test accuracy (%) — dotted = chance")
        if j == 0:
            legend(ax, loc="lower right")

        # interaction plot at the last common epoch: x = target, one line per objective
        bx = axes[1, j]
        for obj in ("energy", "mse"):
            pts = []
            for k, tgt in enumerate(("data2vec", "last_layer")):
                arm = next((a for a in arms.values() if a["objective"] == obj and a["target"] == tgt), None)
                rec = next((d for d in arm["down"] if d["epoch"] == ep), None) if arm else None
                if rec:
                    pts.append((k, 100 * rec[f"{t}/test_acc"], 100 * ci95(rec[f"{t}/test_acc"], test_n[t])))
            if pts:
                off = -0.04 if obj == "energy" else 0.04
                bx.errorbar([p[0] + off for p in pts], [p[1] for p in pts], yerr=[p[2] for p in pts],
                            fmt="o-", color=OBJ_COLOR[obj], lw=1.8, ms=6, capsize=3,
                            label="energy score" if obj == "energy" else "point MSE")
        bx.set_xticks([0, 1], [TARGET_NAME["data2vec"], TARGET_NAME["last_layer"]])
        bx.set_xlim(-0.4, 1.4)
        style(bx, f"{TASK_NAMES[t]} @ epoch {ep}: objective × target (± 95% CI)", xlabel="target")
        if j == 0:
            legend(bx, loc="best")
    fig.tight_layout()
    fig.savefig(out, dpi=140, facecolor="white")
    plt.close(fig)


def paired_bootstrap_interaction(c: dict, n_boot: int = 2000, seed: int = 0) -> tuple[float, float, float]:
    """(ES − MSE)|last − (ES − MSE)|top-8 on per-example correctness, with a paired bootstrap 95% CI."""
    keys = ("es_last", "mse_last", "es_top8", "mse_top8")
    m = np.stack([c[k] for k in keys]).astype(np.float32)        # [4, N]
    w = np.array([1, -1, -1, 1], dtype=np.float32)
    point = float(w @ m.mean(1))
    rng, N, boots = np.random.default_rng(seed), m.shape[1], []
    for s in range(0, n_boot, 200):
        idx = rng.integers(0, N, size=(min(200, n_boot - s), N))
        boots.append(np.einsum("k,kbn->b", w, m[:, idx]) / N)
    boots = np.concatenate(boots)
    lo, hi = np.percentile(boots, [2.5, 97.5])
    return point, float(lo), float(hi)


def fmt(x, nd=4):
    return "—" if x is None or (isinstance(x, float) and math.isnan(x)) else f"{x:.{nd}f}"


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


def compare_deltas(arms, pairs, preds, tasks, test_n, ep):
    """{(ref, other, task): (Δ points = other − ref, ±95% CI, paired?)}: paired when predictions exist."""
    out = {}
    for ref, other in pairs:
        if ref not in arms or other not in arms:
            continue
        for t in tasks:
            if ref in preds and other in preds:
                r = paired_stats(preds[ref]["preds"][t][0], preds[other]["preds"][t][0], preds[ref]["labels"][t])
                out[ref, other, t] = (100 * r["delta"], 100 * r["ci95"], True)
                continue
            a = next((d for d in arms[ref]["down"] if d["epoch"] == ep), None)
            b = next((d for d in arms[other]["down"] if d["epoch"] == ep), None)
            if a and b:
                pa, pb = a[f"{t}/test_acc"], b[f"{t}/test_acc"]
                out[ref, other, t] = (100 * (pb - pa), 100 * math.hypot(ci95(pa, test_n[t]), ci95(pb, test_n[t])), False)
    return out


def fig_compare_downstream(arms, pairs, tasks, deltas, ep, pred_epoch, delta_label, out):
    fig, axes = plt.subplots(1, len(tasks) + 1, figsize=(4.6 * (len(tasks) + 1), 4.6))
    for ax, t in zip(axes, tasks):
        for a in arms.values():
            xs = [d["epoch"] for d in a["down"]]
            ys = [100 * d[f"{t}/test_acc"] for d in a["down"]]
            ax.plot(xs, ys, a["ls"], color=a["color"], lw=1.8, marker=a["marker"], ms=5, label=a["label"])
        chance = next(iter(arms.values()))["down"][0][f"{t}/chance_acc"]
        ax.axhline(100 * chance, color=MUTED, ls=":", lw=1)
        style(ax, f"{TASK_NAMES[t]} test accuracy (%) — dotted = chance")
    legend(axes[0], loc="lower right")

    ax = axes[-1]
    shown = [(r, o) for r, o in pairs if any((r, o, t) in deltas for t in tasks)]
    for k, (ref, other) in enumerate(shown):
        pts = [(j, *deltas[ref, other, t]) for j, t in enumerate(tasks) if (ref, other, t) in deltas]
        off = 0.12 * (k - (len(shown) - 1) / 2)
        ax.errorbar([p[0] + off for p in pts], [p[1] for p in pts], yerr=[p[2] for p in pts],
                    fmt=arms[other]["marker"], color=arms[other]["color"], ms=6, capsize=3,
                    label=f"{arms[other]['label']} − {delta_label}")
    ax.axhline(0, color=MUTED, lw=1)
    ax.set_xticks(range(len(tasks)), [TASK_NAMES[t] for t in tasks])
    ax.set_xlim(-0.6, len(tasks) - 0.4)
    paired = any(v[2] for v in deltas.values())     # paired Δ come from the epoch-`pred_epoch` predictions
    style(ax, f"Δ accuracy vs {delta_label} @ epoch {pred_epoch if paired else ep} (± 95% CI{', paired' if paired else ''})",
          xlabel="task", ylabel="accuracy points")
    if shown:
        legend(ax, loc="best")
    fig.tight_layout()
    fig.savefig(out, dpi=140, facecolor="white")
    plt.close(fig)


def section_compare(key, number, all_arms, preds, tasks, test_n, epoch, out_dir) -> tuple[list[str], list[str]]:
    """Report lines + figure names for one entry of COMPARISONS (skipped unless ≥ 1 pair has both arms)."""
    heading, intro, members, pairs, delta_label = COMPARISONS[key]
    arms = {n: all_arms[n] for n in members if n in all_arms}
    pairs = [(r, o) for r, o in pairs if r in arms and o in arms]
    if not pairs:
        return [], []
    ep = last_epoch(arms)
    fig_compare_training(arms, heading, out_dir / f"fig_{key}_training.png")
    deltas = compare_deltas(arms, pairs, preds, tasks, test_n, ep)
    fig_compare_downstream(arms, pairs, tasks, deltas, ep, epoch, delta_label, out_dir / f"fig_{key}_downstream.png")

    L = [f"## {number}. {heading}", "", intro, "",
         f"**End of training** (last common downstream epoch {ep})", "",
         "| arm | sentence PR | sentence rank | sentence cos | token cos | collapse | "
         + " | ".join(f"{TASK_NAMES[t]} (%)" for t in tasks) + " |",
         "|---|---|---|---|---|---|" + "---|" * len(tasks)]
    for a in arms.values():
        d = a["diag"][-1] if a["diag"] else {}
        rec = next((x for x in a["down"] if x["epoch"] == ep), None)
        accs = [f"{100 * rec[f'{t}/test_acc']:.2f}" if rec else "—" for t in tasks]
        L.append(f"| {a['label']} | {fmt(d.get('backbone_sent/pr'), 1)} | {fmt(d.get('backbone_sent/norm_rank'), 3)} | "
                 f"{fmt(d.get('backbone_sent/cos'), 3)} | {fmt(d.get('backbone_tok/cos'), 3)} | "
                 f"{collapse_status(a['diag'])[0]} | " + " | ".join(accs) + " |")
    L.append("")

    rows = []
    for ref, other in pairs:
        if ref in preds and other in preds:
            for t in tasks:
                pa, pb, y = preds[ref]["preds"][t], preds[other]["preds"][t], preds[ref]["labels"][t]
                rows.append((ref, other, t, [paired_stats(pa[s], pb[s], y) for s in range(pa.shape[0])]))
    if rows:
        adj = holm([r[3][0]["p"] for r in rows])
        L += [f"**Paired McNemar** at epoch {epoch} (head seed 0; Holm over {len(rows)} tests)", "",
              "| compared | reference | task | acc reference | acc compared | Δ ± 95% CI | p | p (Holm) | Δ over head seeds |",
              "|---|---|---|---|---|---|---|---|---|"]
        for (ref, other, t, ps), ph in zip(rows, adj):
            r, ds = ps[0], [100 * x["delta"] for x in ps]
            L.append(f"| {arms[other]['label']} | {arms[ref]['label']} | {TASK_NAMES[t]} | {100 * r['acc_a']:.2f} | "
                     f"{100 * r['acc_b']:.2f} | {100 * r['delta']:+.2f} ± {100 * r['ci95']:.2f} | {r['p']:.3g} | "
                     f"{ph:.3g} | {sum(ds) / len(ds):+.2f} [{min(ds):+.2f}, {max(ds):+.2f}] |")
        L.append("")
    else:
        L += ["Paired tests need per-example predictions for these arms (`python analyze_grid.py preds`).", ""]
    return L, [f"`fig_{key}_training.png`", f"`fig_{key}_downstream.png`"]


def cmd_report(args):
    grid = Path(args.grid_dir)
    out_dir = Path(args.out_dir or grid / "report")
    out_dir.mkdir(parents=True, exist_ok=True)
    arms = {n: a for n in ARMS if (a := load_arm(grid, n))}
    if not arms:
        raise SystemExit(f"no arm logs under {grid}")
    tasks = [t for t in TASK_NAMES if all(a["down"] and f"{t}/test_acc" in a["down"][0] for a in arms.values())]
    ep = last_epoch(arms)

    preds = {n: torch.load(p, weights_only=False) for n in ALL_ARMS
             if (p := grid / f"preds_ep{args.epoch:03d}_{n}.pt").exists()}
    test_n = {t: len(next(iter(preds.values()))["labels"][t]) if preds else
              {"sst2": 872, "ag_news": 7600, "snli": 9824}[t] for t in tasks}

    fig_training(arms, out_dir / "fig_grid_training.png")
    fig_downstream(arms, tasks, test_n, ep, out_dir / "fig_grid_downstream.png")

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

    # 2. accuracy over training
    L += ["## 2. Downstream accuracy over training (%, frozen backbone + linear probe)", ""]
    for t in tasks:
        L += [f"**{TASK_NAMES[t]}** (n = {test_n[t]}, chance {100 * next(iter(arms.values()))['down'][0][f'{t}/chance_acc']:.1f})",
              "", "| epoch | " + " | ".join(arms) + " |", "|---|" + "---|" * len(arms)]
        epochs = sorted({d["epoch"] for a in arms.values() for d in a["down"]})
        for e in epochs:
            row = []
            for a in arms.values():
                rec = next((d for d in a["down"] if d["epoch"] == e), None)
                row.append(f"{100 * rec[f'{t}/test_acc']:.2f}" if rec else "—")
            L.append(f"| {e} | " + " | ".join(row) + " |")
        L.append("")

    # 3. paired contrasts
    if len(preds) >= 2:
        rows, pvals = [], []
        for title, A, B in CONTRASTS:
            if A not in preds or B not in preds:
                continue
            for t in tasks:
                pa, pb, y = preds[A]["preds"][t], preds[B]["preds"][t], preds[A]["labels"][t]
                per_seed = [paired_stats(pa[s], pb[s], y) for s in range(pa.shape[0])]
                rows.append((title, A, B, t, per_seed))
                pvals.append(per_seed[0]["p"])
        adj = holm(pvals)
        L += [f"## 3. Paired contrasts at epoch {args.epoch} (exact McNemar, head seed 0; Holm over all "
              f"{len(pvals)} tests)", "",
              "| contrast | B vs A | task | acc A | acc B | Δ (B − A) ± 95% CI | p | p (Holm) | Δ over head seeds |",
              "|---|---|---|---|---|---|---|---|---|"]
        for (title, A, B, t, ps), ph in zip(rows, adj):
            r = ps[0]
            ds = [100 * x["delta"] for x in ps]
            L.append(f"| {title} | {B} vs {A} | {TASK_NAMES[t]} | {100 * r['acc_a']:.2f} | {100 * r['acc_b']:.2f} | "
                     f"{100 * r['delta']:+.2f} ± {100 * r['ci95']:.2f} | {r['p']:.3g} | {ph:.3g} | "
                     f"{sum(ds) / len(ds):+.2f} [{min(ds):+.2f}, {max(ds):+.2f}] |")
        L.append("")

    # 4. interaction
    if all(k in preds for k in ARMS):
        L += ["## 4. Objective × target interaction (paired bootstrap over test examples, head seed 0)", "",
              "Interaction = (ES − MSE) with last-layer targets − (ES − MSE) with top-8 targets. "
              "Positive: the energy score helps more when the target is the last layer.", "",
              "| task | ES − MSE, top-8 | ES − MSE, last layer | interaction ± 95% CI |", "|---|---|---|---|"]
        for t in tasks:
            y = preds["es_top8"]["labels"][t].numpy()
            c = {k: (preds[k]["preds"][t][0].numpy() == y) for k in ARMS}
            top8 = 100 * (c["es_top8"].mean() - c["mse_top8"].mean())
            last = 100 * (c["es_last"].mean() - c["mse_last"].mean())
            point, lo, hi = paired_bootstrap_interaction(c)
            L.append(f"| {TASK_NAMES[t]} | {top8:+.2f} | {last:+.2f} | {100 * point:+.2f} [{100 * lo:+.2f}, {100 * hi:+.2f}] |")
        L.append("")
    elif preds:
        L += ["## 4. Interaction", "", "Needs predictions for all four arms (run `analyze_grid.py preds`).", ""]
    else:
        L += ["## 3–4. Paired tests", "", "No per-example predictions yet: run `python analyze_grid.py preds`.", ""]

    all_arms = {**arms, **{n: a for n in BASELINES if (a := load_arm(grid, n))}}
    figs = ["`fig_grid_training.png`", "`fig_grid_downstream.png`"]
    for number, key in enumerate(COMPARISONS, start=5):
        lines, names = section_compare(key, number, all_arms, preds, tasks, test_n, args.epoch, out_dir)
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
