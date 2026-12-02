# analyze_scale.py
# ─────────────────────────────────────────────────────────────────────────────
# Analysis of the scale study produced by run_scale.sh (see SCALE.md):
# the 2×2 grid {Energy T-JEPA, T-JEPA MSE} × {top-8, last-layer targets}, the baselines
# (MLM: BERT, SpanBERT; latent prediction: data2vec, BootBERT; joint embedding: VICReg,
# Barlow Twins), and the mechanism test of centroid degeneracy.
#
#   python src/analyze_scale.py preds  --run_dir runs/scale_1M   # GPU: per-unit test outcomes
#   python src/analyze_scale.py report --run_dir runs/scale_1M   # CPU: figures + report.md
#
# report writes to <run_dir>/report/:
#   fig_grid_training.png       val loss terms and representation diagnostics over training (2×2 grid)
#   fig_grid_downstream.png     every benchmark score over training (one panel per test set)
#   fig_grid_interaction.png    2×2 objective × target interaction plots at the last epoch
#   fig_centroid.png            centroid-degeneracy metrics over training + encoder-level merging
#   fig_centroid_ambiguity.png  the same metrics at the end, low vs high ambiguity
#   fig_vs_baselines_*.png      Energy T-JEPA vs every baseline and the I-JEPA-style T-JEPA MSE
#                               (_training, _downstream, _delta: Δ per test set)
# Every figure is drawn at the printed width (analyze_run.TEXT_W), with a vector .pdf next to the .png.
#   report.md                   end-of-training summary, benchmark, paired contrasts, interaction,
#                               centroid mechanism (with pre-registered criteria), baselines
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

from analyze_run import (C1, C2, C3, C4, INK, LW, MS, MUTED, NOISE_ES, METRIC_NAMES, TASK_NAMES, TEXT_W, chance,
                         ci95_score, col, finish, legend, paper_grid, read_jsonl, score, style, suptitle, tasks_in)
from divergence import arm_epoch, load as load_divergence, record_at, reported_epoch
from downstream import unit_score
from paired_test import holm, n_units, paired_bootstrap, paired_compare, with_squad_em

# name → (label, objective, target): the 2×2 grid
ARMS = {
    "energy_topk": ("Energy T-JEPA · top-8 (ours)",        "energy", "data2vec"),
    "mse_topk":    ("T-JEPA MSE · top-8 (ours)",           "mse",    "data2vec"),
    "energy_last": ("Energy T-JEPA · last layer",          "energy", "last_layer"),
    "mse_last":    ("T-JEPA MSE · last layer",             "mse",    "last_layer"),
}
# name → (label, group, kind): color = group, line style + marker = kind
BASELINES = {
    "bert_mlm":     ("BERT (MLM)",    "mlm",    "mlm"),
    "spanbert":     ("SpanBERT",      "mlm",    "span_mlm"),
    "electra":      ("ELECTRA",       "mlm",    "rtd"),
    "d2v":          ("Data2vec",      "latent", "data2vec_ffn"),
    "bootbert":     ("BootBERT",      "latent", "boot"),
    "vicreg":       ("VICReg",        "joint",  "vicreg"),
    "barlow_twins": ("Barlow Twins",  "joint",  "barlow"),
    "naive_tjepa":  ("Naive T-JEPA (I-JEPA-style)", "mse", "naive"),
}
ALL_ARMS = {**ARMS, **BASELINES}
PREDICTIVE = ["energy_topk", "energy_last", "mse_topk", "mse_last", "naive_tjepa", "d2v", "bootbert"]   # predictor + targets

# extra comparisons: key → (heading, intro, members, pairs (reference, compared), reference name)
COMPARISONS = {
    "vs_baselines": (
        "Energy T-JEPA vs the baselines",
        "Every baseline uses the same BERT-base backbone, sentences, epochs, effective batch, optimizer and "
        "schedule (settings: BASELINES.md). MLM: BERT (15% tokens, 80/10/10), SpanBERT (whole-word geometric "
        "spans + span boundary objective), ELECTRA (replaced token detection, 1/3-width generator). Latent prediction: Data2vec (linear head, Smooth L1, top-10 FFN "
        "targets), BootBERT (masked autoencoder regressing an EMA teacher's last layer + 0.1·MLM). Joint "
        "embedding: VICReg and Barlow Twins on two independently span-masked views. Naive T-JEPA (I-JEPA-style): "
        "the context encoder never sees the target span, a mask token + position queries the predictor, "
        "last-layer LN targets, squared error. Δ = Energy T-JEPA − baseline.",
        ["energy_topk", "bert_mlm", "spanbert", "electra", "d2v", "bootbert", "vicreg", "barlow_twins", "naive_tjepa"],
        [(b, "energy_topk") for b in ("bert_mlm", "spanbert", "electra", "d2v", "bootbert", "vicreg", "barlow_twins",
                                      "naive_tjepa")],
        "baseline"),
}

# color = objective (the comparison the paper is about); line style + marker = target
OBJ_COLOR = {"energy": C1, "mse": C2, "latent": C3, "mlm": C4, "joint": MUTED}
TARGET_LS = {"data2vec": "-", "last_layer": "--", "data2vec_ffn": "-", "boot": "--", "mlm": "-", "span_mlm": "--",
             "vicreg": "-", "barlow": "--", "naive": ":", "rtd": "-."}
TARGET_MARKER = {"data2vec": "o", "last_layer": "s", "data2vec_ffn": "D", "boot": "^", "mlm": "P", "span_mlm": "v",
                 "vicreg": "X", "barlow": "*", "naive": "x", "rtd": "h"}
TARGET_NAME = {"data2vec": "top-8", "last_layer": "last layer", "data2vec_ffn": "top-10 FFN", "boot": "last layer",
               "mlm": "—", "span_mlm": "—", "vicreg": "—", "barlow": "—", "naive": "last layer", "rtd": "—"}

# contrasts: (title, A = reference, B); Δ = score(B) − score(A)
CONTRASTS = [
    ("objective (top-8 targets)",      "mse_topk",    "energy_topk"),
    ("objective (last-layer targets)", "mse_last",    "energy_last"),
    ("target (Energy T-JEPA)",         "energy_last", "energy_topk"),
    ("target (T-JEPA MSE)",            "mse_last",    "mse_topk"),
]


def load_arm(grid: Path, name: str) -> dict | None:
    logs = grid / name / "logs"
    if not (logs / "train.jsonl").exists():
        return None
    read = lambda f: read_jsonl(logs / f) if (logs / f).exists() else []
    label, obj, tgt = ALL_ARMS[name]
    down = read("downstream.jsonl")
    return dict(name=name, label=label, objective=obj, target=tgt,
                color=OBJ_COLOR[obj], ls=TARGET_LS[tgt], marker=TARGET_MARKER[tgt],
                train=read("train.jsonl"), val=read("val.jsonl"), diag=read("diag.jsonl"),
                down=[r for r in down if not r.get("prediverge")],   # training-time evals
                down_all=sorted(down, key=lambda r: r["epoch"]),     # + the pre-divergence eval (curves, reports)
                div=load_divergence(grid / name))


def last_epoch(arms: dict) -> int | None:
    """Last epoch evaluated by every arm (arms stopped at a divergence do not count)."""
    ends = [max((d["epoch"] for d in a["down"]), default=None) for a in arms.values()
            if not (a.get("div") or {}).get("stopped")]
    return None if not ends or None in ends else min(ends)


# ── preds (GPU) ───────────────────────────────────────────────────────────────

def units_path(grid: Path, epoch: int, name: str) -> Path:
    return grid / f"units_ep{epoch:03d}_{name}.pt"


def cmd_preds(args):
    from transformers import BertTokenizerFast
    from paired_test import predictions

    grid = Path(args.run_dir)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    for name in ALL_ARMS:
        ep = reported_epoch(grid / name, args.epoch)          # pre-divergence epoch if it diverged
        ckpt = grid / name / f"backbone_ep{ep:03d}.pt"
        out = units_path(grid, ep, name)
        if out.exists():
            print(f"[{name}] per-unit outcomes already at {out}")
            continue
        if not ckpt.exists():
            print(f"[{name}] missing {ckpt}, skipped")
            continue
        cfg = yaml.safe_load(open(grid / name / "config.yaml"))      # the arm's own eval protocol
        tok = BertTokenizerFast.from_pretrained(cfg["data"]["tokenizer"])
        units = predictions(str(ckpt), tok, cfg["eval"], args.head_seeds, device)
        torch.save(dict(units=units, epoch=ep), out)
        print(f"[{name}] saved {out}")


# ── report (CPU) ──────────────────────────────────────────────────────────────

def collapse_status(diag: list[dict]) -> tuple[str, str]:
    """Final-state classification + the worst transient dip. Token statistics come from the
    targets when the model has a target encoder, else from the backbone (MLM, joint embedding)."""
    if not diag:
        return "n/a", ""
    ref, end = diag[0], diag[-1]
    tok = "target_tok" if "target_tok/std" in end else "backbone_tok"
    min_pr = min(d["backbone_sent/pr"] for d in diag)
    dip = f"min sentence PR {min_pr:.1f} (start {ref['backbone_sent/pr']:.1f})"
    if end[f"{tok}/std"] < 0.1 or end["backbone_sent/cos"] > 0.99:
        return "complete collapse", dip
    if (end["backbone_sent/pr"] < 0.25 * ref["backbone_sent/pr"]
            or end[f"{tok}/norm_rank"] < 0.25 * ref[f"{tok}/norm_rank"]):
        return "dimensional collapse", dip
    return "no collapse", dip


def fmt(x, nd=4):
    return "—" if x is None or (isinstance(x, float) and math.isnan(x)) else f"{x:.{nd}f}"


def rec_at(arm, ep):
    """The arm's record at epoch `ep`, or at its pre-divergence epoch if it diverged earlier (divergence.py)."""
    return record_at(arm.get("down_all", arm["down"]), arm.get("div"), ep)


# ── diverged runs in figures: solid up to the onset, faded after it (dotted line = onset),
#    hollow ring = the point reported, i.e. the last checkpoint before the onset ───────────

FADE = 0.3
FADE_NOTE = "faded = after the divergence onset (dotted line)"
RING_NOTE = "hollow = last checkpoint before divergence (reported); " + FADE_NOTE


def diverged(arm, ep) -> bool:
    """True if the arm is reported at its pre-divergence checkpoint instead of epoch `ep`."""
    return arm_epoch(arm.get("div"), ep) != ep


def ring(ax, x, y, color, marker="o", s=45):
    ax.scatter(x, y, s=s, marker=marker, facecolors="none", edgecolors=color, linewidths=1.0, zorder=4)


def divergence_note(arms, text=RING_NOTE):
    """The figure note on how diverged runs are drawn, only when some arm diverged."""
    return text if any(a.get("div") for a in arms) else None


def draw_curve(ax, arm, x, y, markers=False):
    """One arm's curve; after a divergence onset the rest is faded and the onset is marked."""
    kw = dict(color=arm["color"], lw=LW, marker=arm["marker"] if markers else None, ms=MS)
    on = (arm.get("div") or {}).get("onset_epoch")
    k = len(x) if on is None else next((i for i, v in enumerate(x) if v > on), len(x))
    ax.plot(x[:k], y[:k], arm["ls"], label=arm["label"], **kw)
    if k < len(x):
        ax.plot(x[max(k - 1, 0):], y[max(k - 1, 0):], arm["ls"], alpha=FADE, **kw)
        ax.axvline(on, color=arm["color"], ls=":", lw=0.8, alpha=0.7)


def plot_lines(ax, arms, source, key, title, markers=False):
    for a in arms.values():
        x, y = col(a[source], key)
        if x:
            draw_curve(ax, a, x, y, markers)
    style(ax, title)


def fig_training(arms, out):
    fig, a = paper_grid(6, 3, extra=0.9)
    plot_lines(a[0], arms, "val", "val/es_b1", "Val energy score at β = 1 (point predictor: E‖ŷ − z‖)", markers=True)
    a[0].axhline(NOISE_ES, color=MUTED, ls=":", lw=0.8)
    plot_lines(a[1], arms, "val", "val/es_b2", "Val squared error of the mean prediction ‖μ − z‖²/D", markers=True)
    plot_lines(a[2], arms, "val", "val/disp_b1", "Val dispersion ratio (1 = calibrated, 0 = point predictor)",
               markers=True)
    a[2].axhline(1.0, color=MUTED, ls=":", lw=0.8)
    plot_lines(a[3], arms, "diag", "target_tok/norm_rank", "Normalized effective rank — target tokens")
    plot_lines(a[4], arms, "diag", "backbone_sent/pr", "Participation ratio — sentences (downstream features)")
    plot_lines(a[5], arms, "diag", "backbone_sent/cos", "Mean pairwise cosine — sentences (→1 = collapse)")
    a[5].set_ylim(0, 1.02)
    suptitle(fig, "Objective × target grid — color: objective (blue = energy score, orange = point MSE); "
                  "line/marker: target (solid ● = top-8, dashed ■ = last layer)")
    finish(fig, out, legend_from=a[0], note=divergence_note(arms.values(), FADE_NOTE))


def fig_scores(arms, tasks, title, out):
    """Small multiples: each test set's primary metric over pretraining (hollow ring: reported pre-divergence point)."""
    fig, axes = paper_grid(len(tasks), 5, aspect=0.85, extra=1.1)
    for ax, t in zip(axes, tasks):
        for a in arms.values():
            recs = [d for d in a["down_all"] if score(d, t) is not None]
            draw_curve(ax, a, [d["epoch"] for d in recs], [score(d, t) for d in recs], markers=True)
            rep = (a.get("div") or {}).get("report_epoch")
            pt = next((d for d in recs if d["epoch"] == rep), None) if rep else None
            if pt:
                ring(ax, pt["epoch"], score(pt, t), a["color"])
        c = next((chance(d, t) for a in arms.values() for d in a["down"] if chance(d, t) is not None), None)
        if c is not None:
            ax.axhline(c, color=MUTED, ls=":", lw=0.8)
        style(ax, f"{TASK_NAMES[t]} — {METRIC_NAMES[t]}", xlabel="epoch")
    suptitle(fig, title)
    finish(fig, out, legend_from=axes[0], note=divergence_note(arms.values()))


def fig_interaction(arms, tasks, ep, out):
    """Small multiples of the 2×2 interaction plot at the last epoch: x = target, one line per objective."""
    fig, axes = paper_grid(len(tasks), 5, aspect=0.85, extra=0.7)
    ringed = False
    for ax, t in zip(axes, tasks):
        for obj in ("energy", "mse"):
            pts = []
            for k, tgt in enumerate(("data2vec", "last_layer")):
                arm = next((a for a in arms.values() if a["objective"] == obj and a["target"] == tgt), None)
                rec = rec_at(arm, ep) if arm else None
                if rec and score(rec, t) is not None:
                    pts.append((k, score(rec, t), ci95_score(rec, t) or 0, diverged(arm, ep)))
            if pts:
                off = -0.04 if obj == "energy" else 0.04
                ax.errorbar([p[0] + off for p in pts], [p[1] for p in pts], yerr=[p[2] for p in pts], fmt="o-",
                            color=OBJ_COLOR[obj], lw=LW, ms=MS + 1, capsize=2,
                            label="energy score" if obj == "energy" else "point MSE")
                for p in pts:
                    if p[3]:
                        ring(ax, p[0] + off, p[1], OBJ_COLOR[obj])
                        ringed = True
        ax.set_xticks([0, 1], [TARGET_NAME["data2vec"], TARGET_NAME["last_layer"]])
        ax.set_xlim(-0.4, 1.4)
        style(ax, f"{TASK_NAMES[t]} — {METRIC_NAMES[t]}", xlabel="target")
    suptitle(fig, f"Objective × target at epoch {ep} (parallel lines = no interaction; bars = 95% CI for accuracy)")
    finish(fig, out, legend_from=axes[0], note=RING_NOTE.split(";")[0] if ringed else None)


def interaction_bootstrap(u: dict, n_boot=2000, seed=0):
    """(ES − MSE)|last − (ES − MSE)|top-8 on the same test units, paired bootstrap 95% CI."""
    f = lambda idx=None: ((unit_score(u["energy_last"], idx) - unit_score(u["mse_last"], idx))
                          - (unit_score(u["energy_topk"], idx) - unit_score(u["mse_topk"], idx)))
    boots = paired_bootstrap(f, n_units(u["energy_topk"]), n_boot, seed)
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


# ── centroid degeneracy: the mechanism test ──────────────────────────────────

CD_TABLE = [   # (unit key, column label)
    ("centroid_gap", "centroid gap"),
    ("offmanifold", "dist. to nearest completion"),
    ("pred_norm", "‖mean output‖/‖z*‖"),
    ("sample_norm", "‖output‖/‖z*‖"),
    ("n_modes", "completions covered"),
]


def centroid_path(run: Path, epoch: int, name: str) -> Path:
    return run / name / f"centroid_ep{epoch:03d}.pt"


def _boot_mean(x: np.ndarray, n_boot=2000, seed=0):
    """Mean with a bootstrap 95% CI over probes."""
    rng = np.random.default_rng(seed)
    b = x[rng.integers(0, len(x), (n_boot, len(x)))].mean(1)
    return float(x.mean()), float(np.percentile(b, 2.5)), float(np.percentile(b, 97.5))


def _hi(units):
    return units["entropy"] >= np.median(units["entropy"])


def fig_centroid(arms, out):
    """Centroid-degeneracy metrics over training (ambiguous half of the probes) + encoder-level merging."""
    fig, a = paper_grid(6, 3, extra=0.9)
    pred = {n: x for n, x in arms.items() if n in PREDICTIVE}
    plot_lines(a[0], pred, "diag", "cd/centroid_gap_hi", "Centroid gap, ambiguous positions (> 0 = centroid)")
    a[0].axhline(0, color=MUTED, lw=0.8)
    plot_lines(a[1], pred, "diag", "cd/offmanifold_hi", "Distance to nearest plausible completion (ambiguous)")
    plot_lines(a[2], pred, "diag", "cd/sample_norm_hi", "‖output‖ / ‖target‖, ambiguous (< 1 = shrunk)")
    a[2].axhline(1.0, color=MUTED, ls=":", lw=0.8)
    plot_lines(a[3], pred, "diag", "cd/n_modes_hi", "Plausible completions covered by the K outputs")
    plot_lines(a[4], pred, "diag", "cd/tgt_alt_spread_rel",
               "Spread of plausible completions — target space (↓ = merging)")
    plot_lines(a[5], arms, "diag", "cd/bb_alt_spread_rel",
               "Spread of plausible completions — backbone, all models (↓ = merging)")
    suptitle(fig, "Centroid degeneracy over training — fixed probe set, one word masked, plausible completions "
                  "from an oracle MLM")
    finish(fig, out, legend_from=a[5], note=divergence_note(arms.values(), FADE_NOTE))


def fig_centroid_ambiguity(arms, cunits, epoch, out):
    """End of training: each metric on the less vs more ambiguous half of the probes (bars = 95% CI);
    hollow bars = measured at the last checkpoint before divergence."""
    names = [n for n in PREDICTIVE if n in cunits]
    keys = [("centroid_gap", "Centroid gap (> 0 = centroid)"), ("offmanifold", "Distance to nearest completion"),
            ("sample_norm", "‖output‖ / ‖target‖")]
    fig, axes = paper_grid(len(keys), len(keys), aspect=1.1, extra=0.5)
    for ax, (k, title) in zip(axes, keys):
        for x, n in enumerate(names):
            u, hi = cunits[n], _hi(cunits[n])
            dv = diverged(arms[n], epoch)
            for off, mask, alpha, lab in ((-0.17, ~hi, 0.45, "less ambiguous"), (0.17, hi, 1.0, "more ambiguous")):
                m, lo_, hi_ = _boot_mean(u[k][mask])
                ax.bar(x + off, m, width=0.32, color=arms[n]["color"], alpha=alpha, fill=not dv,
                       edgecolor=arms[n]["color"], linewidth=1.0 if dv else 0,
                       yerr=[[m - lo_], [hi_ - m]], capsize=2, ecolor=INK, error_kw=dict(lw=0.8),
                       label=lab if (x == 0 and k == keys[0][0]) else None)
        ax.axhline(0 if k == "centroid_gap" else (1.0 if k == "sample_norm" else 0), color=MUTED, lw=0.8)
        ax.set_xticks(range(len(names)), [arms[n]["label"] for n in names], rotation=45, ha="right")
        style(ax, title, xlabel="")
    suptitle(fig, "Centroid degeneracy at the end of training, by ambiguity of the masked position "
                  "(faded = less ambiguous half)")
    finish(fig, out, legend_from=axes[0],
           note="hollow bars = last checkpoint before divergence (reported)"
           if any(diverged(arms[n], epoch) for n in names) else None)


def _verdict(ok: bool | None) -> str:
    return {True: "**PASS**", False: "**FAIL**", None: "inconclusive (CI includes 0)"}[ok]


def _sign(lo, hi, positive=True):
    """True if the CI lies on the expected side of 0, False if on the other side, None if it straddles 0."""
    if lo > 0:
        return positive
    if hi < 0:
        return not positive
    return None


def section_centroid(all_arms, cunits, cunits0, epoch, number, out_dir) -> tuple[list[str], list[str]]:
    if not any(n in cunits for n in PREDICTIVE):
        return ([f"## {number}. Centroid degeneracy", "",
                 f"No `centroid_ep{epoch:03d}.pt` found: set `logging.centroid_probes` and re-run.", ""], [])
    fig_centroid(all_arms, out_dir / "fig_centroid.png")
    fig_centroid_ambiguity(all_arms, cunits, epoch, out_dir / "fig_centroid_ambiguity.png")
    L = [f"## {number}. Centroid degeneracy — the mechanism test", "",
         "Fixed probe set: validation sentences with one whole word masked. An oracle MLM (frozen pretrained "
         "bert-base-uncased, used only to build this set) proposes the plausible completions and the ambiguity "
         "(entropy) of each position. Each completion is encoded by the model's own target encoder, giving the "
         "plausible targets z₁…z_M. *Centroid gap* = cos(output, p-weighted centroid of the z_m) − max_m "
         "cos(output, z_m): positive means the output sits nearer the centroid than any completion (centroid "
         "degeneracy), negative means it sits on a specific completion. For the energy score every sample is "
         "scored; for point predictors the single output. `_hi` = the more ambiguous half of the probes. "
         "Values with 95% bootstrap CIs over probes.", "",
         f"**At epoch {epoch}**", "",
         "| arm | " + " | ".join(f"{lab} (lo)" if k in ("centroid_gap", "offmanifold") else lab
                                for k, lab in CD_TABLE) + " | " + " | ".join(
             f"{lab} (hi)" for k, lab in CD_TABLE[:2]) + " | target spread | backbone spread |",
         "|---|" + "---|" * (len(CD_TABLE) + 4)]
    for n in [x for x in ALL_ARMS if x in cunits]:
        u = cunits[n]
        hi = _hi(u)
        cells = []
        for k, _ in CD_TABLE:
            if k not in u:
                cells.append("—")
                continue
            mask = ~hi if k in ("centroid_gap", "offmanifold") else hi
            m, lo_, hi_ = _boot_mean(u[k][mask])
            cells.append(f"{m:+.3f} [{lo_:+.3f}, {hi_:+.3f}]" if k == "centroid_gap" else f"{m:.3f}")
        for k, _ in CD_TABLE[:2]:
            if k in u:
                m, lo_, hi_ = _boot_mean(u[k][hi])
                cells.append(f"{m:+.3f} [{lo_:+.3f}, {hi_:+.3f}]" if k == "centroid_gap" else f"{m:.3f}")
            else:
                cells.append("—")
        cells.append(f"{u['tgt_alt_spread_rel'].mean():.3f}" if "tgt_alt_spread_rel" in u else "—")
        cells.append(f"{u['bb_alt_spread_rel'].mean():.3f}")
        L.append(f"| {all_arms[n]['label']} | " + " | ".join(cells) + " |")
    L.append("")

    # paired contrasts on the same probes: Energy − MSE, ambiguous half
    L += ["**Energy − MSE on the same probes (ambiguous half; 95% paired bootstrap CI)**", "",
          "| target | centroid gap Δ | distance to nearest completion Δ | ‖output‖/‖z*‖ Δ |", "|---|---|---|---|"]
    paired = {}
    for tgt, e, m_ in (("top-8", "energy_topk", "mse_topk"), ("last layer", "energy_last", "mse_last")):
        if e in cunits and m_ in cunits:
            hi = _hi(cunits[e])
            row = []
            for k in ("centroid_gap", "offmanifold", "sample_norm"):
                d = cunits[e][k][hi] - cunits[m_][k][hi]
                paired[tgt, k] = _boot_mean(d)
                row.append("{:+.3f} [{:+.3f}, {:+.3f}]".format(*paired[tgt, k]))
            L.append(f"| {tgt} | " + " | ".join(row) + " |")
    L.append("")

    # encoder-level merging: change in the spread of plausible completions from epoch 0, per probe
    merge = {}
    if cunits0:
        L += [f"**Encoder-level merging: change in the spread of plausible completions, epoch 0 → {epoch}** "
              "(target space; negative = the encoder merged distinctions between plausible completions)", "",
              "| arm | Δ spread [95% CI] |", "|---|---|"]
        for n in [x for x in PREDICTIVE if x in cunits and x in cunits0]:
            merge[n] = _boot_mean(cunits[n]["tgt_alt_spread_rel"] - cunits0[n]["tgt_alt_spread_rel"])
            L.append(f"| {all_arms[n]['label']} | {merge[n][0]:+.3f} [{merge[n][1]:+.3f}, {merge[n][2]:+.3f}] |")
        L.append("")

    # pre-registered criteria
    L += ["**Pre-registered criteria**", ""]
    for n in ("naive_tjepa", "mse_topk", "mse_last"):
        if n in cunits:
            u, hi = cunits[n], _hi(cunits[n])
            m, lo_, hi_ = _boot_mean(u["centroid_gap"][hi])
            status = collapse_status(all_arms[n]["diag"])[0] if n in all_arms else "n/a"
            # a collapsed model outputs one vector for every input, so outputs, completions and their
            # centroid coincide and the gap is 0 by construction: no evidence either way
            verdict = ("undefined (complete collapse: outputs and targets are constant)"
                       if status == "complete collapse" else _verdict(_sign(lo_, hi_)))
            L.append(f"- C1 ({all_arms[n]['label']}): MSE outputs are centroids on ambiguous positions "
                     f"(centroid gap > 0): {m:+.3f} [{lo_:+.3f}, {hi_:+.3f}] → {verdict}")
    for tgt in ("top-8", "last layer"):
        if (tgt, "centroid_gap") in paired:
            m, lo_, hi_ = paired[tgt, "centroid_gap"]
            L.append(f"- C2 ({tgt}): Energy samples are less centroid-like than MSE outputs (Δ gap < 0): "
                     f"{m:+.3f} [{lo_:+.3f}, {hi_:+.3f}] → {_verdict(_sign(lo_, hi_, positive=False))}")
    if "mse_topk" in cunits and "mse_topk" in all_arms:
        status = collapse_status(all_arms["mse_topk"]["diag"])[0]
        u, hi = cunits["mse_topk"], _hi(cunits["mse_topk"])
        _, lo_, hi_ = _boot_mean(u["centroid_gap"][hi])
        ok = status == "no collapse" and lo_ > 0
        L.append(f"- C3: top-8 normalized targets keep MSE from collapsing ({status}) yet its outputs remain "
                 f"centroids → {_verdict(ok)}")
    if "energy_topk" in merge and "mse_topk" in merge and "energy_topk" in cunits0:
        d = (cunits["energy_topk"]["tgt_alt_spread_rel"] - cunits0["energy_topk"]["tgt_alt_spread_rel"]) - \
            (cunits["mse_topk"]["tgt_alt_spread_rel"] - cunits0["mse_topk"]["tgt_alt_spread_rel"])
        m, lo_, hi_ = _boot_mean(d)
        L.append(f"- C4 (top-8): MSE merges plausible completions more than the energy score (Energy − MSE "
                 f"change in spread > 0): {m:+.3f} [{lo_:+.3f}, {hi_:+.3f}] → {_verdict(_sign(lo_, hi_))}. "
                 "Theory (proposal §4) predicts the energy score weakens this incentive, not that it removes it.")
    L.append("")
    return L, ["`fig_centroid.png`", "`fig_centroid_ambiguity.png`"]


# ── extra comparisons (data2vec baseline, [MASK] vs visible-only) ────────────

def fig_compare_training(arms, heading, out):
    """Diagnostics in the downstream feature space (the backbone): comparable across methods.
    The target-space panel is indicative only, since methods may build different targets."""
    fig, a = paper_grid(6, 3, extra=1.0)
    plot_lines(a[0], arms, "diag", "backbone_sent/pr", "Participation ratio — sentences (downstream features)")
    plot_lines(a[1], arms, "diag", "backbone_sent/norm_rank", "Normalized effective rank — sentences")
    plot_lines(a[2], arms, "diag", "backbone_sent/cos", "Mean pairwise cosine — sentences (→1 = collapse)")
    a[2].set_ylim(0, 1.02)
    plot_lines(a[3], arms, "diag", "backbone_tok/cos", "Mean pairwise cosine — backbone tokens")
    a[3].set_ylim(0, 1.02)
    plot_lines(a[4], arms, "diag", "backbone_sent/std", "Std of L2-normalized sentences × √D (→0 = collapse)")
    a[4].set_ylim(0, 1.05)
    plot_lines(a[5], arms, "diag", "target_tok/norm_rank", "Normalized effective rank — targets")
    suptitle(fig, f"{heading} — representation and collapse diagnostics (eval mode, 2048 fixed val sentences)")
    finish(fig, out, legend_from=a[0], note=divergence_note(arms.values(), FADE_NOTE))


def fig_delta(arms, pairs, tasks, units, ep, pred_epoch, ref_name, out):
    """Δ (compared − reference) per task, one marker per reference (its own color and marker):
    paired bootstrap CI when units exist, else accuracy CIs; hollow ring = a pre-divergence checkpoint."""
    fig, (ax,) = paper_grid(1, 1, aspect=0.32, extra=0.9)
    paired_any = ringed = False
    for k, (ref, other) in enumerate(pairs):
        xs, ys, lo, hi, dv = [], [], [], [], []
        for j, t in enumerate(tasks):
            if ref in units and other in units and t in units[ref] and t in units[other]:
                r = paired_compare(units[ref][t][0], units[other][t][0])
                d, l, h = r["delta"], r["ci_lo"], r["ci_hi"]
                paired_any, at = True, pred_epoch
            else:
                at = ep
                a, b = rec_at(arms[ref], ep), rec_at(arms[other], ep)
                if not a or not b or score(a, t) is None or score(b, t) is None:
                    continue
                d = score(b, t) - score(a, t)
                ca, cb = ci95_score(a, t), ci95_score(b, t)
                half = math.hypot(ca, cb) if ca is not None and cb is not None else 0.0
                l, h = d - half, d + half
            xs.append(j + 0.8 * (k - (len(pairs) - 1) / 2) / max(len(pairs), 1)), ys.append(100 * d)
            lo.append(100 * (d - l)), hi.append(100 * (h - d))
            dv.append(diverged(arms[ref], at) or diverged(arms[other], at))
        ax.errorbar(xs, ys, yerr=[lo, hi], fmt=arms[ref]["marker"], color=arms[ref]["color"], ms=MS + 1,
                    capsize=1.5, elinewidth=0.8, label=arms[ref]["label"])
        if any(dv):
            ring(ax, [x for x, f in zip(xs, dv) if f], [y for y, f in zip(ys, dv) if f], arms[ref]["color"])
            ringed = True
    ax.axhline(0, color=MUTED, lw=0.8)
    ax.set_xticks(range(len(tasks)), [TASK_NAMES[t] + (f"\n{METRIC_NAMES[t]}" if t.startswith("squad") else "")
                                      for t in tasks])
    compared = {o for _, o in pairs}
    who = arms[compared.pop()]["label"] if len(compared) == 1 else "compared"
    style(ax, f"Δ = {who} − {ref_name}, epoch {pred_epoch if paired_any else ep} "
              f"(× 100, 95% CI{', paired' if paired_any else ''}; marker = the {ref_name})", xlabel="")
    finish(fig, out, legend_from=ax, note=RING_NOTE.split(";")[0] if ringed else None)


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
               out_dir / f"fig_{key}_downstream.png")
    fig_delta(arms, pairs, tasks, units, ep, epoch, ref_name, out_dir / f"fig_{key}_delta.png")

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
    return L, [f"`fig_{key}_training.png`", f"`fig_{key}_downstream.png`", f"`fig_{key}_delta.png`"]


def cmd_report(args):
    grid = Path(args.run_dir)
    out_dir = Path(args.out_dir or grid / "report")
    out_dir.mkdir(parents=True, exist_ok=True)
    arms = {n: a for n in ARMS if (a := load_arm(grid, n))}
    if not arms:
        raise SystemExit(f"no arm logs under {grid}")
    tasks = [t for t in TASK_NAMES if all(a["down"] and t in tasks_in(a["down"][0]) for a in arms.values())]
    ep = last_epoch(arms)
    units = {n: with_squad_em(torch.load(p, weights_only=False)["units"]) for n in ALL_ARMS
             if (p := units_path(grid, reported_epoch(grid / n, args.epoch), n)).exists()}

    fig_training(arms, out_dir / "fig_grid_training.png")
    fig_scores(arms, tasks, "Objective × target grid — downstream over pretraining (dotted = majority-class baseline)",
               out_dir / "fig_grid_downstream.png")
    fig_interaction(arms, tasks, ep, out_dir / "fig_grid_interaction.png")

    L = [f"# Scale study — report", "",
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
            top8 = unit_score(u["energy_topk"]) - unit_score(u["mse_topk"])
            last = unit_score(u["energy_last"]) - unit_score(u["mse_last"])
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
    cunits = {n: torch.load(p, weights_only=False)["units"] for n in ALL_ARMS
              if (p := centroid_path(grid, reported_epoch(grid / n, args.epoch), n)).exists()}
    cunits0 = {n: torch.load(p, weights_only=False)["units"] for n in ALL_ARMS
               if (p := centroid_path(grid, 0, n)).exists()}
    lines, names = section_centroid(all_arms, cunits, cunits0, args.epoch, 5, out_dir)
    L += lines
    figs += names
    for number, key in enumerate(COMPARISONS, start=6):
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
        s.add_argument("--run_dir", default="runs/scale_1M")
        s.add_argument("--epoch", type=int, default=50, help="final epoch: paired tests and centroid tables")
        if name == "preds":
            s.add_argument("--head_seeds", type=int, default=5)
        else:
            s.add_argument("--out_dir", default=None)
    args = p.parse_args()
    cmd_preds(args) if args.cmd == "preds" else cmd_report(args)


if __name__ == "__main__":
    main()
