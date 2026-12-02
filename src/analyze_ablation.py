# analyze_ablation.py
# ─────────────────────────────────────────────────────────────────────────────
# Analysis of the Energy T-JEPA ablation produced by run_ablation.sh (see ABLATION.md).
# Every arm is described by how its config differs from the reference (energy_K4: energy
# score, β = 1, K = 4, top-8 targets); mse_topk is the T-JEPA MSE reference.
#
#   python src/analyze_ablation.py preds  --run_dir runs/ablation_1M --arms …   # GPU: 5-head-seed outcomes
#   python src/analyze_ablation.py report --run_dir runs/ablation_1M --arms … --out_dir results/ablation_1M
#
# report writes:
#   report.md                1. setup and cost  2. downstream tables (token · GLUE · QA)
#                            3. summary + selection  4. paired tests vs the reference (and the
#                            selected setting vs MSE)  5. mechanism (centroid degeneracy)
#   fig_ablation_<key>.png   every score against the swept value, one figure per swept key
#                            (MSE = dashed line, error bars = range over 5 head seeds); printed width, + .pdf
# ─────────────────────────────────────────────────────────────────────────────

from __future__ import annotations

import argparse
import math
import re
import statistics
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
import yaml

from analyze_run import (C1, C2, INK, LW, MS, MUTED, METRIC_NAMES, TASK_NAMES, finish, paper_grid, read_jsonl, score,
                         style, suptitle, tasks_in)
from analyze_scale import (RING_NOTE, _boot_mean, _hi, centroid_path, contrast_rows, contrast_table, diverged, ring,
                           units_path)
from collect_downstream import GLUE, QA, TOKEN, glue_avg, table
from divergence import load as load_divergence, record_at, reported_epoch
from paired_test import with_squad_em
from downstream import unit_score

# config keys an arm may change, as (dotted key, short name used in labels and figure files)
SWEPT = [("loss.num_samples", "K"), ("loss.beta", "β"), ("model.noise_dim", "noise dim"),
         ("data.mask_ratio", "mask ratio"),
         ("data.max_span_length", "max span"), ("optim.lr", "lr"), ("ema.start", "EMA start")]
FILE_KEY = {"loss.num_samples": "K", "loss.beta": "beta", "model.noise_dim": "noise",
            "data.mask_ratio": "mask", "data.max_span_length": "span", "optim.lr": "lr", "ema.start": "ema"}
LOG2_X = {"loss.num_samples", "model.noise_dim"}


def get(cfg: dict, dotted: str):
    node = cfg
    for k in dotted.split("."):
        node = node.get(k) if isinstance(node, dict) else None
    return node


# ── arms ──────────────────────────────────────────────────────────────────────

def load_arm(run: Path, name: str) -> dict | None:
    d = run / name
    if not (d / "logs" / "downstream.jsonl").exists() or not (d / "config.yaml").exists():
        return None
    read = lambda f: read_jsonl(d / "logs" / f) if (d / "logs" / f).exists() else []
    log = (d / "train.log").read_text(errors="ignore") if (d / "train.log").exists() else ""
    m = re.findall(r"batch_size=(\d+) = (\d+) × (\d+)", log)
    n = re.findall(r"([\d,]+) sentences\s+\|", log)
    down = read("downstream.jsonl")
    return dict(name=name, cfg=yaml.safe_load(open(d / "config.yaml")),
                down=[r for r in down if not r.get("prediverge")], down_all=down, div=load_divergence(d),
                train=read("train.jsonl"), val=read("val.jsonl"), imported=(d / "IMPORTED").exists(),
                accum=int(m[-1][1]) if m else None, n_train=int(n[-1].replace(",", "")) if n else None)


def diffs(arm: dict, ref: dict) -> list[tuple[str, str, object]]:
    """[(dotted key, short name, value)] where the arm's config differs from the reference."""
    return [(k, n, get(arm["cfg"], k)) for k, n in SWEPT if get(arm["cfg"], k) != get(ref["cfg"], k)]


def is_mse(arm: dict) -> bool:
    return get(arm["cfg"], "loss.objective") == "mse"


def label(arm: dict, ref: dict) -> tuple[str, str]:
    """(name, configuration) for tables."""
    if is_mse(arm):
        return "T-JEPA (MSE)", f"top-{get(arm['cfg'], 'model.target_top_k')} targets · MSE reference"
    if arm["name"] == ref["name"]:
        return "Energy T-JEPA", f"K = {get(ref['cfg'], 'loss.num_samples')}, β = {get(ref['cfg'], 'loss.beta')} · reference"
    return "Energy T-JEPA", ", ".join(f"{n} = {v}" for _, n, v in diffs(arm, ref)) or "same as the reference"


def order(arms: dict, ref: dict) -> list[str]:
    """MSE first, then the reference, then the other energy arms grouped by swept key, by value."""
    def key(n):
        a = arms[n]
        d = diffs(a, ref)
        first = d[0] if d else ("", "", 0)
        return (not is_mse(a), n != ref["name"], [k for k, _ in SWEPT].index(first[0]) if d else -1,
                float(first[2]) if isinstance(first[2], (int, float)) else 0.0, n)
    return sorted(arms, key=key)


def final(arm: dict, epoch: int) -> dict | None:
    """The arm's record at `epoch`, or at its pre-divergence epoch if it diverged earlier (divergence.py)."""
    return record_at(arm.get("down_all", arm["down"]), arm.get("div"), epoch)


def throughput(arm: dict) -> float | None:
    s = [r["seq_per_s"] for r in arm["train"] if "seq_per_s" in r]
    return statistics.median(s) if s else None


def load_units(run: Path, epoch: int, names) -> dict:
    return {n: with_squad_em(torch.load(p, weights_only=False)["units"])
            for n in names if (p := units_path(run, reported_epoch(run / n, epoch), n)).exists()}


# ── preds (GPU) ───────────────────────────────────────────────────────────────

def cmd_preds(args):
    from transformers import BertTokenizerFast
    from paired_test import predictions

    run = Path(args.run_dir)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    for name in args.arms:
        ep = reported_epoch(run / name, args.epoch)          # pre-divergence epoch if it diverged
        ckpt = run / name / f"backbone_ep{ep:03d}.pt"
        out = units_path(run, ep, name)
        if out.exists():
            print(f"[{name}] per-unit outcomes already at {out}")
            continue
        if not ckpt.exists():
            print(f"[{name}] missing {ckpt}, skipped")
            continue
        cfg = yaml.safe_load(open(run / name / "config.yaml"))      # the arm's own eval protocol
        tok = BertTokenizerFast.from_pretrained(cfg["data"]["tokenizer"])
        units = predictions(str(ckpt), tok, cfg["eval"], args.head_seeds, device)
        torch.save(dict(units=units, epoch=ep), out)
        print(f"[{name}] saved {out}")


# ── report (CPU) ──────────────────────────────────────────────────────────────

def fmt(x, nd=1, scale=100.0, sign=False):
    if x is None or (isinstance(x, float) and math.isnan(x)):
        return "–"
    return f"{scale * x:+.{nd}f}" if sign else f"{scale * x:.{nd}f}"


def section_setup(arms, names, ref, epoch) -> list[str]:
    L = ["## 1. Setup and cost", "",
         "Same budget for every arm (sentences, epochs, effective batch, optimizer, schedule, seed 0). "
         "*Imported* arms are the finished scale-study runs, not retrained. Train hours = epochs × "
         "sentences / median throughput (training only, without evaluation).", "",
         "| arm | model | configuration | source | grad accum | seq/s | train h | val ES (β=1) | val dispersion ratio |",
         "|---|---|---|---|---:|---:|---:|---:|---:|"]
    for n in names:
        a = arms[n]
        name, cfg = label(a, ref)
        tp = throughput(a)
        hours = get(a["cfg"], "optim.epochs") * a["n_train"] / tp / 3600 if tp and a["n_train"] else None
        v = a["val"][-1] if a["val"] else {}
        L.append(f"| `{n}` | {name} | {cfg} | {'imported' if a['imported'] else 'trained'} | "
                 f"{a['accum'] or '–'} | {f'{tp:.0f}' if tp else '–'} | {f'{hours:.1f}' if hours else '–'} | "
                 f"{fmt(v.get('val/es_b1'), 4, 1)} | {fmt(v.get('val/disp_b1'), 3, 1)} |")
    L += ["", "val ES is comparable across K (the estimator is unbiased for every K ≥ 2); "
          "dispersion ratio = E‖X−X′‖ / E‖X−z*‖ (1 = calibrated spread, 0 = point predictor).", ""]
    return L


def section_tables(arms, names, ref, epoch) -> list[str]:
    rows = [(*label(arms[n], ref), (r := final(arms[n], epoch)) and r["epoch"], r) for n in names]
    rows = [(f"{a} (`{n}`)", b, e, r) for n, (a, b, e, r) in zip(names, rows)]
    chance = next((r for *_, r in rows if r), None)
    first = 1 if names and is_mse(arms[names[0]]) else 0     # the MSE reference does not compete for bold
    L = [f"## 3. Downstream at epoch {epoch}", "",
         "Frozen backbone + linear head (head seed 0, as logged during training). All scores ×100; "
         "**bold** = best Energy T-JEPA setting per column.", ""]
    L += table("Token benchmark (POS, NER)", TOKEN, rows, chance, first_trained=first)
    L += table("GLUE benchmark", GLUE, rows, chance, extra=("GLUE avg", glue_avg), first_trained=first)
    L += table("QA benchmark (SQuAD v1.1)", QA, rows, chance, first_trained=first)
    return L


def seed_scores(units: dict, name: str, t: str):
    """(mean, min, max) of the primary metric over head seeds, or None."""
    if name not in units or t not in units[name]:
        return None
    s = [unit_score(u) for u in units[name][t]]
    return float(np.mean(s)), min(s), max(s)


def section_summary(arms, names, ref, epoch, units, sig) -> tuple[list[str], str | None]:
    rref = final(ref, epoch)
    tests = tasks_in(rref) if rref else []
    L = ["## 2. Summary and selection", "",
         f"Δ = arm − reference (`{ref['name']}`) per test set, ×100, mean over 5 head seeds when available "
         "(else the logged head-seed-0 score). *mean Δ* averages the 12 primary metrics (accuracy, F1, MCC, "
         "Spearman on one scale; SQuAD counted once, by F1); *better / worse* counts paired tests significant "
         "after Holm (section 4), SQuAD EM included.", "",
         "| arm | configuration | token avg | GLUE avg | SQuAD F1 | SQuAD EM | mean Δ vs reference | better / worse (Holm) |",
         "|---|---|---:|---:|---:|---:|---:|---:|"]

    def sc(n, t):
        s = seed_scores(units, n, t)
        return s[0] if s else score(final(arms[n], epoch) or {}, t)

    best, best_d, top, top_d = None, -math.inf, None, -math.inf
    for n in names:
        rec = final(arms[n], epoch)
        if rec is None:
            continue
        d = [sc(n, t) - sc(ref["name"], t) for t in tests
             if t != "squad_em" and sc(n, t) is not None and sc(ref["name"], t) is not None]
        md = float(np.mean(d)) if d else math.nan
        tok = np.mean([score(rec, t) for t in ("pos", "ner") if score(rec, t) is not None])
        b, w = sig.get(n, (0, 0))
        L.append(f"| `{n}` | {label(arms[n], ref)[1]} | {fmt(tok)} | {fmt(glue_avg(rec))} | {fmt(score(rec, 'squad'))} | "
                 f"{fmt(score(rec, 'squad_em'))} | "
                 f"{fmt(md, 2, sign=True) if n != ref['name'] else '0 (reference)'} | "
                 f"{f'{b} / {w}' if n != ref['name'] else '–'} |")
        if is_mse(arms[n]) or n == ref["name"] or math.isnan(md):
            continue
        if md > top_d:
            top, top_d = n, md
        if b > 0 and w == 0 and md > best_d:        # selection rule: a significant gain and no significant loss
            best, best_d = n, md
    L.append("")
    if top:
        if best:
            b, _ = sig[best]
            L += [f"**Selected setting: `{best}`** ({label(arms[best], ref)[1]}): significantly better than the "
                  f"reference on {b} test set(s), worse on none (Holm), and the highest mean Δ ({100 * best_d:+.2f}) "
                  "among such arms.", ""]
        else:
            best = ref["name"]
            L += [f"**Selected setting: the reference `{ref['name']}`.** No arm is significantly better than it on "
                  f"any test set without being significantly worse on another (Holm). Highest mean Δ: `{top}` "
                  f"({100 * top_d:+.2f}), within noise.", ""]
        L += ["",
              "Caveat: the selection is made on the same dev/test sets that are reported (GLUE dev, CoNLL test, "
              "SQuAD dev) with one pretraining seed, so the selected score is optimistic; confirm it with new "
              "pretraining seeds before claiming it. Settings that are not specific to the energy score "
              "(masking, lr, EMA) should also be given to the MSE reference before comparing the two "
              "objectives; the predictor and the target are fixed and identical for both.", ""]
    return L, best


def section_paired(arms, names, ref, units, epoch, best) -> tuple[list[str], dict]:
    tests = [t for t in tasks_in(final(ref, epoch) or {})]
    pairs = [(ref["name"], n) for n in names if n != ref["name"] and not is_mse(arms[n])]
    mse = next((n for n in names if is_mse(arms[n])), None)
    if mse:
        pairs.append((mse, ref["name"]))
        if best and best != ref["name"]:
            pairs.append((mse, best))
    rows = contrast_rows(pairs, units, tests)
    if not rows:
        return ["## 4. Paired tests", "", "No per-unit predictions found: run `analyze_ablation.py preds` first.", ""], {}
    from paired_test import holm
    adj = holm([r[3]["p"] for r in rows])
    sig = {}
    for (A, B, _, r, _), ph in zip(rows, adj):
        if A == ref["name"] and ph < 0.05:
            b, w = sig.get(B, (0, 0))
            sig[B] = (b + (r["delta"] > 0), w + (r["delta"] < 0))
    lab = lambda n: f"`{n}`"
    L = ["## 4. Paired tests at epoch %d" % epoch, "",
         f"Every arm against the reference `{ref['name']}`, the reference against the MSE reference, and the "
         "selected setting against MSE. Head seed 0 for the test; the last column is the Δ range over 5 head "
         f"seeds. Holm over all {len(rows)} tests.", ""]
    L += contrast_table(rows, lab) + [""]
    return L, sig


def section_mechanism(run, arms, names, ref, epoch) -> list[str]:
    L = ["## 5. Mechanism: centroid degeneracy at epoch %d" % epoch, "",
         "Same probe set as the scale study (one word masked, plausible completions from an oracle MLM), "
         "ambiguous half of the probes. *Centroid gap* > 0: the output sits nearer the centroid of the plausible "
         "completions than any of them. ‖output‖/‖z*‖ < 1: shrunk toward the mean. *Δ spread*: change in the "
         "spacing of plausible completions in target space since epoch 0 (negative = the encoder merges them).", "",
         "| arm | configuration | centroid gap (hi) [95% CI] | ‖output‖/‖z*‖ (hi) | ‖mean output‖/‖z*‖ (hi) | "
         "completions covered | dist. to nearest completion (hi) | target spread | Δ spread |",
         "|---|---|---|---:|---:|---:|---:|---:|---:|"]
    for n in names:
        p, p0 = centroid_path(run, reported_epoch(run / n, epoch), n), centroid_path(run, 0, n)
        if not p.exists():
            continue
        u = torch.load(p, weights_only=False)["units"]
        if "centroid_gap" not in u:
            continue
        hi = _hi(u)
        g, lo, up = _boot_mean(u["centroid_gap"][hi])
        ds = "–"
        if p0.exists():
            u0 = torch.load(p0, weights_only=False)["units"]
            ds = f"{u['tgt_alt_spread_rel'].mean() - u0['tgt_alt_spread_rel'].mean():+.3f}"
        L.append(f"| `{n}` | {label(arms[n], ref)[1]} | {g:+.3f} [{lo:+.3f}, {up:+.3f}] | "
                 f"{u['sample_norm'][hi].mean():.3f} | {u['pred_norm'][hi].mean():.3f} | {u['n_modes'].mean():.2f} | "
                 f"{u['offmanifold'][hi].mean():.3f} | {u['tgt_alt_spread_rel'].mean():.3f} | {ds} |")
    return L + [""]


def fig_sweep(arms, names, ref, epoch, units, dotted, short, out) -> bool:
    """Every primary score (+ GLUE avg and throughput) against one swept value; others at the reference."""
    pts = [(get(ref["cfg"], dotted), ref["name"])]
    pts += [(get(arms[n]["cfg"], dotted), n) for n in names
            if not is_mse(arms[n]) and [k for k, *_ in diffs(arms[n], ref)] == [dotted]]
    if len(pts) < 2:
        return False
    pts.sort(key=lambda x: float(x[0]))
    mse = next((n for n in names if is_mse(arms[n])), None)
    tests = tasks_in(final(ref, epoch) or {})
    glue = [("glue", "GLUE avg")] if not math.isnan(glue_avg(final(ref, epoch) or {})) else []
    panels = [(t, f"{TASK_NAMES[t]} · {METRIC_NAMES[t]}") for t in tests] + glue + [("seq_s", "throughput (seq/s)")]
    fig, axes = paper_grid(len(panels), 5, aspect=0.85, extra=0.8)
    xs = [float(v) for v, _ in pts]
    for ax, (t, title) in zip(axes, panels):
        style(ax, title, xlabel=short)
        if t == "seq_s":
            ys = [throughput(arms[n]) or math.nan for _, n in pts]
            ax.plot(xs, ys, "-o", color=C1, lw=LW, ms=MS)
        else:
            vals = []
            for _, n in pts:
                s = seed_scores(units, n, t) if t != "glue" else None
                rec = final(arms[n], epoch) or {}
                v = s if s else ((glue_avg(rec) if t == "glue" else score(rec, t)),) * 3
                vals.append([100 * x if x is not None else math.nan for x in v])
            m, lo, hi = (np.array(c) for c in zip(*vals))
            ax.errorbar(xs, m, yerr=[m - lo, hi - m], fmt="-o", color=C1, ms=MS, capsize=1.5, lw=LW,
                        label="Energy T-JEPA")
            dv = [diverged(arms[n], epoch) for _, n in pts]
            if any(dv):
                ring(ax, [x for x, f in zip(xs, dv) if f], [y for y, f in zip(m, dv) if f], C1)
            if mse:
                rec = final(arms[mse], epoch) or {}
                s = seed_scores(units, mse, t) if t != "glue" else None
                y = s[0] if s else (glue_avg(rec) if t == "glue" else score(rec, t))
                if y is not None and not math.isnan(y):
                    ax.axhline(100 * y, color=C2, ls="--", lw=LW, label="T-JEPA MSE (reference)")
        if dotted in LOG2_X:
            ax.set_xscale("log", base=2)
        ax.set_xticks(xs, [str(v) for v, _ in pts])
    suptitle(fig, f"Ablation of {short} at epoch {epoch} (other settings at the reference; error bars: 5 head seeds)")
    finish(fig, out, legend_from=axes[0],
           note=RING_NOTE.split(";")[0] if any(diverged(arms[n], epoch) for _, n in pts) else None)
    return True


def cmd_report(args):
    run = Path(args.run_dir)
    out_dir = Path(args.out_dir or run / "report")
    out_dir.mkdir(parents=True, exist_ok=True)
    arms = {n: a for n in args.arms if (a := load_arm(run, n))}
    if args.reference not in arms:
        raise SystemExit(f"reference arm {args.reference} not found under {run}")
    ref = arms[args.reference]
    names = order(arms, ref)
    epoch = args.epoch
    units = load_units(run, epoch, names)
    missing = [n for n in args.arms if n not in arms]

    paired, sig = section_paired(arms, names, ref, units, epoch, None)
    summary, best = section_summary(arms, names, ref, epoch, units, sig)
    if best and best != ref["name"]:
        paired, sig = section_paired(arms, names, ref, units, epoch, best)
    L = ["# Ablation of Energy T-JEPA — report", "",
         f"Arms: {', '.join(f'`{n}`' for n in names)}. Reference: `{ref['name']}`. Epoch {epoch}."
         + (f" Not found (not trained yet?): {', '.join(missing)}." if missing else ""), ""]
    L += section_setup(arms, names, ref, epoch)
    L += summary
    L += section_tables(arms, names, ref, epoch)
    L += paired
    L += section_mechanism(run, arms, names, ref, epoch)
    figs = []
    for dotted, short in SWEPT:
        f = out_dir / f"fig_ablation_{FILE_KEY[dotted]}.png"
        if fig_sweep(arms, names, ref, epoch, units, dotted, short, f):
            figs.append(f.name)
    if figs:
        L += ["Figures: " + ", ".join(f"`{f}`" for f in figs), ""]
    (out_dir / "report.md").write_text("\n".join(L) + "\n")
    print("\n".join(L))
    print(f"\nsaved to {out_dir}")


def main():
    p = argparse.ArgumentParser()
    sub = p.add_subparsers(dest="cmd", required=True)
    for name in ("preds", "report"):
        s = sub.add_parser(name)
        s.add_argument("--run_dir", default="runs/ablation_1M")
        s.add_argument("--epoch", type=int, default=50)
        s.add_argument("--arms", nargs="+", default=["energy_K4", "energy_K8", "energy_K16", "energy_K32", "mse_topk"])
        if name == "preds":
            s.add_argument("--head_seeds", type=int, default=5)
        else:
            s.add_argument("--reference", default="energy_K4")
            s.add_argument("--out_dir", default=None)
    args = p.parse_args()
    cmd_preds(args) if args.cmd == "preds" else cmd_report(args)


if __name__ == "__main__":
    main()
