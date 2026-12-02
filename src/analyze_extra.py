# analyze_extra.py
# ─────────────────────────────────────────────────────────────────────────────
# Report of the extra ablations (run_ablation_extra.sh, ABLATIONS_EXTRA.md), CPU only once
# `analyze_ablation.py preds` has written the per-unit outcomes (5 head seeds) next to the checkpoints.
#   1. every arm: GLUE average, POS, NER, SQuAD F1 and the centroid metrics at the end of training
#   B. noise: Energy T-JEPA with vs without its noise (same β), and without noise vs T-JEPA MSE top-k
#   F. predictor: T-JEPA MSE top-k with its transformer predictor vs Data2vec's linear head
#   E. seeds: every seed of BERT, T-JEPA MSE top-k and Energy T-JEPA, mean ± sd, and each model against
#      BERT pretrained with the same seed
# Paired tests: exact McNemar for accuracy, paired bootstrap otherwise, Holm within each section (as in the
# other reports). Fills paper/ablations.tex (tab:abl-noise, tab:abl-seeds) and additional_ablations.tex.
#
#   python src/analyze_extra.py --run_dir runs/ablation_extra_1M --epoch 50 --out results/ablation_extra_1M/report_extra.md
# ─────────────────────────────────────────────────────────────────────────────

from __future__ import annotations

import argparse
import math
from pathlib import Path

import numpy as np

from analyze_ablation import final, load_arm, load_units
from analyze_run import TASK_NAMES, read_jsonl, score
from analyze_scale import contrast_rows, contrast_table
from collect_downstream import glue_avg

NOISE = [("energy_K2_beta1.5_noise0", "energy_K16_beta1.5"), ("energy_K2_beta1.2_noise0", "energy_K16_beta1.2"),
         ("mse_topk", "energy_K2_beta1.5_noise0"), ("mse_topk", "energy_K2_beta1.2_noise0")]
PREDICTOR = [("mse_topk_linear", "mse_topk")]
SEED_MODELS = ["bert_mlm", "mse_topk", "energy_K16_beta1.5"]
SEEDS = [0, 1, 2]


def seed_name(model: str, seed: int) -> str:
    return model if seed == 0 else f"{model}_seed{seed}"


def fmt(x, nd=1):
    return "–" if x is None or (isinstance(x, float) and math.isnan(x)) else f"{x:.{nd}f}"


def summary_row(run: Path, name: str, arm: dict, epoch: int) -> str:
    rec = final(arm, epoch) or {}
    s = lambda t: 100 * score(rec, t) if score(rec, t) is not None else None
    diag = read_jsonl(run / name / "logs" / "diag.jsonl")
    d = diag[-1] if diag else {}
    g = lambda k: d.get(f"cd/{k}_hi")
    return (f"| `{name}` | {fmt(100 * glue_avg(rec) if rec else None)} | {fmt(s('pos'))} | {fmt(s('ner'))} | "
            f"{fmt(s('squad'))} | {fmt(g('centroid_gap'), 3)} | {fmt(g('sample_norm'), 3)} | {fmt(g('n_modes'), 2)} |")


def section(title, desc, pairs, units, tests) -> list[str]:
    pairs = [(a, b) for a, b in pairs if a in units and b in units]
    rows = contrast_rows(pairs, units, tests)
    if not rows:
        return [f"## {title}", "", "No per-unit outcomes for these arms yet (`analyze_ablation.py preds`).", ""]
    return [f"## {title}", "", desc + f" Holm over {len(rows)} tests.", ""] + contrast_table(rows, lambda n: f"`{n}`") + [""]


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--run_dir", default="runs/ablation_extra_1M")
    p.add_argument("--epoch", type=int, default=50)
    p.add_argument("--out", default="results/ablation_extra_1M/report_extra.md")
    args = p.parse_args()
    run = Path(args.run_dir)
    names = sorted(d.name for d in run.iterdir() if (d / "logs" / "downstream.jsonl").exists())
    arms = {n: a for n in names if (a := load_arm(run, n))}
    units = load_units(run, args.epoch, list(arms))
    tests = [t for t in TASK_NAMES if any(t in u for u in units.values())]

    L = [f"# Extra ablations at epoch {args.epoch}", "",
         f"Arms: {', '.join(f'`{n}`' for n in arms)}. Scores ×100 (head seed 0, as logged); centroid metrics on the "
         "more ambiguous half of the probes at the end of training.", "",
         "## 1. Every arm", "",
         "| arm | GLUE avg | POS | NER | SQuAD F1 | centroid gap | ‖output‖/‖z*‖ | completions covered |",
         "|---|---:|---:|---:|---:|---:|---:|---:|"]
    L += [summary_row(run, n, a, args.epoch) for n, a in arms.items()] + [""]
    L += section("B. Noise: distribution or loss shape", "Δ = second − first: with noise − without noise at the "
                 "same β, and without noise − T-JEPA MSE top-k.", NOISE, units, tests)
    L += section("F. Predictor", "Δ = transformer predictor − Data2vec's linear head (T-JEPA MSE top-k).",
                 PREDICTOR, units, tests)

    # E. seeds
    L += ["## E. Pretraining seeds", "", "| model | seeds | GLUE avg | POS | SQuAD F1 | Δ GLUE vs BERT (same seed) |",
          "|---|---:|---|---|---|---|"]
    for model in SEED_MODELS:
        present = [(s, seed_name(model, s)) for s in SEEDS if seed_name(model, s) in arms]
        vals = {k: [] for k in ("glue", "pos", "squad", "dglue")}
        for s, n in present:
            rec = final(arms[n], args.epoch) or {}
            bert = final(arms.get(seed_name("bert_mlm", s), {"down": []}), args.epoch) if seed_name("bert_mlm", s) in arms else None
            vals["glue"].append(100 * glue_avg(rec))
            vals["pos"].append(100 * (score(rec, "pos") or math.nan))
            vals["squad"].append(100 * (score(rec, "squad") or math.nan))
            if bert:
                vals["dglue"].append(100 * (glue_avg(rec) - glue_avg(bert)))
        ms = lambda v: f"{np.mean(v):.1f} ± {np.std(v, ddof=1):.1f}" if len(v) > 1 else (fmt(v[0]) if v else "–")
        L.append(f"| `{model}` | {len(present)} | {ms(vals['glue'])} | {ms(vals['pos'])} | {ms(vals['squad'])} | "
                 f"{ms(vals['dglue']) if model != 'bert_mlm' else '–'} |")
    L.append("")
    seed_pairs = [(seed_name("bert_mlm", s), seed_name(m, s)) for m in SEED_MODELS[1:] for s in SEEDS]
    L += section("E. Paired tests against BERT, seed by seed", "Δ = model − BERT pretrained with the same seed.",
                 seed_pairs, units, tests)

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text("\n".join(L) + "\n")
    print(f"saved {out}")


if __name__ == "__main__":
    main()
