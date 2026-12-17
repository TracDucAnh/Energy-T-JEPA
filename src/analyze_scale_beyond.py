# analyze_scale_beyond.py
# ─────────────────────────────────────────────────────────────────────────────
# The 1M → 10M → 100M trend of run_scale_beyond.sh (see SCALE_BEYOND.md): for each arm and each corpus size,
# the frozen-benchmark scores at the reported epoch of its run (head seed 0, as logged during training), the
# difference from BERT at the same size, and the optimizer steps behind each point. The paired tests at 100M
# are in report.md (analyze_full_metric.py report).
#
#   python src/analyze_scale_beyond.py --arms energy_topk_K16b15 mse_topk bert_mlm \
#       --runs 1M=runs/full_metric_1M@50 10M=runs/full_metric_10M@30 100M=runs/scale_beyond_100M_ep3@3 \
#       --out_dir results/scale_beyond_100M_ep3
#   → scaling.md, fig_scale.{png,pdf} (GLUE average and SQuAD F1 against the corpus size, log scale)
# ─────────────────────────────────────────────────────────────────────────────

from __future__ import annotations

import argparse
import math
from pathlib import Path

import numpy as np

from analyze_ablation import final, load_arm
from analyze_run import C1, C2, LW, MS, MUTED, TEXT_W, finish, paper_grid, style
from collect_downstream import glue_avg

NAMES = {"bert_mlm": ("BERT", MUTED, "^"), "mse_topk": ("T-JEPA MSE top-$k$", C2, "s"),
         "energy_topk_K16b15": ("Energy T-JEPA, $K$=16, $\\beta$=1.5", C1, "o")}
METRICS = [("GLUE avg", glue_avg), ("POS", lambda r: r.get("pos/test_score", math.nan)),
           ("NER", lambda r: r.get("ner/test_score", math.nan)),
           ("SQuAD F1", lambda r: r.get("squad/test_score", math.nan)),
           ("SQuAD EM", lambda r: r.get("squad/test_em", math.nan))]


def sentences(tag: str) -> int:
    return int(float(tag[:-1]) * {"k": 1e3, "M": 1e6}[tag[-1]])


def parse_runs(specs):
    """'100M=runs/scale_beyond_100M_ep3@3' → (tag, run dir, epoch)."""
    out = []
    for s in specs:
        tag, rest = s.split("=", 1)
        run, epoch = rest.rsplit("@", 1)
        out.append((tag, Path(run), int(epoch)))
    return out


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--arms", nargs="+", required=True)
    p.add_argument("--runs", nargs="+", required=True, help="<size>=<run dir>@<epoch>, smallest first")
    p.add_argument("--out_dir", required=True)
    args = p.parse_args()
    out = Path(args.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    runs = parse_runs(args.runs)

    # scores[arm][tag] = {metric: score ×100}, steps[arm][tag]
    scores, steps = {a: {} for a in args.arms}, {a: {} for a in args.arms}
    for tag, run, epoch in runs:
        for a in args.arms:
            arm = load_arm(run, a)
            rec = final(arm, epoch) if arm else None
            if rec is None:
                continue
            scores[a][tag] = {m: 100 * f(rec) for m, f in METRICS}
            o = arm["cfg"]["optim"]
            n = arm["n_train"] or sentences(tag)
            steps[a][tag] = (n // o["batch_size"]) * rec["epoch"]

    L = ["# Beyond 10M: the trend with the corpus size", "",
         "Frozen backbone + linear head (head seed 0, as logged), ×100, at the reported epoch of each run. "
         "Steps: optimizer steps of 1,024 sentences behind each point. 1M → 10M grows data and compute together "
         "(50 epochs of 1M, 30 of 10M); 10M → 100M grows the data only (30 epochs of 10M, 3 of 100M: the same "
         "steps and schedules). Paired tests at the largest size: `report.md`.", ""]
    tags = [t for t, _, _ in runs]
    for m, _ in METRICS:
        L += [f"## {m}", "", "| model | " + " | ".join(tags) + " |", "|---|" + "---:|" * len(tags)]
        for a in args.arms:
            cells = [f"{scores[a][t][m]:.1f}" if t in scores[a] else "–" for t in tags]
            L.append(f"| {NAMES.get(a, (a,))[0]} (`{a}`) | " + " | ".join(cells) + " |")
        if "bert_mlm" in args.arms:
            for a in args.arms:
                if a == "bert_mlm":
                    continue
                cells = [f"{scores[a][t][m] - scores['bert_mlm'][t][m]:+.1f}"
                         if t in scores[a] and t in scores["bert_mlm"] else "–" for t in tags]
                L.append(f"| Δ vs BERT: {NAMES.get(a, (a,))[0]} | " + " | ".join(cells) + " |")
        L.append("")
    L += ["## Optimizer steps", "", "| model | " + " | ".join(tags) + " |", "|---|" + "---:|" * len(tags)]
    for a in args.arms:
        L.append(f"| `{a}` | " + " | ".join(f"{steps[a][t]:,}" if t in steps[a] else "–" for t in tags) + " |")

    # per-epoch scores at the largest size (evaluated every epoch)
    tag, run, epoch = runs[-1]
    L += ["", f"## {tag}: every evaluated epoch", "", "| model | epoch | GLUE avg | POS | SQuAD F1 |", "|---|---:|---:|---:|---:|"]
    for a in args.arms:
        arm = load_arm(run, a)
        for r in (arm["down"] if arm else []):
            L.append(f"| `{a}` | {r['epoch']} | {100 * glue_avg(r):.1f} | {100 * r.get('pos/test_score', math.nan):.1f} | "
                     f"{100 * r.get('squad/test_score', math.nan):.1f} |")
    (out / "scaling.md").write_text("\n".join(L) + "\n")

    # figure: GLUE average and SQuAD F1 against the corpus size (log scale)
    fig, axes = paper_grid(2, 2, width=TEXT_W, aspect=0.62, extra=0.35)
    for ax, (m, ttl) in zip(axes, [("GLUE avg", "(a) GLUE average"), ("SQuAD F1", "(b) SQuAD F1")]):
        for a in args.arms:
            pts = [(sentences(t), scores[a][t][m]) for t in tags if t in scores[a]]
            if not pts:
                continue
            name, color, marker = NAMES.get(a, (a, MUTED, "o"))
            x, y = zip(*pts)
            ax.plot(x, y, "-", marker=marker, color=color, lw=LW, ms=MS + 1, label=name)
        ax.set_xscale("log")
        ax.set_xticks([sentences(t) for t in tags], tags)
        ax.minorticks_off()
        style(ax, ttl, xlabel="pretraining sentences")
    finish(fig, out / "fig_scale.png", legend_from=axes[0])
    print("\n".join(L))
    print(f"\n→ {out}/scaling.md, fig_scale.{{png,pdf}}")


if __name__ == "__main__":
    main()
