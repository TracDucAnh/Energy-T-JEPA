# plot_main_results.py
# ─────────────────────────────────────────────────────────────────────────────
# Paper figures of the main results (paper/Experiments.tex), from a finished full-metric run
# (analyze_full_metric.py report: paired_tests.md, logs/<arm>/diag.jsonl); no GPU.
#   fig_main_delta.{pdf,png}     Δ vs BERT on every test metric, paired 95% CI (head seed 0),
#                                filled marker = significant after Holm (as in the report)
#   fig_main_centroid.{pdf,png}  centroid degeneracy over training (ambiguous half of the probes)
# Our three models of Table 1: T-JEPA MSE top-k, Energy T-JEPA K = 16 with β = 1.5 and β = 1.2.
# Drawn at the printed width (analyze_run.TEXT_W / COL_W), Times New Roman, no figure title.
#
#   python src/plot_main_results.py --run_dir runs/full_metric_10M --out_dir results/full_metric_10M/paper_figures
# ─────────────────────────────────────────────────────────────────────────────

from __future__ import annotations

import argparse
import re
from pathlib import Path

import matplotlib.pyplot as plt

from analyze_run import C1, C2, C3, COL_W, INK, LW, MS, MUTED, TEXT_W, col, finish, paper_grid, read_jsonl, style

# arm → (label, color, line style, marker)
OURS = {
    "mse_topk":           ("T-JEPA MSE top-$k$",                C2, "-", "s"),
    "energy_topk_K16b15": ("Energy T-JEPA, $K$=16, $\\beta$=1.5", C1, "-", "o"),
    "energy_topk_K16b12": ("Energy T-JEPA, $K$=16, $\\beta$=1.2", C3, "--", "D"),
}
ORDER = ["POS", "NER", "CoLA", "SST-2", "MRPC", "STS-B", "QQP", "MNLI-m", "MNLI-mm", "QNLI", "RTE",
         "SQuAD F1", "SQuAD EM"]
ROW = re.compile(r"^\| `(?P<b>[^`]+)` \| `(?P<a>[^`]+)` \| (?P<task>[^|]+) \| (?P<metric>[^|]+) \|[^|]+\|[^|]+\| "
                 r"(?P<d>[-+\d.]+) \[(?P<lo>[-+\d.]+), (?P<hi>[-+\d.]+)\] \| [^|]+ \| (?P<ph>[^|]+) \|")


def paired_vs(path: Path, reference: str) -> dict:
    """{(arm, task label): (Δ, lo, hi, p Holm)} for the first family of paired_tests.md (ours vs baselines)."""
    out, text = {}, path.read_text()
    first = text.split("\n## ")[1]                    # "Ours vs the baselines" section
    for line in first.splitlines():
        m = ROW.match(line)
        if not m or m["a"] != reference or m["b"] not in OURS:
            continue
        task = m["task"].strip() + (f" {m['metric'].strip()}" if m["task"].strip() == "SQuAD" else "")
        out[(m["b"], task)] = float(m["d"]), float(m["lo"]), float(m["hi"]), float(m["ph"])
    return out


def fig_delta(run: Path, out: Path, reference="bert_mlm", ref_name="BERT"):
    rows = paired_vs(run / "paired_tests.md", reference)
    fig, (ax,) = paper_grid(1, 1, width=COL_W, aspect=0.86, extra=0.5)   # compact rows, legend 2 × 2
    n = len(OURS)
    for k, (arm, (label, color, _, marker)) in enumerate(OURS.items()):
        for i, task in enumerate(ORDER):
            if (arm, task) not in rows:
                continue
            d, lo, hi, ph = rows[(arm, task)]
            y = i + 0.26 * (k - (n - 1) / 2)
            sig = ph < 0.05
            ax.errorbar(d, y, xerr=[[d - lo], [hi - d]], fmt=marker, ms=MS + 0.5, color=color, elinewidth=0.8,
                        capsize=1.2, mfc=color if sig else "white", mec=color, mew=0.9)
        ax.plot([], [], ls="", marker=marker, ms=MS + 0.5, color=color, label=label)   # legend: filled marker
    ax.axvline(0, color=MUTED, lw=0.8)
    ax.set_yticks(range(len(ORDER)), ORDER)
    ax.set_ylim(len(ORDER) - 0.5, -0.5)
    style(ax, "", xlabel=f"$\\Delta$ score vs {ref_name} ($\\times 100$, paired 95% CI)")
    ax.grid(axis="y", visible=False)
    ax.plot([], [], ls="", marker="o", ms=MS + 0.5, mfc="white", mec=MUTED, label="not significant (Holm)")
    ax.margins(y=0.01)
    finish(fig, out, legend_from=ax, ncol=2, handlelength=0.8, handletextpad=0.4, columnspacing=0.8)   # under the panel


def fig_centroid(run: Path, out: Path):
    fig, axes = paper_grid(3, 3, width=TEXT_W, aspect=0.62, extra=0.4)
    for arm, (label, color, ls, _) in OURS.items():
        diag = read_jsonl(run / "logs" / arm / "diag.jsonl")
        for ax, key in zip(axes, ("cd/centroid_gap_hi", "cd/sample_norm_hi", "cd/n_modes_hi")):
            x, y = col(diag, key)
            ax.plot(x, y, ls, color=color, lw=LW, label=label)
    axes[0].axhline(0, color=MUTED, lw=0.8)
    axes[1].axhline(1, color=MUTED, ls=":", lw=0.8)
    style(axes[0], "(a) Centroid gap (> 0: centroid)", xlabel="epoch")
    style(axes[1], "(b) Output norm / target norm", xlabel="epoch")
    style(axes[2], "(c) Completions covered (of 8)", xlabel="epoch")
    finish(fig, out, legend_from=axes[0])


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--run_dir", default="runs/full_metric_10M")
    p.add_argument("--out_dir", default=None, help="default: <run_dir>/paper_figures")
    args = p.parse_args()
    run = Path(args.run_dir)
    out = Path(args.out_dir or run / "paper_figures")
    out.mkdir(parents=True, exist_ok=True)
    fig_delta(run, out / "fig_main_delta.png")
    fig_centroid(run, out / "fig_main_centroid.png")
    print(f"saved in {out}: fig_main_delta.{{pdf,png}}, fig_main_centroid.{{pdf,png}}")


if __name__ == "__main__":
    main()
