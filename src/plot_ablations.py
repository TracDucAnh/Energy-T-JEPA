# plot_ablations.py
# ─────────────────────────────────────────────────────────────────────────────
# Figures of the ablation sections (paper/ablations.tex, paper/additional_ablations.tex), from finished
# runs only (no GPU):
#   fig_abl_mechanism  (main) (a) completions covered vs K and (b) centroid gap vs β, 1M ablation
#                      (runs/ablation_1M/report.md; T-JEPA MSE top-k at K = 1 and β = 2);
#                      (c, d) completions covered and centroid gap on the less vs more ambiguous half
#                      of the probes, 10M (logs/<arm>/diag.jsonl)
#   fig_abl_merge      (appendix) spread of the plausible completions in target space over training,
#                      10M: last-layer vs top-8 targets, squared error vs energy score
#   fig_abl_compute    (appendix) GLUE average against pretraining GPU-hours, 10M
# Printed width (analyze_run.TEXT_W), Times New Roman, no figure title.
#
#   python src/plot_ablations.py --abl runs/ablation_1M --main runs/full_metric_10M --out_dir results/paper_figures/ablations
# ─────────────────────────────────────────────────────────────────────────────

from __future__ import annotations

import argparse
import re
from pathlib import Path

import numpy as np

from analyze_run import C1, C2, C3, C4, INK, LW, MS, MUTED, TEXT_W, col, finish, paper_grid, read_jsonl, style
from collect_downstream import glue_avg

ROW = re.compile(r"^\| `(?P<arm>[^`]+)` \| [^|]+ \| (?P<gap>[-+\d.]+) \[(?P<lo>[-+\d.]+), (?P<hi>[-+\d.]+)\] \| "
                 r"(?P<norm>[\d.]+) \| [\d.]+ \| (?P<modes>[\d.]+) \|")
OURS = {"mse_topk": ("T-JEPA MSE top-$k$", C2), "energy_topk_K16b15": ("Energy, $K$=16, $\\beta$=1.5", C1),
        "energy_topk_K16b12": ("Energy, $K$=16, $\\beta$=1.2", C3)}


def mechanism_rows(report: Path) -> dict:
    """{arm: (gap, lo, hi, completions covered)} from the mechanism table of an ablation report."""
    text = report.read_text()
    section = text[text.index("Mechanism"):]
    return {m["arm"]: (float(m["gap"]), float(m["lo"]), float(m["hi"]), float(m["modes"]))
            for m in map(ROW.match, section.splitlines()) if m}


def last_diag(run: Path, arm: str) -> dict:
    return read_jsonl(run / "logs" / arm / "diag.jsonl")[-1]


def fig_mechanism(abl: Path, main: Path, out: Path):
    rows = mechanism_rows(abl / "report.md")
    fig, ax = paper_grid(4, 4, width=TEXT_W, aspect=0.95, extra=0.45)
    # (a) completions covered vs K (β = 1); MSE = one output
    ks = [1, 4, 8, 16, 32]
    cov = [rows["mse_topk"][3]] + [rows[f"energy_K{k}"][3] for k in ks[1:]]
    ax[0].plot(ks[1:], cov[1:], "-o", color=C1, lw=LW, ms=MS + 0.5, label="Energy T-JEPA")
    ax[0].plot(ks[:1], cov[:1], "s", color=C2, ms=MS + 1, label="T-JEPA MSE top-$k$")
    ax[0].set_xscale("log", base=2)
    ax[0].set_xticks(ks, [str(k) for k in ks])
    style(ax[0], "(a) Completions covered", xlabel="samples $K$ ($\\beta$ = 1, 1M)")
    # (b) centroid gap vs β (K = 4); MSE = β = 2
    bs = [0.5, 1.0, 1.5, 1.9]
    names = ["energy_K4_beta0.5", "energy_K4", "energy_K4_beta1.5", "energy_K4_beta1.9"]
    g = np.array([rows[n][:3] for n in names])
    ax[1].errorbar(bs, g[:, 0], yerr=[g[:, 0] - g[:, 1], g[:, 2] - g[:, 0]], fmt="-o", color=C1, lw=LW,
                   ms=MS + 0.5, capsize=1.5, elinewidth=0.8)
    m = rows["mse_topk"]
    ax[1].errorbar([2.0], [m[0]], yerr=[[m[0] - m[1]], [m[2] - m[0]]], fmt="s", color=C2, ms=MS + 1, capsize=1.5,
                   elinewidth=0.8)
    ax[1].axhline(0, color=MUTED, lw=0.8)
    ax[1].set_xticks([0.5, 1.0, 1.5, 2.0], ["0.5", "1", "1.5", "2 (MSE)"])
    style(ax[1], "(b) Centroid gap", xlabel="exponent $\\beta$ ($K$ = 4, 1M)")
    # (c, d) less vs more ambiguous half of the probes, 10M
    x = np.arange(len(OURS))
    for k, (key, title) in enumerate((("n_modes", "(c) Completions covered"), ("centroid_gap", "(d) Centroid gap"))):  # 10M
        a = ax[2 + k]
        for i, (arm, (label, color)) in enumerate(OURS.items()):
            d = last_diag(main, arm)
            a.bar(i - 0.19, d[f"cd/{key}_lo"], width=0.36, color=color, alpha=0.4)
            a.bar(i + 0.19, d[f"cd/{key}_hi"], width=0.36, color=color)
        a.axhline(0 if key == "centroid_gap" else 1, color=MUTED, lw=0.8)
        a.set_xticks(x, ["MSE", "$\\beta$=1.5", "$\\beta$=1.2"])
        style(a, title, xlabel="model (10M)")
    finish(fig, out, legend_from=ax[0], ncol=2,
           note="(c, d) faded bars: less ambiguous half of the probes; solid bars: more ambiguous half")


def fig_merge(main: Path, out: Path):
    arms = {"mse_last": ("T-JEPA MSE, last layer", C2, "--"), "energy_last": ("Energy, last layer", C1, "--"),
            "mse_topk": ("T-JEPA MSE, top-8", C2, "-"), "energy_topk_K16b15": ("Energy, top-8, $K$=16, $\\beta$=1.5", C1, "-")}
    fig, ax = paper_grid(2, 2, width=TEXT_W, aspect=0.5, extra=0.45)
    for arm, (label, color, ls) in arms.items():
        diag = read_jsonl(main / "logs" / arm / "diag.jsonl")
        for a, key in zip(ax, ("cd/tgt_alt_spread_rel", "cd/bb_alt_spread_rel")):
            x, y = col(diag, key)
            a.plot(x, y, ls, color=color, lw=LW, label=label)
    style(ax[0], "(a) Spread of completions, target space", xlabel="epoch")
    style(ax[1], "(b) Spread of completions, encoder output", xlabel="epoch")
    finish(fig, out, legend_from=ax[0], ncol=2)


def fig_compute(main: Path, out: Path):
    report = (main / "report.md").read_text()
    hours = {m[1]: float(m[2]) for m in re.finditer(r"^\| `([^`]+)` \|.*\| ([\d.]+) \|$", report, re.M)}
    arms = {"bert_mlm": ("BERT", C4, "P"), **{a: (l, c, "o") for a, (l, c) in OURS.items()}}
    fig, (ax,) = paper_grid(1, 1, width=TEXT_W / 2, aspect=0.8, extra=0.55)
    for arm, (label, color, marker) in arms.items():
        down = [r for r in read_jsonl(main / "logs" / arm / "downstream.jsonl") if r["epoch"] > 0]
        h = hours.get(arm)
        if not h or not down:
            continue
        ax.plot([h * r["epoch"] / 30 for r in down], [100 * glue_avg(r) for r in down], "-", marker=marker,
                color=color, lw=LW, ms=MS + 0.5, label=label)
    style(ax, "GLUE average vs pretraining cost", xlabel="GPU-hours (one GPU)")
    finish(fig, out, legend_from=ax, ncol=2, handlelength=1.5)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--abl", default="runs/ablation_1M")
    p.add_argument("--main", default="runs/full_metric_10M")
    p.add_argument("--out_dir", default="results/paper_figures/ablations")
    args = p.parse_args()
    out = Path(args.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    fig_mechanism(Path(args.abl), Path(args.main), out / "fig_abl_mechanism.png")
    fig_merge(Path(args.main), out / "fig_abl_merge.png")
    fig_compute(Path(args.main), out / "fig_abl_compute.png")
    print(f"saved in {out}: fig_abl_mechanism, fig_abl_merge, fig_abl_compute (.pdf, .png)")


if __name__ == "__main__":
    main()
