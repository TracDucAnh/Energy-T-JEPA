# analyze_full_metric.py
# ─────────────────────────────────────────────────────────────────────────────
# Analysis of the full-metric study produced by run_full_metric.sh (see FULL_METRIC.md): every
# baseline, and every T-JEPA variant at the default masking (25%) and at 40% (suffix _m40).
#
#   python src/analyze_full_metric.py preds  --run_dir runs/full_metric_1M --arms …   # GPU: 5-head-seed outcomes
#   python src/analyze_full_metric.py report --run_dir runs/full_metric_1M --arms … --out_dir results/full_metric_1M
#
# report writes:
#   report.md             1. setup and cost  2. downstream (token · GLUE · QA, SQuAD F1 and EM)
#                         3. paired-test summaries (Holm within each family):
#                            ours vs baselines · masking 40% vs 25% · energy score vs MSE ·
#                            each other Energy setting (K, β) vs K = 4, β = 1
#                         4. mechanism: centroid degeneracy for every arm with a predictor
#   paired_tests.md       every paired test behind section 3 (task by task)
#   downstream_tables.md  the three downstream tables alone
#   fig_masking.png       every score at 25% and 40% masking for each JEPA variant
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

from analyze_ablation import cmd_preds, final, fmt, load_arm, load_units, throughput
from analyze_run import C1, C2, INK, MUTED, METRIC_NAMES, TASK_NAMES, finish, paper_grid, style, tasks_in
from analyze_scale import RING_NOTE, _boot_mean, _hi, centroid_path, contrast_rows, contrast_table, diverged
from collect_downstream import GLUE, QA, TOKEN, glue_avg, table
from divergence import describe as describe_divergence, reported_epoch
from downstream import unit_score
from paired_test import holm

RANDOM_SOURCES = ["energy_topk", "mse_topk", "energy_last", "mse_last", "naive_tjepa", "d2v"]
BASELINES = [  # (arm, name, group · configuration)
    ("bert_mlm", "BERT", "MLM"),
    ("spanbert", "SpanBERT", "MLM · span boundary objective"),
    ("electra", "ELECTRA", "replaced token detection"),
    ("d2v", "Data2vec", "latent prediction · top-10 FFN"),
    ("bootbert", "BootBERT", "latent prediction · EMA last layer + MLM · original LAMB recipe"),
    ("vicreg", "VICReg", "joint embedding"),
    ("barlow_twins", "Barlow Twins", "joint embedding"),
]
JEPA = [  # (arm at the default masking, name, configuration); "<arm>_m40" = the same at 40% masking
    ("naive_tjepa", "Naive T-JEPA (I-JEPA-style)", "visible context, last layer, MSE"),
    ("mse_last", "T-JEPA MSE", "last-layer targets"),
    ("energy_last", "Energy T-JEPA", "last-layer targets, K = 4, β = 1"),
    ("mse_topk", "T-JEPA MSE (ours)", "top-8 targets"),
    ("energy_topk", "Energy T-JEPA (ours)", "top-8 targets, K = 4, β = 1"),
    ("energy_topk_K16b15", "Energy T-JEPA (ours)", "top-8 targets, K = 16, β = 1.5"),
    ("energy_topk_K16b12", "Energy T-JEPA (ours)", "top-8 targets, K = 16, β = 1.2"),
    ("energy_topk_K8b12", "Energy T-JEPA (ours)", "top-8 targets, K = 8, β = 1.2"),
]
SETTINGS = {"energy_topk_K16b15": "K16 β1.5", "energy_topk_K16b12": "K16 β1.2",   # Energy (K, β) other than
            "energy_topk_K8b12": "K8 β1.2"}                                        # K = 4, β = 1 → short label
OURS = ["energy_topk", *SETTINGS, "mse_topk"]
M40 = "_m40"


def describe(arm: str) -> tuple[str, str]:
    """(name, configuration · masking) of an arm."""
    for a, name, cfg in BASELINES:
        if arm == a:
            return name, cfg
    base, high = (arm[:-len(M40)], True) if arm.endswith(M40) else (arm, False)
    for a, name, cfg in JEPA:
        if base == a:
            return name, f"{cfg} · mask {'40' if high else '25'}%"
    return arm, ""


def order(names) -> list[str]:
    """Baselines, then each JEPA variant at 25% and 40% masking."""
    seq = [a for a, *_ in BASELINES] + [x for a, *_ in JEPA for x in (a, a + M40)]
    return [n for n in seq if n in names] + sorted(n for n in names if n not in seq)


# ── sections ──────────────────────────────────────────────────────────────────

def section_setup(arms, names) -> list[str]:
    L = ["## 1. Setup and cost", "",
         "Same budget for every arm: BERT-base from scratch, the same 1M C4 sentences, 50 epochs, effective "
         "batch 1024, the same optimizer and schedule, seed 0. Baselines follow their own recipes and masking "
         "(BASELINES.md); the JEPA family is run at the default span masking (25%) and at 40%. *Imported* = "
         "reused from the scale study, whose configuration is identical.", "",
         "| arm | model | configuration | source | grad accum | seq/s | train h |", "|---|---|---|---|---:|---:|---:|"]
    for n in names:
        a = arms[n]
        tp = throughput(a)
        hours = a["cfg"]["optim"]["epochs"] * a["n_train"] / tp / 3600 if tp and a["n_train"] else None
        name, cfg = describe(n)
        L.append(f"| `{n}` | {name} | {cfg} | {'imported' if a['imported'] else 'trained'} | {a['accum'] or '–'} | "
                 f"{f'{tp:.0f}' if tp else '–'} | {f'{hours:.1f}' if hours else '–'} |")
    return L + [""]


def downstream_tables(arms, names, epoch) -> list[str]:
    logs = {n: arms[n]["down"] for n in arms}
    src = next((s for s in RANDOM_SOURCES if s in logs and any(r["epoch"] == 0 for r in logs[s])), None)
    rnd = next((r for r in logs[src] if r["epoch"] == 0), None) if src else None
    rows = [("Random initialization", "untrained BERT-base, epoch 0", 0 if rnd else None, rnd)]
    rows += [(f"{describe(n)[0]} (`{n}`)", describe(n)[1], (r := final(arms[n], epoch)) and r["epoch"], r)
             for n in names]
    chance = next((r for *_, r in rows[1:] if r), None)
    L = [f"Frozen backbone + linear head (head seed 0, as logged during training), epoch {epoch}. All scores ×100; "
         "**bold** = best trained model per column." + (f" Random initialization: epoch-0 evaluation of `{src}`." if src else ""), ""]
    L += table("Token benchmark (POS, NER)", TOKEN, rows, chance)
    L += table("GLUE benchmark", GLUE, rows, chance, extra=("GLUE avg", glue_avg))
    L += table("QA benchmark (SQuAD v1.1)", QA, rows, chance)
    return L


FAMILIES = [  # (key, title, description, pairs (reference, compared))
    ("baselines", "Ours vs the baselines (default masking)",
     "Each of our models against every baseline and the naive T-JEPA.",
     lambda names: [(b, o) for o in OURS for b in [a for a, *_ in BASELINES] + ["naive_tjepa"]]),
    ("masking", "Masking 40% vs 25%", "Each JEPA variant at 40% masking against itself at 25%.",
     lambda names: [(a, a + M40) for a, *_ in JEPA]),
    ("objective", "Energy score vs squared error", "Same target and masking; Δ = energy − MSE.",
     lambda names: [(m + s, e + s) for s in ("", M40) for m, e in
                    [("mse_topk", "energy_topk"), *[("mse_topk", a) for a in SETTINGS], ("mse_last", "energy_last")]]),
    ("setting", "Energy T-JEPA: other (K, β) vs K = 4, β = 1", "Same masking; Δ = (K, β) − (K = 4, β = 1).",
     lambda names: [("energy_topk" + s, a + s) for a in SETTINGS for s in ("", M40)]),
]


def section_paired(names, units, epoch) -> tuple[list[str], list[str]]:
    """Summary lines (report.md) and full tables (paired_tests.md), Holm within each family."""
    tests = [t for t in TASK_NAMES if any(t in units.get(n, {}) for n in names)]
    S = [f"## 3. Paired tests at epoch {epoch}", "",
         "Head seed 0 for the test (exact McNemar for per-example accuracy, else paired bootstrap over test units), "
         "Holm within each family. *better / worse* = test sets where the compared model is significantly better / "
         "worse than the reference (SQuAD F1 and EM counted separately); *mean Δ* = mean over the 12 primary "
         "metrics (SQuAD by F1), ×100, over 5 head seeds. Every test: `paired_tests.md`.", ""]
    F = [f"# Paired tests at epoch {epoch}", ""]
    for key, title, desc, pairs_of in FAMILIES:
        pairs = [(a, b) for a, b in pairs_of(names) if a in units and b in units]
        rows = contrast_rows(pairs, units, tests)
        if not rows:
            continue
        adj = holm([r[3]["p"] for r in rows])
        S += [f"### {title}", "", desc + f" Holm over {len(rows)} tests.", "",
              "| compared | reference | better / worse (Holm) | mean Δ | significant tests |", "|---|---|---:|---:|---|"]
        for a, b in pairs:
            mine = [(r, ph) for r, ph in zip(rows, adj) if r[0] == a and r[1] == b]
            if not mine:
                continue
            better = [r for r, ph in mine if ph < 0.05 and r[3]["delta"] > 0]
            worse = [r for r, ph in mine if ph < 0.05 and r[3]["delta"] < 0]
            md = np.mean([np.mean(r[4]) for r, _ in mine if r[2] != "squad_em"])
            sig = ", ".join(f"{TASK_NAMES[r[2]]}{' ' + METRIC_NAMES[r[2]] if r[2].startswith('squad') else ''} "
                            f"{100 * r[3]['delta']:+.1f}" for r, ph in mine if ph < 0.05) or "–"
            S.append(f"| `{b}` | `{a}` | {len(better)} / {len(worse)} | {100 * md:+.2f} | {sig} |")
        S.append("")
        F += [f"## {title}", "", desc, ""] + contrast_table(rows, lambda n: f"`{n}`") + [""]
    return S, F


def section_mechanism(run, names, epoch) -> list[str]:
    L = [f"## 4. Mechanism: centroid degeneracy at epoch {epoch}", "",
         "Fixed probe set (one word masked, plausible completions from an oracle MLM), ambiguous half of the probes. "
         "*Centroid gap* > 0: the output sits nearer the centroid of the plausible completions than any of them. "
         "*Target spread*: spacing of the plausible completions in target space relative to unrelated tokens; "
         "*Δ spread*: its change since epoch 0 (negative = the encoder merges completions).", "",
         "| arm | model | configuration | centroid gap (hi) [95% CI] | ‖output‖/‖z*‖ (hi) | completions covered | "
         "target spread | Δ spread |", "|---|---|---|---|---:|---:|---:|---:|"]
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
        name, cfg = describe(n)
        L.append(f"| `{n}` | {name} | {cfg} | {g:+.3f} [{lo:+.3f}, {up:+.3f}] | {u['sample_norm'][hi].mean():.3f} | "
                 f"{u['n_modes'].mean():.2f} | {u['tgt_alt_spread_rel'].mean():.3f} | {ds} |")
    return L + [""]


def fig_masking(arms, units, epoch, out) -> bool:
    """One panel per test set: each JEPA variant at 25% (●) and 40% (▲) masking; hollow = reported at its
    last checkpoint before divergence (divergence.py)."""
    variants = [(a, describe(a)[0] + (f"\n{SETTINGS[a]}" if a in SETTINGS else "")) for a, *_ in JEPA
                if a in arms and a + M40 in arms]
    if not variants:
        return False
    tests = tasks_in(final(arms[variants[0][0]], epoch) or {})
    ncols = 4
    fig, axes = paper_grid(len(tests), ncols, aspect=0.7, extra=1.3)
    x = np.arange(len(variants))

    def val(n, t):
        if n in units and t in units[n]:
            return 100 * float(np.mean([unit_score(u) for u in units[n][t]]))
        v = (final(arms[n], epoch) or {}).get("squad/test_em" if t == "squad_em" else f"{t}/test_score")
        return 100 * v if v is not None else math.nan

    for i_ax, (ax, t) in enumerate(zip(axes, tests)):
        style(ax, f"{TASK_NAMES[t]} · {METRIC_NAMES[t]}", xlabel="")
        lo = [val(a, t) for a, _ in variants]
        hi = [val(a + M40, t) for a, _ in variants]
        for i in x:
            ax.plot([i, i], [lo[i], hi[i]], color=MUTED, lw=0.8, zorder=1)
        for ys, suffix, c, m, s, lab in ((lo, "", C1, "o", 12, "masking 25% (default)"),
                                         (hi, M40, C2, "^", 16, "masking 40%")):
            dv = [diverged(arms[a + suffix], epoch) for a, _ in variants]
            ax.scatter(x, ys, marker=m, s=[3 * s if f else s for f in dv], linewidths=1.0, zorder=2,
                       facecolors=["none" if f else c for f in dv], edgecolors=c, label=lab)
        # the x axis is the same in every panel: variant names only where no panel sits below
        ax.set_xticks(x, [lab for _, lab in variants] if i_ax + ncols >= len(tests) else [], rotation=90)
    dv_any = any(diverged(arms[a + s], epoch) for a, _ in variants for s in ("", M40))
    finish(fig, out, legend_from=axes[0], note=RING_NOTE.split(";")[0] if dv_any else None)
    return True


def cmd_report(args):
    run = Path(args.run_dir)
    out_dir = Path(args.out_dir or run / "report")
    out_dir.mkdir(parents=True, exist_ok=True)
    arms = {n: a for n in args.arms if (a := load_arm(run, n))}
    if not arms:
        raise SystemExit(f"no finished arm under {run}")
    names = order(arms)
    missing = [n for n in args.arms if n not in arms]
    units = load_units(run, args.epoch, names)

    tables = downstream_tables(arms, names, args.epoch)
    summary, full = section_paired(names, units, args.epoch)
    L = ["# Full-metric study — report", "",
         f"Arms: {', '.join(f'`{n}`' for n in names)}. Epoch {args.epoch}."
         + (f" Not found (not trained yet?): {', '.join(missing)}." if missing else ""), ""]
    diverged = [line for n in names if (line := describe_divergence(n, arms[n]["div"], args.epoch))]
    if diverged:
        L += ["Diverged runs (divergence.py, rule fixed in advance): each is reported at its last end-of-epoch "
              "checkpoint before the onset of divergence, in every table, paired test and centroid metric. "
              + " ".join(diverged), ""]
    L += section_setup(arms, names)
    L += ["## 2. Downstream", ""] + tables
    L += summary
    L += section_mechanism(run, names, args.epoch)
    figs = ["fig_points_tokens.png", "fig_points_sentences.png"]
    if fig_masking(arms, units, args.epoch, out_dir / "fig_masking.png"):
        figs.insert(0, "fig_masking.png")
    L += ["Figures: " + ", ".join(f"`{f}`" for f in figs) + "; the scale-study report of the default-masking arms "
          "(2×2 grid, centroid criteria C1–C4, comparison with the baselines) is in `default_masking/`.", ""]
    (out_dir / "report.md").write_text("\n".join(L) + "\n")
    (out_dir / "paired_tests.md").write_text("\n".join(full) + "\n")
    (out_dir / "downstream_tables.md").write_text("\n".join([f"# Downstream results at epoch {args.epoch}", ""] + tables) + "\n")
    print("\n".join(L))
    print(f"\nsaved to {out_dir}")


def main():
    p = argparse.ArgumentParser()
    sub = p.add_subparsers(dest="cmd", required=True)
    for name in ("preds", "report"):
        s = sub.add_parser(name)
        s.add_argument("--run_dir", default="runs/full_metric_1M")
        s.add_argument("--epoch", type=int, default=50)
        s.add_argument("--arms", nargs="+", required=True)
        if name == "preds":
            s.add_argument("--head_seeds", type=int, default=5)
        else:
            s.add_argument("--out_dir", default=None)
    args = p.parse_args()
    cmd_preds(args) if args.cmd == "preds" else cmd_report(args)


if __name__ == "__main__":
    main()
