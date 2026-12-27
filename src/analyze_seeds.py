# analyze_seeds.py
# ─────────────────────────────────────────────────────────────────────────────
# Report of the 10M pretraining-seed study (run_seeds_10M.sh, docs/10M_SEEDS.md), CPU only once
# `analyze_ablation.py preds` has written the per-unit outcomes (5 head seeds) next to the checkpoints.
# Every model of the main table (tab:main) with seeds 0 (the full-metric run), 1 and 2, each reported as seed 0
# is: at the final epoch; VICReg and Barlow Twins at their checkpoint before the onset (divergence rule);
# Naive T-JEPA at epoch --naive_epoch. Numbers are reported as  mean ± sd over the seeds (10M_SEEDS.md); the
# shift of every seed-0 number of the paper to its mean is listed, for the paper-wide revision.
#   1. every arm and seed: reported epoch, GLUE average, POS, NER, SQuAD F1; the divergence rule replayed on the
#      logs of the arms reported at their final epoch (a note only: they stay at their final epoch)
#   2. tab:main as mean ± sd, and the shift mean − seed 0 of every cell (the seed-0 numbers the text quotes)
#   3. Δ of our models vs BERT of the same seed (GLUE average, POS, NER, SQuAD F1), mean ± sd and per seed
#   4. paired tests seed by seed, Holm within each seed: ours vs every baseline and the naive T-JEPA (the family of
#      tab:main), and Energy T-JEPA vs T-JEPA MSE top-k; full tables in paired_tests_seeds.md
#   5. BERT's cone and loss spikes in every seed
#   6. the outcome (A / B / C) by the criteria fixed in advance in 10M_SEEDS.md, section 0
#   7. LaTeX rows of tab:main, mean\std{sd} in every cell, best / second on the means, compact method names
#      (no citations, no "(ours)": 10M_SEEDS.md, section 5)
#
#   python src/analyze_seeds.py --run_dir runs/seeds_10M --epoch 30 --seeds 0 1 2 \
#       --out results/seeds_10M/report_seeds.md
# ─────────────────────────────────────────────────────────────────────────────

from __future__ import annotations

import argparse
import math
from pathlib import Path

import numpy as np
import torch

from analyze_ablation import load_arm
from analyze_run import TASK_NAMES, read_jsonl
from analyze_scale import contrast_rows, contrast_table, units_path
from collect_downstream import glue_avg
from divergence import from_logs, record_at
from paired_test import holm, with_squad_em

ENERGY, ENERGY12, MSE, BERT, NAIVE = "energy_topk_K16b15", "energy_topk_K16b12", "mse_topk", "bert_mlm", "naive_tjepa"
DIVERGED = ("vicreg", "barlow_twins")            # reported before the onset in seed 0 (tab:main, †)
LABELS = {  # tab:main, compact: citations in the setup paragraph, "ours" = the shaded rows, K = 16 in the caption
    "bert_mlm": "BERT", "spanbert": "SpanBERT", "electra": "ELECTRA", "d2v": "Data2vec", "bootbert": "BootBERT",
    "vicreg": r"VICReg$^\dagger$", "barlow_twins": r"Barlow Twins$^\dagger$", "naive_tjepa": r"Naive T-JEPA$^\S$",
    "mse_topk": r"\rowcolor{rowours} \textbf{MSE top-$k$}",
    "energy_topk_K16b12": r"\rowcolor{rowours} \textbf{Energy, $\beta{=}1.2$}",
    "energy_topk_K16b15": r"\rowcolor{rowours} \textbf{Energy, $\beta{=}1.5$}",
}
GROUPS = [("Token-level objectives", ["bert_mlm", "spanbert", "electra"]),
          ("Latent prediction", ["d2v", "bootbert"]), ("Joint embedding", ["vicreg", "barlow_twins"]),
          ("Text JEPA (representation prediction only)", ["naive_tjepa", "mse_topk", "energy_topk_K16b12",
                                                          "energy_topk_K16b15"])]
OURS = [MSE, ENERGY12, ENERGY]
GLUE_KEY = "glue_avg"
COLS = [("POS", "pos/test_score"), ("NER", "ner/test_score"), ("CoLA", "cola/test_score"),
        ("SST-2", "sst2/test_score"), ("MRPC", "mrpc/test_score"), ("STS-B", "stsb/test_score"),
        ("QQP", "qqp/test_score"), ("MNLI-m", "mnli_m/test_score"), ("MNLI-mm", "mnli_mm/test_score"),
        ("QNLI", "qnli/test_score"), ("RTE", "rte/test_score"), ("Avg", GLUE_KEY),
        ("SQuAD F1", "squad/test_score"), ("SQuAD EM", "squad/test_em")]
A_MEAN = 2.0       # (A): Δ GLUE of Energy T-JEPA vs BERT > 0 in every seed and ≥ +2 on average, POS and SQuAD F1
                   #      significantly better in every seed (10M_SEEDS.md, section 0)
COS_CONE = 0.8


def name(model: str, seed: int) -> str:
    return model if seed == 0 else f"{model}_seed{seed}"


def model_of(n: str) -> str:
    return n.rpartition("_seed")[0] if "_seed" in n else n


def val(rec, key):
    if rec is None:
        return None
    v = glue_avg(rec) if key == GLUE_KEY else rec.get(key)
    return 100 * v if isinstance(v, (int, float)) and not math.isnan(v) else None


def sd(v):
    v = [x for x in v if x is not None]
    return float(np.std(v, ddof=1)) if len(v) > 1 else None


def fmt(x, nd=1, sign=False):
    return "–" if x is None else (f"{x:+.{nd}f}" if sign else f"{x:.{nd}f}")


def pm(first, spread, nd=1, sign=False):
    return f"{fmt(first, nd, sign)} ± {fmt(spread, nd)}" if spread is not None else fmt(first, nd, sign)


def reported(arm: dict, model: str, epoch: int, naive_epoch: int) -> dict | None:
    """The record a model is reported with, as seed 0 is in tab:main."""
    recs = arm["down_all"]
    if model in DIVERGED:
        return record_at(recs, arm["div"], epoch)                    # the divergence rule (pre-onset checkpoint)
    ep = naive_epoch if model == NAIVE else epoch
    return next((r for r in reversed(recs) if r["epoch"] == ep and not r.get("prediverge")), None)


def spikes(train: list[dict], jump: float = 0.25) -> list[int]:
    """Onsets of loss spikes (as plot_training_loss.py)."""
    loss = np.array([r["loss"] for r in train])
    hits = [train[i]["step"] for i in range(20, len(train)) if loss[i] > np.median(loss[i - 20:i]) + jump]
    return [s for i, s in enumerate(hits) if i == 0 or s - hits[i - 1] > 5000]


def cone(run: Path, arm: str) -> dict:
    p = run / arm / "logs" / "diag.jsonl"
    cos = [(r["step"], r["backbone_sent/cos"]) for r in (read_jsonl(p) if p.exists() else [])
           if "backbone_sent/cos" in r and r["step"] > 0]
    if not cos:
        return {}
    low = min(range(len(cos)), key=lambda i: cos[i][1])
    return dict(final=cos[-1][1], max=max(c for _, c in cos[low:]),
                enter=next((s for s, c in cos[low:] if c >= COS_CONE), None))


def family(pairs, units, tests):
    rows = contrast_rows(pairs, units, tests)
    return rows, (holm([r[3]["p"] for r in rows]) if rows else [])


def better_worse(rows, adj) -> dict:
    """{(reference, compared): (better, worse, mean Δ)}, Holm-adjusted p < 0.05."""
    out = {}
    for (A, B, t, r, _), p in zip(rows, adj):
        b, w, d = out.get((A, B), (0, 0, []))
        out[(A, B)] = (b + (p < 0.05 and r["delta"] > 0), w + (p < 0.05 and r["delta"] < 0), d + [100 * r["delta"]])
    return {k: (b, w, float(np.mean(d))) for k, (b, w, d) in out.items()}


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--run_dir", default="runs/seeds_10M")
    p.add_argument("--epoch", type=int, default=30)
    p.add_argument("--naive_epoch", type=int, default=10)
    p.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    p.add_argument("--models", nargs="+", default=[m for _, ms in GROUPS for m in ms])
    p.add_argument("--out", default="results/seeds_10M/report_seeds.md")
    args = p.parse_args()
    run, E, seeds = Path(args.run_dir), args.epoch, args.seeds
    models = [m for _, ms in GROUPS for m in ms if m in args.models]
    names = [name(m, s) for m in models for s in seeds]
    arms = {n: a for n in names if (a := load_arm(run, n))}
    rep = {n: reported(a, model_of(n), E, args.naive_epoch) for n, a in arms.items()}
    units = {}
    for n, r in rep.items():
        if r is not None and (f := units_path(run, r["epoch"], n)).exists():
            units[n] = with_squad_em(torch.load(f, weights_only=False)["units"])
    tests = [t for t in TASK_NAMES if any(t in u for u in units.values())]
    have = lambda m: [s for s in seeds if rep.get(name(m, s))]

    L = ["# Pretraining seeds at 10M", "",
         f"Seeds {', '.join(map(str, seeds))}; seed 0 is the full-metric run (tab:main). Every model is reported as "
         f"seed 0 is: at epoch {E}; VICReg and Barlow Twins before the onset (divergence rule); Naive T-JEPA at epoch "
         f"{args.naive_epoch}. Scores ×100, linear head of seed 0 as logged. **mean ± sd** over the seeds.", ""]
    missing = [n for n in names if not rep.get(n)]
    if missing:
        L += [f"**Missing (no reported record yet):** {', '.join(f'`{n}`' for n in missing)}.", ""]

    # 1. every arm and seed
    L += ["## 1. Every arm and seed", "",
          "| arm | reported epoch | GLUE avg | POS | NER | SQuAD F1 | divergence rule on the logs |",
          "|---|---:|---:|---:|---:|---:|---|"]
    flagged = []
    for n in names:
        r = rep.get(n)
        note = ""
        if n in arms and model_of(n) not in DIVERGED + (NAIVE,):
            v = from_logs(run / n)
            if v and v.get("onset_step") is not None:
                note = f"would flag at step {v['onset_step']:,} ({v.get('reason', '')}); kept at epoch {E}"
                flagged.append(n)
        elif n in arms and arms[n]["div"]:
            d = arms[n]["div"]
            note = f"onset at step {d['onset_step']:,}: reported at epoch {d.get('report_epoch')}"
        L.append(f"| `{n}` | {r['epoch'] if r else '–'} | {fmt(val(r, GLUE_KEY))} | {fmt(val(r, 'pos/test_score'))} | "
                 f"{fmt(val(r, 'ner/test_score'))} | {fmt(val(r, 'squad/test_score'))} | {note} |")
    L.append("")
    if flagged:
        L += [f"**Note:** the divergence rule would flag {', '.join(f'`{n}`' for n in flagged)}; as decided, these "
              f"models are reported at their final epoch in every seed (10M_SEEDS.md, section 0).", ""]

    # 2. tab:main as mean ± sd
    cell = {}      # (model, column) → (mean, sd, seed-0 value)
    for m in models:
        for _, key in COLS:
            vs = [v for s in have(m) if (v := val(rep.get(name(m, s)), key)) is not None]
            cell[m, key] = (float(np.mean(vs)) if vs else None, sd(vs), val(rep.get(name(m, 0)), key))
    L += ["## 2. Main table: mean ± sd", "",
          "| model | seeds | " + " | ".join(l for l, _ in COLS) + " |", "|---|---:|" + "---:|" * len(COLS)]
    for m in models:
        L.append(f"| `{m}` | {len(have(m))} | " + " | ".join(pm(*cell[m, k][:2]) for _, k in COLS) + " |")
    L += ["", "Shift of the paper's seed-0 numbers to the mean (mean − seed 0): every number the text quotes from "
          "tab:main moves by this much in the paper-wide revision (10M_SEEDS.md, section 5).", "",
          "| model | " + " | ".join(l for l, _ in COLS) + " |", "|---|" + "---:|" * len(COLS)]
    for m in models:
        L.append(f"| `{m}` | " + " | ".join(
            fmt(c[0] - c[2], sign=True) if c[0] is not None and c[2] is not None else "–"
            for c in (cell[m, k] for _, k in COLS)) + " |")
    L.append("")

    # 3. Δ vs BERT of the same seed
    L += ["## 3. Our models vs BERT of the same seed (Δ, mean ± sd)", "",
          "| model | Δ GLUE avg | per seed | Δ POS | Δ NER | Δ SQuAD F1 |", "|---|---|---|---|---|---|"]
    dglue = {}
    for m in [x for x in OURS if x in models]:
        dd = {}
        for key in (GLUE_KEY, "pos/test_score", "ner/test_score", "squad/test_score"):
            dd[key] = [(s, val(rep[name(m, s)], key) - val(rep[name(BERT, s)], key)) for s in seeds
                       if rep.get(name(m, s)) and rep.get(name(BERT, s))]
        dglue[m] = dd[GLUE_KEY]
        f = lambda k: pm(float(np.mean([d for _, d in dd[k]])) if dd[k] else None, sd([d for _, d in dd[k]]),
                         sign=True)
        L.append(f"| `{m}` | {f(GLUE_KEY)} | {', '.join(fmt(d, sign=True) for _, d in dd[GLUE_KEY])} | "
                 f"{f('pos/test_score')} | {f('ner/test_score')} | {f('squad/test_score')} |")
    L.append("")

    # 4. paired tests seed by seed
    baselines = [m for m in models if m not in OURS]
    full, bw, sig = ["# Paired tests per seed (10M)", ""], {}, {}
    L += ["## 4. Paired tests seed by seed (Holm within each seed)", "",
          "Family of tab:main: each of our models against every baseline and the naive T-JEPA (here without Energy "
          "T-JEPA K = 4, which tab:main's family also contains, so seed-0 counts can differ slightly from the paper). "
          "Better / worse = metrics (of 13) where the model is significantly better / worse.", ""]
    for s in seeds:
        rows, adj = family([(name(b, s), name(o, s)) for o in OURS if o in models for b in baselines], units, tests)
        bw[s] = {(model_of(a), model_of(b)): v for (a, b), v in better_worse(rows, adj).items()}
        for (a, b, t, r, _), pv in zip(rows, adj):
            if model_of(a) == BERT and model_of(b) == ENERGY and t in ("pos", "squad"):
                sig[s, t] = pv < 0.05 and r["delta"] > 0
        if rows:
            full += [f"## Seed {s}: ours vs the baselines", ""] + contrast_table(rows, lambda n: f"`{n}`") + [""]
        rows2, adj2 = family([(name(MSE, s), name(e, s)) for e in (ENERGY12, ENERGY) if e in models], units, tests)
        bw[s].update({(model_of(a), model_of(b)): v for (a, b), v in better_worse(rows2, adj2).items()})
        if rows2:
            full += [f"## Seed {s}: Energy T-JEPA vs T-JEPA MSE top-k", ""] + contrast_table(rows2, lambda n: f"`{n}`") + [""]
    if not any(bw.values()):
        L += ["No per-unit outcomes yet (`analyze_ablation.py preds`).", ""]
    else:
        L += ["| compared | reference | " + " | ".join(f"seed {s}: better / worse (mean Δ)" for s in seeds) + " |",
              "|---|---|" + "---|" * len(seeds)]
        for a, b in [(b_, o) for o in OURS for b_ in baselines] + [(MSE, ENERGY12), (MSE, ENERGY)]:
            if any((a, b) in bw[s] for s in seeds):
                L.append(f"| `{b}` | `{a}` | " + " | ".join(
                    f"{bw[s][a, b][0]} / {bw[s][a, b][1]} ({bw[s][a, b][2]:+.2f})" if (a, b) in bw[s] else "–"
                    for s in seeds) + " |")
        L.append("")

    # 5. BERT's cone and spikes
    L += ["## 5. BERT: cone and loss spikes in every seed", "",
          f"Sentence cosine of the training diagnostics; 'enters' = first step at ≥ {COS_CONE} after the healthy "
          "phase. Spikes: loss > 0.25 above the running median (as fig:training-loss).", "",
          "| arm | final cosine | max cosine | enters the cone at | loss spikes | held-out MLM loss, last epoch |",
          "|---|---:|---:|---:|---|---:|"]
    for s in seeds:
        n = name(BERT, s)
        if n not in arms:
            continue
        c = cone(run, n)
        tr = arms[n]["train"]
        sp = spikes(tr) if tr and "loss" in tr[0] else []
        vl = arms[n]["val"][-1].get("val/loss") if arms[n]["val"] else None
        L.append(f"| `{n}` | {fmt(c.get('final'), 2)} | {fmt(c.get('max'), 2)} | "
                 f"{format(c['enter'], ',') if c.get('enter') else 'never'} | "
                 f"{', '.join(f'{x // 1000}k' for x in sp) or 'none'} | {fmt(vl, 3)} |")
    L.append("")

    # 6. outcome
    de = [d for _, d in dglue.get(ENERGY, [])]
    all_sig = len(sig) == 2 * len(seeds) and all(sig.values())
    if len(de) < len(seeds):
        verdict = "incomplete: not every seed has Energy T-JEPA and BERT"
    elif len(sig) < 2 * len(seeds):
        verdict = "incomplete: paired tests missing for some seed (analyze_ablation.py preds)"
    elif min(de) > 0 and np.mean(de) >= A_MEAN and all_sig:
        verdict = "(A) the lead holds in every seed: mean ± sd into tab:main and the text (10M_SEEDS.md, section 5)"
    elif np.mean(de) > 0:
        verdict = "(B) the lead holds on average but not by every criterion (10M_SEEDS.md, section 5)"
    else:
        verdict = "(C) no lead on average (10M_SEEDS.md, section 5)"
    L += ["## 6. Outcome (criteria fixed in advance)", "",
          f"- Δ GLUE of Energy T-JEPA vs BERT, per seed: {', '.join(fmt(d, sign=True) for d in de) or '–'} "
          f"(A: every seed > 0 and mean ≥ +{A_MEAN:.0f}; mean {fmt(float(np.mean(de)) if de else None, sign=True)})",
          f"- POS and SQuAD F1 significantly better than BERT in every seed: {'yes' if all_sig else 'no'}",
          f"- **{verdict}**", ""]

    # 7. LaTeX of tab:main (mean\std{sd}; best / second on the means)
    marks = {}
    for _, key in COLS:
        top = sorted({round(cell[m, key][0], 1) for m in models if cell[m, key][0] is not None}, reverse=True)
        marks[key] = (top[0] if top else None, top[1] if len(top) > 1 else None)

    def tex(m, key):
        v, s, _ = cell[m, key]
        if v is None:
            return "–"
        x = f"{v:.1f}"
        x = rf"\best{{{x}}}" if round(v, 1) == marks[key][0] else rf"\second{{{x}}}" if round(v, 1) == marks[key][1] else x
        return x + (rf"\std{{{s:.1f}}}" if s is not None else "")

    L += ["## 7. LaTeX rows of tab:main (mean\\std{sd}, compact method names)", "", "```latex"]
    for title, ms_ in GROUPS:
        L += [r"\midrule", rf"\multicolumn{{14}}{{l}}{{\textit{{{title}}}}} \\"]
        for m in [x for x in ms_ if x in models]:
            c = [tex(m, k) for _, k in COLS]
            c = c[:7] + [f"{c[7]} / {c[8]}"] + c[9:]                 # tab:main: MNLI-m / mm share a column
            L.append(f"{LABELS[m]} & " + " & ".join(c) + r" \\")
    L += ["```", ""]

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text("\n".join(L) + "\n")
    (out.parent / "paired_tests_seeds.md").write_text("\n".join(full) + "\n")
    # seed 0 → mean of every cell and of the Δ vs BERT, for the paper-wide revision (find_seed0_numbers.py)
    import json
    table = {m: {l: dict(seed0=cell[m, k][2], mean=cell[m, k][0], sd=cell[m, k][1]) for l, k in COLS} for m in models}
    for m, dd in dglue.items():
        ds = [d for _, d in dd]
        table[m]["Δ GLUE vs BERT"] = dict(seed0=next((d for s, d in dd if s == 0), None),
                                          mean=float(np.mean(ds)) if ds else None, sd=sd(ds))
    (out.parent / "seed_table.json").write_text(json.dumps(table, indent=1) + "\n")
    print(f"saved {out} and {out.parent / 'paired_tests_seeds.md'}")
    print(verdict)


if __name__ == "__main__":
    main()
