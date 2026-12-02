# collect_downstream.py
# ─────────────────────────────────────────────────────────────────────────────
# Collects the frozen-backbone + linear-head results of every scale-study model at the
# final epoch (logs/downstream.jsonl) into three markdown tables:
#   1. token benchmark  POS (UD English-EWT, accuracy) · NER (CoNLL-2003, entity-level F1)
#   2. GLUE benchmark   CoLA (MCC) · SST-2 (acc) · MRPC (F1 / acc) · STS-B (Spearman) · QQP (F1 / acc)
#                       · MNLI-m / -mm (acc) · QNLI (acc) · RTE (acc) · average
#   3. QA benchmark     SQuAD v1.1 dev (F1 / exact match)
# An arm that diverged (divergence.py) is shown at its last checkpoint before the onset.
# "Random initialization" is the epoch-0 evaluation (eval.at_start) of the untrained backbone,
# the shared starting point of the T-JEPA arms. All scores ×100; best trained model in bold.
#
#   python src/collect_downstream.py --run_dir runs/scale_1M        # run automatically by run_scale.sh
#   → <run_dir>/report/downstream_tables.md
# ─────────────────────────────────────────────────────────────────────────────

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

from divergence import describe as describe_divergence, load as load_divergence, record_at

RANDOM = "random"
MODELS = [  # (arm, full name, configuration), by group: MLM · latent prediction · joint embedding · ours
    (RANDOM, "Random initialization", "untrained BERT-base, epoch 0"),
    ("bert_mlm", "BERT", "MLM · masked language modeling"),
    ("spanbert", "SpanBERT", "MLM · span masking + span boundary objective"),
    ("electra", "ELECTRA", "replaced token detection · 1/3-width generator"),
    ("d2v", "Data2vec", "latent prediction · top-10 FFN targets, Smooth L1"),
    ("bootbert", "BootBERT", "latent prediction · EMA teacher's last layer + 0.1 MLM · original LAMB recipe"),
    ("vicreg", "VICReg", "joint embedding · two span-masked views"),
    ("barlow_twins", "Barlow Twins", "joint embedding · two span-masked views"),
    ("naive_tjepa", "Naive T-JEPA (I-JEPA-style)", "visible context, mask-token queries, last layer, MSE"),
    ("mse_last", "T-JEPA (MSE)", "target ablation · last-layer targets"),
    ("energy_last", "Energy T-JEPA", "target ablation · last-layer targets"),
    ("mse_topk", "T-JEPA (MSE) (ours)", "top-8 targets, squared error"),
    ("energy_topk", "Energy T-JEPA (ours)", "top-8 targets, energy score β = 1, K = 4"),
]
RANDOM_SOURCES = ["energy_topk", "energy_last", "mse_topk", "mse_last", "naive_tjepa", "d2v"]   # same init, epoch-0 record

# (column header, log key) per table; a log key is "<test>/<field>"
TOKEN = [("POS · accuracy", "pos/test_score"), ("NER · entity F1", "ner/test_score")]
GLUE = [("CoLA · MCC", "cola/test_score"), ("SST-2 · acc", "sst2/test_score"),
        ("MRPC · F1", "mrpc/test_score"), ("MRPC · acc", "mrpc/test_acc"),
        ("STS-B · Spearman", "stsb/test_score"), ("QQP · F1", "qqp/test_score"), ("QQP · acc", "qqp/test_acc"),
        ("MNLI-m · acc", "mnli_m/test_score"), ("MNLI-mm · acc", "mnli_mm/test_score"),
        ("QNLI · acc", "qnli/test_score"), ("RTE · acc", "rte/test_score")]
QA = [("SQuAD v1.1 · F1", "squad/test_score"), ("SQuAD v1.1 · EM", "squad/test_em")]
# GLUE average: one number per task as on the GLUE leaderboard (MRPC, QQP: mean of F1 and acc;
# MNLI: mean of m and mm); STS-B uses Spearman only (Pearson is not logged)
GLUE_AVG = [["cola/test_score"], ["sst2/test_score"], ["mrpc/test_score", "mrpc/test_acc"], ["stsb/test_score"],
            ["qqp/test_score", "qqp/test_acc"], ["mnli_m/test_score", "mnli_mm/test_score"],
            ["qnli/test_score"], ["rte/test_score"]]


def read_jsonl(path: Path) -> list[dict]:
    return [json.loads(l) for l in path.read_text().splitlines() if l.strip()] if path.exists() else []


def num(rec: dict | None, key: str) -> float:
    v = (rec or {}).get(key)
    return float(v) if isinstance(v, (int, float)) and not math.isnan(v) else math.nan


def glue_avg(rec: dict | None) -> float:
    parts = [sum(vals) / len(vals) for vals in ([num(rec, k) for k in keys] for keys in GLUE_AVG)]
    return sum(parts) / len(parts)   # nan if any task is missing


def collect(run: Path, epoch: int | None):
    """→ (rows [(name, config, epoch or None, record or None)], chance record, notes)."""
    logs = {a: read_jsonl(run / a / "logs" / "downstream.jsonl") for a, _, _ in MODELS if a != RANDOM}
    final = epoch if epoch is not None else max((r["epoch"] for recs in logs.values() for r in recs), default=None)
    if final is None:
        raise SystemExit(f"no logs/downstream.jsonl under {run}")
    rows, notes = [], []
    for arm, name, cfg in MODELS:
        if arm == RANDOM:
            src = next((a for a in RANDOM_SOURCES if any(r["epoch"] == 0 for r in logs[a])), None)
            rec = next((r for r in logs[src] if r["epoch"] == 0), None) if src else None
            rows.append((name, cfg, 0 if rec else None, rec))
            if src:
                notes.append(f"Random initialization: epoch-0 evaluation logged by `{src}`.")
            continue
        recs, div = logs[arm], load_divergence(run / arm)
        rec = record_at(recs, div, final)
        if div and rec is not None and rec["epoch"] != final:
            notes.append(describe_divergence(arm, div, final))
        elif rec is None and recs:
            rec = recs[-1]
            notes.append(f"{name} ({cfg}): no epoch-{final} evaluation, its last one (epoch {rec['epoch']}) is shown.")
        elif rec is None:
            notes.append(f"{name} ({cfg}): no downstream log (`{run / arm}`), row left empty.")
        rows.append((name, cfg, rec["epoch"] if rec else None, rec))
    chance = next((r for _, _, _, r in rows[1:] if r), None)   # majority-class baseline, identical for every model
    return final, rows, chance, notes


def table(title: str, cols: list[tuple[str, str]], rows, chance, extra: tuple[str, callable] | None = None,
          first_trained: int = 1) -> list[str]:
    """rows[first_trained:] are the trained models competing for bold (rows before it: references)."""
    heads = [h for h, _ in cols] + ([extra[0]] if extra else [])
    vals = [[num(rec, k) for _, k in cols] + ([extra[1](rec)] if extra else []) for _, _, _, rec in rows]
    trained = [[v[j] for v in vals[first_trained:] if not math.isnan(v[j])] for j in range(len(heads))]
    best = [max(t) if len(set(t)) > 1 else math.nan for t in trained]   # no bold when every model ties

    def cell(x, j=None, bold=False):
        if math.isnan(x):
            return "–"
        s = f"{100 * x:.1f}"
        return f"**{s}**" if bold and j is not None and x == best[j] else s

    out = [f"### {title}", "", "| Model | Configuration | Epoch | " + " | ".join(heads) + " |",
           "|---|---|---:|" + "---:|" * len(heads)]
    for i, ((name, cfg, ep, _), v) in enumerate(zip(rows, vals)):
        out.append(f"| {name} | {cfg} | {'–' if ep is None else ep} | "
                   + " | ".join(cell(x, j, bold=i >= first_trained) for j, x in enumerate(v)) + " |")
    ch = [num(chance, k.rsplit("/", 1)[0] + "/chance_score") if k.endswith("/test_score") else math.nan for _, k in cols]
    if any(x > 0 for x in ch):                                 # skip when chance is 0 everywhere (SQuAD)
        out.append("| *Majority class* | *always the most frequent training label* | | "
                   + " | ".join(cell(x) for x in ch) + (" | " if extra else "") + " |")
    return out + [""]


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--run_dir", default="runs/scale_1M")
    p.add_argument("--epoch", type=int, default=None, help="default: the last epoch found in the logs")
    p.add_argument("--out", default=None, help="default: <run_dir>/report/downstream_tables.md")
    args = p.parse_args()

    run = Path(args.run_dir)
    epoch, rows, chance, notes = collect(run, args.epoch)
    md = [f"# Downstream results at epoch {epoch}", "",
          "Frozen backbone + linear head (one seed). All scores ×100; **bold** = best trained model per column. "
          "Every model: BERT-base, the same pretraining sentences, epochs and effective batch.", ""]
    md += table("1. Token benchmark (POS, NER)", TOKEN, rows, chance)
    md += ["POS: UD English-EWT test, UPOS tag accuracy. NER: CoNLL-2003 English test, entity-level F1 "
           "(exact span and type). Each word is probed on its first sub-word.", ""]
    md += table("2. GLUE benchmark", GLUE, rows, chance, extra=("GLUE avg", glue_avg))
    md += ["GLUE dev sets. CoLA: Matthews correlation. STS-B: Spearman correlation of a linear regressor. "
           "MRPC, QQP: F1 of the positive class and accuracy. MNLI-m / -mm: matched / mismatched dev accuracy. "
           "Pair tasks encode the two sentences separately, features [u, v, |u−v|, u·v]. "
           "GLUE avg: mean over the 8 tasks (MRPC, QQP: mean of F1 and acc; MNLI: mean of m and mm; "
           "STS-B: Spearman only); – if a task is missing.", ""]
    md += table("3. QA benchmark (SQuAD)", QA, rows, chance)
    md += ["SQuAD v1.1 dev: token-overlap F1 and exact match (EM) of the predicted answer span, "
           "linear start/end head on the frozen states, sliding 128-token windows.", ""]
    if notes:
        md += ["**Notes**", ""] + [f"- {n}" for n in notes] + [""]

    out = Path(args.out or run / "report" / "downstream_tables.md")
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text("\n".join(md))
    print("\n".join(md))
    print(f"saved {out}")


if __name__ == "__main__":
    main()
