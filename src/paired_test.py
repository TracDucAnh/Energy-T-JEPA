# paired_test.py
# ─────────────────────────────────────────────────────────────────────────────
# Paired comparison of two frozen backbones on the SAME test units (examples,
# sentences or questions). Both backbones go through the identical stage-2
# protocol; for every test set we report Δ = score(B) − score(A) with a paired
# bootstrap 95% CI and p-value (any metric: accuracy, F1, MCC, Spearman, entity F1,
# SQuAD F1), plus an exact McNemar test where the metric is per-example accuracy.
#
# Head seed 0 reproduces the in-run evaluation and is the primary test (Holm
# correction over test sets); extra head seeds show how much the probe's own
# randomness moves the difference.
#
#   python src/paired_test.py runs/ema/backbone_ep030.pt:β=1 runs/ema_beta2/backbone_ep030.pt:β=2 \
#       --head_seeds 5 --out paired/beta1_vs_beta2
# ─────────────────────────────────────────────────────────────────────────────

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

import numpy as np
import torch
import yaml
from transformers import BertTokenizerFast

from downstream import run_task, unit_score


def mcnemar_exact(b: int, c: int) -> float:
    """Two-sided exact McNemar p-value: discordant pairs ~ Binomial(b + c, 1/2) under H0."""
    n, k = b + c, min(b, c)
    if n == 0:
        return 1.0
    log_pmf = lambda i: math.lgamma(n + 1) - math.lgamma(i + 1) - math.lgamma(n - i + 1) - n * math.log(2)
    return min(1.0, 2 * sum(math.exp(log_pmf(i)) for i in range(k + 1)))


def holm(pvals: list[float]) -> list[float]:
    order = sorted(range(len(pvals)), key=lambda i: pvals[i])
    adj, running = [0.0] * len(pvals), 0.0
    for rank, i in enumerate(order):
        running = max(running, min(1.0, (len(pvals) - rank) * pvals[i]))
        adj[i] = running
    return adj


def n_units(units: dict) -> int:
    return len(next(v for k, v in units.items() if k != "metric"))


def paired_bootstrap(fn, n: int, n_boot: int = 2000, seed: int = 0) -> np.ndarray:
    """fn(idx) evaluated on n_boot resamples of the shared unit indices."""
    rng = np.random.default_rng(seed)
    return np.array([fn(rng.integers(0, n, n)) for _ in range(n_boot)])


def with_squad_em(units: dict) -> dict:
    """{test: [units per head seed]} plus a SQuAD exact-match test set scored on the same questions
    as SQuAD F1, so that both SQuAD metrics get paired tests (older unit files lack it)."""
    if "squad" in units and "squad_em" not in units:
        units = dict(units, squad_em=[dict(metric="squad_em", em=u["em"], f1=u["f1"]) for u in units["squad"]])
    return units


def paired_compare(ua: dict, ub: dict, n_boot: int = 2000, seed: int = 0) -> dict:
    """Δ = score(B) − score(A) on the same units: paired-bootstrap CI and p, McNemar for per-example accuracy."""
    n = n_units(ua)
    sa, sb = unit_score(ua), unit_score(ub)
    boots = paired_bootstrap(lambda idx: unit_score(ub, idx) - unit_score(ua, idx), n, n_boot, seed)
    lo, hi = np.percentile(boots, [2.5, 97.5])
    p_boot = min(1.0, 2 * min((boots <= 0).mean(), (boots >= 0).mean()))
    out = dict(score_a=sa, score_b=sb, delta=sb - sa, ci_lo=float(lo), ci_hi=float(hi), p_boot=float(p_boot),
               n=n, metric=ua["metric"])
    if ua["metric"] == "accuracy" and "pred" in ua:
        ok_a, ok_b = ua["pred"] == ua["label"], ub["pred"] == ub["label"]
        b, c = int((ok_a & ~ok_b).sum()), int((~ok_a & ok_b).sum())
        out.update(only_a=b, only_b=c, p_mcnemar=mcnemar_exact(b, c))
    out["p"] = out.get("p_mcnemar", out["p_boot"])
    return out


@torch.no_grad()
def predictions(ckpt_path: str, tokenizer, eval_cfg: dict, seeds: int, device) -> dict:
    """{test name: [per-unit outcomes for each head seed]} for one backbone."""
    from tjepa import build_encoder

    ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    encoder = build_encoder(ckpt["max_length"])
    encoder.load_state_dict(ckpt["encoder"])
    encoder.requires_grad_(False).eval().to(device)
    out = {}
    for name in eval_cfg["tasks"]:
        with torch.enable_grad():
            per_seed = run_task(encoder, tokenizer, name, eval_cfg, device, seeds=range(seeds))
        for t in per_seed[0][1]:
            out[t] = [units[t] for _, units in per_seed]
            print(f"  {ckpt_path}  {t:8s} score per head seed: "
                  + " ".join(f"{unit_score(u):.4f}" for u in out[t]), flush=True)
    return with_squad_em(out)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("backbones", nargs=2, help="CKPT[:LABEL] for A (reference) and B")
    p.add_argument("--config", default="configs/default.yaml")
    p.add_argument("--cache_dir", default=None)
    p.add_argument("--head_seeds", type=int, default=5)
    p.add_argument("--out", required=True, help="output prefix: writes <out>.json and <out>_units.pt")
    args = p.parse_args()

    cfg = yaml.safe_load(open(args.config))
    eval_cfg = cfg["eval"]
    if args.cache_dir:
        eval_cfg["cache_dir"] = args.cache_dir
    device = "cuda" if torch.cuda.is_available() else "cpu"
    tokenizer = BertTokenizerFast.from_pretrained(cfg["data"]["tokenizer"])

    (path_a, _, label_a), (path_b, _, label_b) = (s.partition(":") for s in args.backbones)
    units_a = predictions(path_a, tokenizer, eval_cfg, args.head_seeds, device)
    units_b = predictions(path_b, tokenizer, eval_cfg, args.head_seeds, device)

    tests = list(units_a)
    primary = {t: paired_compare(units_a[t][0], units_b[t][0]) for t in tests}
    p_holm = holm([primary[t]["p"] for t in tests])
    result = dict(a=dict(ckpt=path_a, label=label_a or path_a), b=dict(ckpt=path_b, label=label_b or path_b),
                  head_seeds=args.head_seeds, tests={})
    for t, ph in zip(tests, p_holm):
        deltas = [unit_score(ub) - unit_score(ua) for ua, ub in zip(units_a[t], units_b[t])]
        result["tests"][t] = dict(primary=dict(**primary[t], p_holm=ph), delta_per_seed=deltas)

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    torch.save(dict(a=units_a, b=units_b), f"{out}_units.pt")
    Path(f"{out}.json").write_text(json.dumps(result, indent=2))

    la, lb = result["a"]["label"], result["b"]["label"]
    print(f"\n| test | metric | {la} | {lb} | Δ ({lb} − {la}) [95% CI] | p | Holm p | Δ over {args.head_seeds} head seeds |")
    print("|---|---|---|---|---|---|---|---|")
    for t in tests:
        r, ds = result["tests"][t]["primary"], result["tests"][t]["delta_per_seed"]
        print(f"| {t} | {r['metric']} | {100 * r['score_a']:.2f} | {100 * r['score_b']:.2f} | "
              f"{100 * r['delta']:+.2f} [{100 * r['ci_lo']:+.2f}, {100 * r['ci_hi']:+.2f}] | {r['p']:.3g} | "
              f"{r['p_holm']:.3g} | {100 * np.mean(ds):+.2f} [{100 * min(ds):+.2f}, {100 * max(ds):+.2f}] |")


if __name__ == "__main__":
    main()
