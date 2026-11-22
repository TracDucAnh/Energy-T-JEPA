# paired_test.py
# ─────────────────────────────────────────────────────────────────────────────
# Paired comparison of two frozen backbones on the SAME test examples.
# Both backbones go through the identical stage-2 protocol (features, linear
# head, 5 epochs); each task is then tested with an exact McNemar test on the
# discordant pairs, which is far tighter than comparing two independent CIs.
#
# Head seed 0 reproduces the in-run evaluation and is the primary test (Holm
# correction over tasks); extra head seeds show how much the probe's own
# randomness moves the difference.
#
#   python paired_test.py runs/ema/backbone_ep030.pt:β=1 runs/ema_beta2/backbone_ep030.pt:β=2 \
#       --head_seeds 5 --out paired/beta1_vs_beta2
# ─────────────────────────────────────────────────────────────────────────────

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

import torch
import yaml
from transformers import BertTokenizerFast

from downstream import TASKS, load_task, task_features, train_head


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


def paired_stats(pred_a, pred_b, labels) -> dict:
    ok_a, ok_b = pred_a == labels, pred_b == labels
    b = int((ok_a & ~ok_b).sum())          # only A correct
    c = int((~ok_a & ok_b).sum())          # only B correct
    n = len(labels)
    delta = (c - b) / n                    # acc(B) − acc(A)
    se = math.sqrt(max(b + c - (c - b) ** 2 / n, 0.0)) / n
    return dict(acc_a=float(ok_a.float().mean()), acc_b=float(ok_b.float().mean()), n=n,
                only_a=b, only_b=c, delta=delta, ci95=1.96 * se, p=mcnemar_exact(b, c))


@torch.no_grad()
def predictions(ckpt_path: str, tokenizer, eval_cfg: dict, seeds: int, device) -> dict:
    """{task: LongTensor [seeds, N_test]} for one backbone."""
    from tjepa import build_encoder

    ckpt = torch.load(ckpt_path, map_location="cpu")
    encoder = build_encoder(ckpt["max_length"])
    encoder.load_state_dict(ckpt["encoder"])
    encoder.requires_grad_(False).eval().to(device)
    out = {}
    for name in eval_cfg["tasks"]:
        spec = TASKS[name]
        data = load_task(name, tokenizer, eval_cfg["max_length"], eval_cfg["cache_dir"])
        Xtr = task_features(encoder, data["train"], spec, device, eval_cfg["encode_batch_size"])
        Xte = task_features(encoder, data["test"], spec, device, eval_cfg["encode_batch_size"])
        with torch.enable_grad():
            runs = [train_head(Xtr, data["train"]["labels"], Xte, data["test"]["labels"], spec["num_labels"],
                               head=eval_cfg["head"], epochs=eval_cfg["epochs"], batch_size=eval_cfg["batch_size"],
                               lr=eval_cfg["lr"], weight_decay=eval_cfg["weight_decay"], seed=s, return_preds=True)
                    for s in range(seeds)]
        out[name] = torch.stack([r["test_pred"] for r in runs])
        print(f"  {ckpt_path}  {name:8s} test acc per head seed: "
              + " ".join(f"{r['test_acc']:.4f}" for r in runs), flush=True)
        del Xtr, Xte
    return out


def main():
    p = argparse.ArgumentParser()
    p.add_argument("backbones", nargs=2, help="CKPT[:LABEL] for A (reference) and B")
    p.add_argument("--config", default="configs/default.yaml")
    p.add_argument("--cache_dir", default=None)
    p.add_argument("--head_seeds", type=int, default=5)
    p.add_argument("--out", required=True, help="output prefix: writes <out>.json and <out>_preds.pt")
    args = p.parse_args()

    cfg = yaml.safe_load(open(args.config))
    eval_cfg = cfg["eval"]
    if args.cache_dir:
        eval_cfg["cache_dir"] = args.cache_dir
    device = "cuda" if torch.cuda.is_available() else "cpu"
    tokenizer = BertTokenizerFast.from_pretrained(cfg["data"]["tokenizer"])

    (path_a, _, label_a), (path_b, _, label_b) = (s.partition(":") for s in args.backbones)
    pred_a = predictions(path_a, tokenizer, eval_cfg, args.head_seeds, device)
    pred_b = predictions(path_b, tokenizer, eval_cfg, args.head_seeds, device)
    labels = {t: load_task(t, tokenizer, eval_cfg["max_length"], eval_cfg["cache_dir"])["test"]["labels"]
              for t in eval_cfg["tasks"]}

    tasks = eval_cfg["tasks"]
    per_seed = {t: [paired_stats(pred_a[t][s], pred_b[t][s], labels[t]) for s in range(args.head_seeds)]
                for t in tasks}
    p_holm = holm([per_seed[t][0]["p"] for t in tasks])
    result = dict(a=dict(ckpt=path_a, label=label_a or path_a), b=dict(ckpt=path_b, label=label_b or path_b),
                  head_seeds=args.head_seeds, tasks={})
    for t, ph in zip(tasks, p_holm):
        deltas = [r["delta"] for r in per_seed[t]]
        result["tasks"][t] = dict(primary=dict(**per_seed[t][0], p_holm=ph), per_seed=per_seed[t],
                                  delta_mean=sum(deltas) / len(deltas),
                                  delta_min=min(deltas), delta_max=max(deltas),
                                  seeds_p_below_05=sum(r["p"] < 0.05 for r in per_seed[t]))

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    torch.save(dict(a=pred_a, b=pred_b, labels=labels), f"{out}_preds.pt")
    Path(f"{out}.json").write_text(json.dumps(result, indent=2))

    la, lb = result["a"]["label"], result["b"]["label"]
    print(f"\n| task | acc {la} | acc {lb} | only {la} ✓ | only {lb} ✓ | Δ ({lb} − {la}) ± 95% CI | "
          f"McNemar p | Holm p | Δ over {args.head_seeds} head seeds |")
    print("|---|---|---|---|---|---|---|---|---|")
    for t in tasks:
        r, s = result["tasks"][t]["primary"], result["tasks"][t]
        print(f"| {t} | {100 * r['acc_a']:.2f} | {100 * r['acc_b']:.2f} | {r['only_a']} | {r['only_b']} | "
              f"{100 * r['delta']:+.2f} ± {100 * r['ci95']:.2f} | {r['p']:.3g} | {r['p_holm']:.3g} | "
              f"{100 * s['delta_mean']:+.2f} [{100 * s['delta_min']:+.2f}, {100 * s['delta_max']:+.2f}], "
              f"p<.05 in {s['seeds_p_below_05']}/{args.head_seeds} |")


if __name__ == "__main__":
    main()
