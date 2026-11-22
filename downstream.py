# downstream.py
# ─────────────────────────────────────────────────────────────────────────────
# Stage 2: freeze the pretrained backbone, extract mean-pooled sentence
# features once, train a head (linear probe by default) for a few epochs.
#
# Pair tasks (SNLI) encode each sentence separately and use [u, v, |u−v|, u·v]
# since the backbone was pretrained on single sentences.
#
# Floor = chance: accuracy of always predicting the most frequent test class
# (≈ 1/C on balanced tasks), reported as `chance_acc` next to every result.
#
# Called from pretrain.py every `eval.every_epochs`, or standalone:
#   python downstream.py --ckpt runs/ema/backbone_ep010.pt
# ─────────────────────────────────────────────────────────────────────────────

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F
import yaml
from datasets import load_dataset
from transformers import BertModel, BertTokenizerFast

TASKS = {
    "sst2":    dict(path="stanfordnlp/sst2", text=("sentence",), train="train", test="validation", num_labels=2),
    "ag_news": dict(path="fancyzhx/ag_news", text=("text",), train="train", test="test", num_labels=4),
    "snli":    dict(path="stanfordnlp/snli", text=("premise", "hypothesis"), train="train", test="test", num_labels=3),
}


# ── data ──────────────────────────────────────────────────────────────────────

def _pack(seqs: list[list[int]]) -> dict:
    lengths = torch.tensor([len(s) for s in seqs], dtype=torch.long)
    offsets = torch.zeros(len(seqs) + 1, dtype=torch.long)
    offsets[1:] = lengths.cumsum(0)
    return dict(ids=torch.tensor([t for s in seqs for t in s], dtype=torch.int32), offsets=offsets)


def load_task(name: str, tokenizer, max_length: int, cache_dir: str | Path) -> dict:
    """Tokenized task, cached on disk: {split: {"labels", <text_col>: packed ids}}."""
    cache = Path(cache_dir) / f"{name}_len{max_length}.pt"
    if cache.exists():
        return torch.load(cache)
    spec = TASKS[name]
    ds = load_dataset(spec["path"])
    out = {}
    for split in ("train", "test"):
        d = ds[spec[split]].filter(lambda x: x["label"] >= 0)
        entry = {"labels": torch.tensor(list(d["label"]), dtype=torch.long)}
        for col in spec["text"]:
            entry[col] = _pack(tokenizer(list(d[col]), truncation=True, max_length=max_length)["input_ids"])
        out[split] = entry
    cache.parent.mkdir(parents=True, exist_ok=True)
    torch.save(out, cache)
    return out


@torch.no_grad()
def extract_features(encoder: BertModel, packed: dict, device, batch_size=1024,
                     amp_dtype=torch.bfloat16) -> torch.Tensor:
    """Mean-pooled last-layer features [N, D] (float32, on device)."""
    ids, offsets = packed["ids"], packed["offsets"]
    lengths = offsets[1:] - offsets[:-1]
    order = torch.argsort(lengths, descending=True)
    feats = torch.empty(len(lengths), encoder.config.hidden_size, device=device)
    for s in range(0, len(order), batch_size):
        idx = order[s:s + batch_size]
        L = int(lengths[idx].max())
        batch = torch.zeros(len(idx), L, dtype=torch.long)
        attn = torch.zeros(len(idx), L, dtype=torch.long)
        for r, i in enumerate(idx.tolist()):
            n = int(lengths[i])
            batch[r, :n] = ids[offsets[i]:offsets[i] + n]
            attn[r, :n] = 1
        batch, attn = batch.to(device), attn.to(device)
        with torch.autocast(device_type=torch.device(device).type, dtype=amp_dtype,
                            enabled=amp_dtype is not None):
            h = encoder(input_ids=batch, attention_mask=attn).last_hidden_state.float()
        m = attn.unsqueeze(-1).float()
        feats[idx.to(device)] = (h * m).sum(1) / m.sum(1)
    return feats


def task_features(encoder, data: dict, spec: dict, device, batch_size) -> torch.Tensor:
    cols = [extract_features(encoder, data[c], device, batch_size) for c in spec["text"]]
    if len(cols) == 1:
        return cols[0]
    u, v = cols
    return torch.cat([u, v, (u - v).abs(), u * v], dim=-1)


# ── head ──────────────────────────────────────────────────────────────────────

def make_head(in_dim: int, num_labels: int, kind: str) -> nn.Module:
    if kind == "linear":
        return nn.Linear(in_dim, num_labels)
    if kind == "mlp":
        return nn.Sequential(nn.Linear(in_dim, 512), nn.GELU(), nn.Dropout(0.1), nn.Linear(512, num_labels))
    raise ValueError(f"unknown head {kind!r}")


def train_head(Xtr, ytr, Xte, yte, num_labels, head="linear", epochs=5, batch_size=256,
               lr=1e-3, weight_decay=1e-4, seed=0, return_preds=False) -> dict:
    mu, sd = Xtr.mean(0), Xtr.std(0) + 1e-6          # standardize with train statistics
    Xtr, Xte = (Xtr - mu) / sd, (Xte - mu) / sd
    ytr, yte = ytr.to(Xtr.device), yte.to(Xtr.device)

    torch.manual_seed(seed)
    model = make_head(Xtr.shape[1], num_labels, head).to(Xtr.device)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)
    steps = epochs * math.ceil(len(Xtr) / batch_size)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=steps)
    for _ in range(epochs):
        model.train()
        perm = torch.randperm(len(Xtr), device=Xtr.device)
        for s in range(0, len(Xtr), batch_size):
            idx = perm[s:s + batch_size]
            loss = F.cross_entropy(model(Xtr[idx]), ytr[idx])
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
            sched.step()

    model.eval()
    with torch.no_grad():
        acc = lambda X, y: float((model(X).argmax(-1) == y).float().mean())
        out = dict(train_acc=acc(Xtr, ytr), test_acc=acc(Xte, yte))
        if return_preds:                             # per-example test predictions, for paired tests
            out["test_pred"] = model(Xte).argmax(-1).cpu()
        return out


def chance_accuracy(labels: torch.Tensor, num_labels: int) -> float:
    """Best input-independent guess: always predict the most frequent class."""
    return float(torch.bincount(labels, minlength=num_labels).max() / len(labels))


# ── entry points ──────────────────────────────────────────────────────────────

def evaluate_backbone(encoder: BertModel, tokenizer, eval_cfg: dict, device) -> dict:
    """Frozen-backbone evaluation on every task in eval_cfg['tasks']. Returns {task: metrics}."""
    was_training = encoder.training
    encoder.eval()
    results = {}
    for name in eval_cfg["tasks"]:
        spec = TASKS[name]
        data = load_task(name, tokenizer, eval_cfg["max_length"], eval_cfg["cache_dir"])
        Xtr = task_features(encoder, data["train"], spec, device, eval_cfg["encode_batch_size"])
        Xte = task_features(encoder, data["test"], spec, device, eval_cfg["encode_batch_size"])
        results[name] = train_head(
            Xtr, data["train"]["labels"], Xte, data["test"]["labels"], spec["num_labels"],
            head=eval_cfg["head"], epochs=eval_cfg["epochs"], batch_size=eval_cfg["batch_size"],
            lr=eval_cfg["lr"], weight_decay=eval_cfg["weight_decay"],
        )
        results[name]["chance_acc"] = chance_accuracy(data["test"]["labels"], spec["num_labels"])
        print(f"    [downstream] {name:8s} train={results[name]['train_acc']:.4f}  "
              f"test={results[name]['test_acc']:.4f}  chance={results[name]['chance_acc']:.4f}",
              flush=True)
        del Xtr, Xte
    encoder.train(was_training)
    return results


def main():
    from tjepa import build_encoder

    p = argparse.ArgumentParser()
    p.add_argument("--ckpt", required=True, help="backbone_epXXX.pt saved by pretrain.py")
    p.add_argument("--config", default="configs/default.yaml")
    p.add_argument("--tasks", nargs="*", default=None)
    p.add_argument("--head", default=None, choices=["linear", "mlp"])
    p.add_argument("--out", default=None, help="append results as a JSON line here")
    args = p.parse_args()

    cfg = yaml.safe_load(open(args.config))
    eval_cfg = cfg["eval"]
    if args.tasks:
        eval_cfg["tasks"] = args.tasks
    if args.head:
        eval_cfg["head"] = args.head
    device = "cuda" if torch.cuda.is_available() else "cpu"

    ckpt = torch.load(args.ckpt, map_location="cpu")
    encoder = build_encoder(ckpt["max_length"])
    encoder.load_state_dict(ckpt["encoder"])
    encoder.requires_grad_(False)
    tokenizer = BertTokenizerFast.from_pretrained(cfg["data"]["tokenizer"])

    results = evaluate_backbone(encoder.to(device), tokenizer, eval_cfg, device)
    if args.out:
        with open(args.out, "a") as f:
            f.write(json.dumps(dict(model=args.ckpt, epoch=ckpt["epoch"], **results)) + "\n")


if __name__ == "__main__":
    main()
