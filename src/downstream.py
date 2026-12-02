# downstream.py
# ─────────────────────────────────────────────────────────────────────────────
# Stage 2: freeze the pretrained backbone and train a LINEAR head per task.
#
#   group   task      data (test split)                       metric (primary)
#   token   pos       UD English-EWT, UPOS (test)              accuracy
#           ner       CoNLL-2003 English (test)                entity-level F1
#   GLUE    cola      dev                                      Matthews corr.
#           sst2      dev                                      accuracy
#           mrpc      dev                                      F1 (+ accuracy)
#           stsb      dev                                      Spearman (+ zero-shot cosine Spearman)
#           qqp       dev                                      F1 (+ accuracy)
#           mnli      dev matched → mnli_m, mismatched → mnli_mm   accuracy
#           qnli      dev                                      accuracy
#           rte       dev                                      accuracy
#   QA      squad     SQuAD v1.1 dev                           F1 (+ exact match)
#
# Sentence tasks use mean-pooled last-layer features; pair tasks encode each sentence
# separately and use [u, v, |u−v|, u·v] (the backbone was pretrained on single
# sentences). Token tasks probe the first sub-word of every word. SQuAD encodes
# [CLS] question [SEP] context-window [SEP] (sliding windows: the backbone has 128
# positions) and trains a linear start/end head on the frozen states, streamed.
#
# Every test set reports `test_score` (primary metric, in [0, 1] except Spearman/MCC),
# `train_score`, `chance_score` (always predicting the majority training class; 0 for
# MCC/Spearman/F1-type spans) and `n_test`. With return_units=True it also returns the
# per-unit outcomes (example, sentence or question) used for paired tests.
#
#   python src/downstream.py --ckpt runs/ema/backbone_ep030.pt
# ─────────────────────────────────────────────────────────────────────────────

from __future__ import annotations

import argparse
import collections
import json
import math
import re
import string
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import yaml
from datasets import load_dataset
from transformers import BertModel, BertTokenizerFast

UPOS = ["ADJ", "ADP", "ADV", "AUX", "CCONJ", "DET", "INTJ", "NOUN", "NUM", "PART", "PRON", "PROPN", "PUNCT",
        "SCONJ", "SYM", "VERB", "X"]
CONLL = ["O", "B-PER", "I-PER", "B-ORG", "I-ORG", "B-LOC", "I-LOC", "B-MISC", "I-MISC"]
GLUE = "nyu-mll/glue"

# kind: single | pair | regression | token | span.  tests: result name → split.
TASKS = {
    "pos":     dict(kind="token", path="universal-dependencies/universal_dependencies", name="en_ewt",
                    train="train", tests={"pos": "test"}, tags=UPOS, tag_col="upos", metric="accuracy"),
    "ner":     dict(kind="token", path="eriktks/conll2003", revision="refs/convert/parquet",
                    train="train", tests={"ner": "test"}, tags=CONLL, tag_col="ner_tags", metric="entity_f1"),
    "cola":    dict(kind="single", path=GLUE, name="cola", text=("sentence",), train="train",
                    tests={"cola": "validation"}, num_labels=2, metric="mcc"),
    "sst2":    dict(kind="single", path=GLUE, name="sst2", text=("sentence",), train="train",
                    tests={"sst2": "validation"}, num_labels=2, metric="accuracy"),
    "mrpc":    dict(kind="pair", path=GLUE, name="mrpc", text=("sentence1", "sentence2"), train="train",
                    tests={"mrpc": "validation"}, num_labels=2, metric="f1"),
    "stsb":    dict(kind="regression", path=GLUE, name="stsb", text=("sentence1", "sentence2"), train="train",
                    tests={"stsb": "validation"}, metric="spearman"),
    "qqp":     dict(kind="pair", path=GLUE, name="qqp", text=("question1", "question2"), train="train",
                    tests={"qqp": "validation"}, num_labels=2, metric="f1"),
    "mnli":    dict(kind="pair", path=GLUE, name="mnli", text=("premise", "hypothesis"), train="train",
                    tests={"mnli_m": "validation_matched", "mnli_mm": "validation_mismatched"}, num_labels=3,
                    metric="accuracy"),
    "qnli":    dict(kind="pair", path=GLUE, name="qnli", text=("question", "sentence"), train="train",
                    tests={"qnli": "validation"}, num_labels=2, metric="accuracy"),
    "rte":     dict(kind="pair", path=GLUE, name="rte", text=("sentence1", "sentence2"), train="train",
                    tests={"rte": "validation"}, num_labels=2, metric="accuracy"),
    "squad":   dict(kind="span", path="rajpurkar/squad", train="train", tests={"squad": "validation"}, metric="squad_f1"),
    # not in the default benchmark: kept for the topic-colored point clouds and old runs
    "ag_news": dict(kind="single", path="fancyzhx/ag_news", text=("text",), train="train",
                    tests={"ag_news": "test"}, num_labels=4, metric="accuracy"),
}


# ── tokenized data, cached on disk ────────────────────────────────────────────

def _pack(seqs: list[list[int]], dtype=torch.int32) -> dict:
    lengths = torch.tensor([len(s) for s in seqs], dtype=torch.long)
    offsets = torch.zeros(len(seqs) + 1, dtype=torch.long)
    offsets[1:] = lengths.cumsum(0)
    return dict(ids=torch.tensor([t for s in seqs for t in s], dtype=dtype), offsets=offsets)


def _unpack(packed: dict, i: int) -> torch.Tensor:
    return packed["ids"][packed["offsets"][i]:packed["offsets"][i + 1]]


def _load_split(spec, split):
    kw = dict(revision=spec["revision"]) if "revision" in spec else {}
    return load_dataset(spec["path"], spec.get("name"), split=split, **kw)


def _prep_sentences(spec, d, tokenizer, max_length):
    entry = {"labels": torch.tensor(list(d["label"]),
                                    dtype=torch.float32 if spec["kind"] == "regression" else torch.long)}
    for col in spec["text"]:
        entry[col] = _pack(tokenizer(list(d[col]), truncation=True, max_length=max_length)["input_ids"])
    return entry


def _prep_tokens(spec, d, tokenizer, max_length):
    """Word-level tags → label on the first sub-word of each word, -100 elsewhere."""
    tag_id = {t: i for i, t in enumerate(spec["tags"])}
    words = [list(w) for w in d["tokens"]]
    tags = [[t if isinstance(t, int) else tag_id.get(t, -100) for t in seq] for seq in d[spec["tag_col"]]]
    enc = tokenizer(words, is_split_into_words=True, truncation=True, max_length=max_length)
    labels = []
    for b, seq in enumerate(tags):
        lab, prev = [], None
        for w in enc.word_ids(b):
            lab.append(-100 if w is None or w == prev else seq[w])
            prev = w
        labels.append(lab)
    return dict(input=_pack(enc["input_ids"]), tags=_pack(labels, torch.int16), n=len(words))


def _prep_squad(spec, d, tokenizer, max_length, stride, max_query, train):
    """Sliding windows over the context; train windows get start/end labels (0 = [CLS] = no answer here)."""
    questions = [tokenizer.decode(tokenizer(q, add_special_tokens=False, truncation=True,
                                            max_length=max_query)["input_ids"]) for q in d["question"]]
    contexts, answers = list(d["context"]), list(d["answers"])
    enc = tokenizer(questions, contexts, truncation="only_second", max_length=max_length, stride=stride,
                    return_overflowing_tokens=True, return_offsets_mapping=True)
    ids, ctx_range, offsets, starts, ends, example = [], [], [], [], [], []
    for w, sample in enumerate(enc["overflow_to_sample_mapping"]):
        seq_ids = enc.sequence_ids(w)
        c0 = seq_ids.index(1)
        c1 = len(seq_ids) - 1 - seq_ids[::-1].index(1)              # inclusive context token range
        off = enc["offset_mapping"][w]
        ids.append(enc["input_ids"][w])
        ctx_range.append((c0, c1))
        offsets.append([tuple(o) for o in off])
        example.append(sample)
        if train:
            a_start = answers[sample]["answer_start"][0]
            a_end = a_start + len(answers[sample]["text"][0])
            if off[c0][0] <= a_start and off[c1][1] >= a_end:
                s = c0
                while s <= c1 and off[s][1] <= a_start:
                    s += 1
                e = c1
                while e >= c0 and off[e][0] >= a_end:
                    e -= 1
                starts.append(s), ends.append(e)
            else:
                starts.append(0), ends.append(0)
    out = dict(input=_pack(ids), ctx_range=torch.tensor(ctx_range), example=torch.tensor(example))
    if train:
        out.update(start=torch.tensor(starts), end=torch.tensor(ends))
    else:
        out.update(offsets=offsets, contexts=contexts, answers=[list(a["text"]) for a in answers])
    return out


def load_task(name: str, tokenizer, max_length: int, cache_dir: str | Path, eval_cfg: dict | None = None) -> dict:
    """Tokenized task, cached on disk: {"train": …, "<test name>": …} (format depends on the kind)."""
    spec, cfg = TASKS[name], eval_cfg or {}
    stride, max_query = cfg.get("squad_doc_stride", 32), cfg.get("squad_max_query", 48)
    tag = f"_s{stride}_q{max_query}" if spec["kind"] == "span" else ""
    cache = Path(cache_dir) / f"{name}_len{max_length}{tag}_v2.pt"     # v2: test sets keyed by result name
    if cache.exists():
        return torch.load(cache, weights_only=False)
    out = {}
    for part, split in [("train", spec["train"]), *spec["tests"].items()]:
        d = _load_split(spec, split)
        if spec["kind"] in ("single", "pair", "regression"):
            d = d.filter(lambda x: x["label"] is not None and x["label"] >= 0)
            out[part] = _prep_sentences(spec, d, tokenizer, max_length)
        elif spec["kind"] == "token":
            out[part] = _prep_tokens(spec, d, tokenizer, max_length)
        else:
            out[part] = _prep_squad(spec, d, tokenizer, max_length, stride, max_query, train=part == "train")
    cache.parent.mkdir(parents=True, exist_ok=True)
    torch.save(out, cache)
    return out


# ── features ──────────────────────────────────────────────────────────────────

def _batches(packed, batch_size, pad_id=0):
    """Length-sorted padded batches: yields (row indices, input ids, attention mask)."""
    offsets = packed["offsets"]
    lengths = offsets[1:] - offsets[:-1]
    order = torch.argsort(lengths, descending=True)
    for s in range(0, len(order), batch_size):
        idx = order[s:s + batch_size]
        L = int(lengths[idx].max())
        batch = torch.full((len(idx), L), pad_id, dtype=torch.long)
        attn = torch.zeros(len(idx), L, dtype=torch.long)
        for r, i in enumerate(idx.tolist()):
            n = int(lengths[i])
            batch[r, :n] = packed["ids"][offsets[i]:offsets[i] + n]
            attn[r, :n] = 1
        yield idx, batch, attn


def _autocast(device, amp_dtype):
    return torch.autocast(device_type=torch.device(device).type, dtype=amp_dtype, enabled=amp_dtype is not None)


@torch.no_grad()
def extract_features(encoder: BertModel, packed: dict, device, batch_size=1024,
                     amp_dtype=torch.bfloat16) -> torch.Tensor:
    """Mean-pooled last-layer features [N, D] (float32, on device)."""
    n = len(packed["offsets"]) - 1
    feats = torch.empty(n, encoder.config.hidden_size, device=device)
    for idx, batch, attn in _batches(packed, batch_size):
        batch, attn = batch.to(device), attn.to(device)
        with _autocast(device, amp_dtype):
            h = encoder(input_ids=batch, attention_mask=attn).last_hidden_state.float()
        m = attn.unsqueeze(-1).float()
        feats[idx.to(device)] = (h * m).sum(1) / m.sum(1)
    return feats


@torch.no_grad()
def extract_token_features(encoder, entry, device, batch_size=512, amp_dtype=torch.bfloat16):
    """Last-layer states at labelled positions → (features [T, D], labels [T], sentence index [T])."""
    feats, labels, sent = [], [], []
    for idx, batch, attn in _batches(entry["input"], batch_size):
        with _autocast(device, amp_dtype):
            h = encoder(input_ids=batch.to(device), attention_mask=attn.to(device)).last_hidden_state.float()
        for r, i in enumerate(idx.tolist()):
            lab = _unpack(entry["tags"], i).long()
            keep = (lab != -100).nonzero().squeeze(1)
            feats.append(h[r, keep.to(device)])
            labels.append(lab[keep])
            sent.append(torch.full((len(keep),), i, dtype=torch.long))
    sent = torch.cat(sent)
    order = torch.argsort(sent, stable=True)        # batches are length-sorted: regroup tokens by sentence
    return torch.cat(feats)[order.to(device)], torch.cat(labels)[order].to(device), sent[order]


def task_features(encoder, data: dict, spec: dict, device, batch_size) -> torch.Tensor:
    cols = [extract_features(encoder, data[c], device, batch_size) for c in spec["text"]]
    if len(cols) == 1:
        return cols[0]
    u, v = cols
    return torch.cat([u, v, (u - v).abs(), u * v], dim=-1)


# ── heads ─────────────────────────────────────────────────────────────────────

def make_head(in_dim: int, num_labels: int, kind: str) -> nn.Module:
    if kind == "linear":
        return nn.Linear(in_dim, num_labels)
    if kind == "mlp":
        return nn.Sequential(nn.Linear(in_dim, 512), nn.GELU(), nn.Dropout(0.1), nn.Linear(512, num_labels))
    raise ValueError(f"unknown head {kind!r}")


def _fit(model, Xtr, ytr, loss_fn, epochs, batch_size, lr, weight_decay, seed):
    torch.manual_seed(seed)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)
    steps = epochs * math.ceil(len(Xtr) / batch_size)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(steps, 1))
    for _ in range(epochs):
        model.train()
        perm = torch.randperm(len(Xtr), device=Xtr.device)
        for s in range(0, len(Xtr), batch_size):
            idx = perm[s:s + batch_size]
            loss = loss_fn(model(Xtr[idx]), ytr[idx])
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
            sched.step()
    model.eval()
    return model


def train_head(Xtr, ytr, Xtests: dict, num_labels, head="linear", epochs=5, batch_size=256,
               lr=1e-3, weight_decay=1e-4, seed=0, regression=False):
    """Standardize with train statistics, fit a head; returns (train predictions, {name: test predictions})."""
    mu, sd = Xtr.mean(0), Xtr.std(0) + 1e-6
    Xtr = (Xtr - mu) / sd
    ytr = ytr.to(Xtr.device)
    if regression:
        y_mu, y_sd = ytr.mean(), ytr.std() + 1e-6
        model = make_head(Xtr.shape[1], 1, head).to(Xtr.device)
        _fit(model, Xtr, (ytr - y_mu) / y_sd, lambda o, y: F.mse_loss(o.squeeze(-1), y),
             epochs, batch_size, lr, weight_decay, seed)
        pred = lambda X: (model(X).squeeze(-1) * y_sd + y_mu).cpu()
    else:
        model = make_head(Xtr.shape[1], num_labels, head).to(Xtr.device)
        _fit(model, Xtr, ytr, F.cross_entropy, epochs, batch_size, lr, weight_decay, seed)
        pred = lambda X: model(X).argmax(-1).cpu()
    with torch.no_grad():
        return pred(Xtr), {k: pred((X - mu) / sd) for k, X in Xtests.items()}


# ── metrics, from per-unit outcomes (so that paired bootstraps can resample units) ─

def _rank(a: np.ndarray) -> np.ndarray:
    order = np.argsort(a, kind="mergesort")
    ranks = np.empty(len(a))
    ranks[order] = np.arange(len(a))
    sa = a[order]
    _, start, count = np.unique(sa, return_index=True, return_counts=True)
    for s, c in zip(start, count):
        if c > 1:
            ranks[order[s:s + c]] = s + (c - 1) / 2
    return ranks


def spearman(x, y) -> float:
    rx, ry = _rank(np.asarray(x, float)), _rank(np.asarray(y, float))
    if rx.std() == 0 or ry.std() == 0:
        return 0.0
    return float(np.corrcoef(rx, ry)[0, 1])


def unit_score(units: dict, idx=None) -> float:
    """Primary metric of a test set from its per-unit outcomes (optionally on a resample `idx`)."""
    u = {k: (v if idx is None else v[idx]) for k, v in units.items() if k != "metric"}
    m = units["metric"]
    if m == "accuracy":
        return float(u["correct"].sum() / max(u["total"].sum(), 1)) if "total" in u else float((u["pred"] == u["label"]).mean())
    if m == "f1":
        p, y = u["pred"], u["label"]
        tp, fp, fn = ((p == 1) & (y == 1)).sum(), ((p == 1) & (y == 0)).sum(), ((p == 0) & (y == 1)).sum()
        return float(2 * tp / max(2 * tp + fp + fn, 1))
    if m == "mcc":
        p, y = u["pred"], u["label"]
        tp, tn = float(((p == 1) & (y == 1)).sum()), float(((p == 0) & (y == 0)).sum())
        fp, fn = float(((p == 1) & (y == 0)).sum()), float(((p == 0) & (y == 1)).sum())
        den = math.sqrt((tp + fp) * (tp + fn) * (tn + fp) * (tn + fn))
        return (tp * tn - fp * fn) / den if den else 0.0
    if m == "spearman":
        return spearman(u["pred"], u["label"])
    if m == "entity_f1":
        tp, fp, fn = u["tp"].sum(), u["fp"].sum(), u["fn"].sum()
        return float(2 * tp / max(2 * tp + fp + fn, 1))
    if m == "squad_f1":
        return float(u["f1"].mean())
    if m == "squad_em":
        return float(u["em"].mean())
    raise ValueError(m)


def _entities(tags: list[str]) -> set:
    """(type, start, end) spans from BIO tags; an I- without a matching B- opens a new entity (conlleval)."""
    spans, cur = set(), None
    for i, t in enumerate(tags + ["O"]):
        if t == "O" or t.startswith("B-") or (t.startswith("I-") and (cur is None or cur[0] != t[2:])):
            if cur is not None:
                spans.add((cur[0], cur[1], i - 1))
            cur = (t[2:], i) if t != "O" else None
    return spans


def _token_units(spec, pred, label, sent, n_sent):
    pred, label, sent = pred.numpy(), label.cpu().numpy(), sent.numpy()
    if spec["metric"] == "accuracy":
        correct = np.bincount(sent, weights=(pred == label), minlength=n_sent)
        total = np.bincount(sent, minlength=n_sent)
        return dict(metric="accuracy", correct=correct, total=total)
    names = spec["tags"]
    tp, fp, fn = np.zeros(n_sent), np.zeros(n_sent), np.zeros(n_sent)
    bounds = np.searchsorted(sent, np.arange(n_sent + 1))           # tokens are grouped by sentence
    for i in range(n_sent):
        a, b = bounds[i], bounds[i + 1]
        g, p = _entities([names[x] for x in label[a:b]]), _entities([names[x] for x in pred[a:b]])
        tp[i], fp[i], fn[i] = len(g & p), len(p - g), len(g - p)
    return dict(metric="entity_f1", tp=tp, fp=fp, fn=fn)


def _normalize_answer(s: str) -> str:
    s = s.lower()
    s = "".join(ch for ch in s if ch not in set(string.punctuation))
    s = re.sub(r"\b(a|an|the)\b", " ", s)
    return " ".join(s.split())


def _squad_f1(pred: str, gold: str) -> float:
    p, g = _normalize_answer(pred).split(), _normalize_answer(gold).split()
    common = collections.Counter(p) & collections.Counter(g)
    same = sum(common.values())
    if same == 0:
        return 0.0
    prec, rec = same / len(p), same / len(g)
    return 2 * prec * rec / (prec + rec)


# ── SQuAD: frozen encoder + linear start/end head, streamed ──────────────────

def _span_logits(encoder, head, batch, attn, device, amp_dtype):
    with torch.no_grad(), _autocast(device, amp_dtype):
        h = encoder(input_ids=batch, attention_mask=attn).last_hidden_state.float()
    h = F.layer_norm(h, h.shape[-1:])                                   # scale-free input to the probe
    return head(h)                                                      # [B, L, 2]


def _span_mask(idx, ctx_range, L, device):
    """Allowed positions: the context tokens of each window, plus [CLS] (index 0 = no answer here)."""
    pos = torch.arange(L, device=device)
    c0, c1 = ctx_range[idx, 0].to(device), ctx_range[idx, 1].to(device)
    allowed = (pos[None] >= c0[:, None]) & (pos[None] <= c1[:, None])
    allowed[:, 0] = True
    return allowed


def run_squad(encoder, data, eval_cfg, device, seed=0, amp_dtype=torch.bfloat16):
    tr, te = data["train"], data["squad"]
    bs, D = eval_cfg.get("squad_batch_size", 256), encoder.config.hidden_size
    torch.manual_seed(seed)
    head = nn.Linear(D, 2).to(device)
    epochs = eval_cfg.get("squad_epochs", 2)
    n_win = len(tr["input"]["offsets"]) - 1
    opt = torch.optim.AdamW(head.parameters(), lr=eval_cfg["lr"], weight_decay=eval_cfg["weight_decay"])
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(epochs * math.ceil(n_win / bs), 1))
    g = torch.Generator().manual_seed(seed)
    for _ in range(epochs):
        order = torch.randperm(n_win, generator=g)
        for s in range(0, n_win, bs):
            idx = order[s:s + bs]
            sub = dict(ids=torch.cat([_unpack(tr["input"], i) for i in idx.tolist()]),
                       offsets=torch.cat([torch.zeros(1, dtype=torch.long),
                                          (tr["input"]["offsets"][idx + 1] - tr["input"]["offsets"][idx]).cumsum(0)]))
            for rows, batch, attn in _batches(sub, len(idx)):
                ridx = idx[rows]
                logits = _span_logits(encoder, head, batch.to(device), attn.to(device), device, amp_dtype)
                allowed = _span_mask(ridx, tr["ctx_range"], batch.shape[1], device)
                logits = logits.masked_fill(~allowed.unsqueeze(-1), -1e4)
                loss = (F.cross_entropy(logits[..., 0], tr["start"][ridx].to(device))
                        + F.cross_entropy(logits[..., 1], tr["end"][ridx].to(device))) / 2
                opt.zero_grad(set_to_none=True)
                loss.backward()
                opt.step()
            sched.step()

    # inference: best valid span (start ≤ end, ≤ 30 tokens, inside the context) over all windows
    best = {}
    with torch.no_grad():
        for idx, batch, attn in _batches(te["input"], bs):
            logits = _span_logits(encoder, head, batch.to(device), attn.to(device), device, amp_dtype).cpu()
            for r, w in enumerate(idx.tolist()):
                c0, c1 = te["ctx_range"][w].tolist()
                st, en = logits[r, c0:c1 + 1, 0], logits[r, c0:c1 + 1, 1]
                score = st[:, None] + en[None, :]
                n = len(st)
                valid = torch.ones(n, n, dtype=torch.bool).triu() & ~torch.ones(n, n, dtype=torch.bool).triu(30)
                score = score.masked_fill(~valid, -1e9)
                k = int(score.argmax())
                i, j = divmod(k, n)
                ex = int(te["example"][w])
                if ex not in best or score[i, j] > best[ex][0]:
                    off = te["offsets"][w]
                    best[ex] = (float(score[i, j]), te["contexts"][ex][off[c0 + i][0]:off[c0 + j][1]])
    n_ex = len(te["answers"])
    em, f1 = np.zeros(n_ex), np.zeros(n_ex)
    for ex in range(n_ex):
        pred = best.get(ex, (0, ""))[1]
        golds = te["answers"][ex]
        em[ex] = max(float(_normalize_answer(pred) == _normalize_answer(g)) for g in golds)
        f1[ex] = max(_squad_f1(pred, g) for g in golds)
    units = dict(metric="squad_f1", f1=f1, em=em)
    return dict(test_score=float(f1.mean()), test_em=float(em.mean()), train_score=float("nan"), chance_score=0.0,
                n_test=float(n_ex)), units


# ── one task ──────────────────────────────────────────────────────────────────

def _majority(y):
    return int(torch.bincount(y.long()).argmax())


def run_task(encoder, tokenizer, name: str, eval_cfg: dict, device, seeds=(0,)) -> list[tuple[dict, dict]]:
    """Features once, a head per seed → [(results {test name: metrics}, units {test name: units}) per seed]."""
    spec = TASKS[name]
    data = load_task(name, tokenizer, eval_cfg["max_length"], eval_cfg["cache_dir"], eval_cfg)
    kw = dict(head=eval_cfg["head"], epochs=eval_cfg["epochs"], batch_size=eval_cfg["batch_size"],
              lr=eval_cfg["lr"], weight_decay=eval_cfg["weight_decay"])
    bsz = eval_cfg["encode_batch_size"]
    out = []
    if spec["kind"] == "span":
        return [(dict(squad=r), dict(squad=u)) for r, u in
                (run_squad(encoder, data, eval_cfg, device, seed=s) for s in seeds)]

    if spec["kind"] == "token":
        Xtr, ytr, _ = extract_token_features(encoder, data["train"], device)
        tests = {t: extract_token_features(encoder, data[t], device) for t in spec["tests"]}
        for s in seeds:
            ptr, pte = train_head(Xtr, ytr, {t: v[0] for t, v in tests.items()}, len(spec["tags"]), seed=s, **kw)
            res, units = {}, {}
            for t, (_, yte, sent) in tests.items():
                units[t] = _token_units(spec, pte[t], yte, sent, data[t]["n"])
                tr_units = _token_units(spec, ptr, ytr, torch.zeros(len(ytr), dtype=torch.long), 1) \
                    if spec["metric"] == "accuracy" else None
                maj = torch.full_like(yte.cpu(), _majority(ytr.cpu()))
                res[t] = dict(test_score=unit_score(units[t]),
                              train_score=unit_score(tr_units) if tr_units else float("nan"),
                              chance_score=unit_score(_token_units(spec, maj, yte, sent, data[t]["n"])),
                              n_test=float(data[t]["n"]))
            out.append((res, units))
        return out

    Xtr = task_features(encoder, data["train"], spec, device, bsz)
    Xte = {t: task_features(encoder, data[t], spec, device, bsz) for t in spec["tests"]}
    ytr = data["train"]["labels"]
    reg = spec["kind"] == "regression"
    for s in seeds:
        ptr, pte = train_head(Xtr, ytr, Xte, spec.get("num_labels", 1), seed=s, regression=reg, **kw)
        res, units = {}, {}
        for t in spec["tests"]:
            yte = data[t]["labels"]
            units[t] = dict(metric=spec["metric"], pred=pte[t].numpy(), label=yte.numpy())
            r = dict(test_score=unit_score(units[t]),
                     train_score=unit_score(dict(metric=spec["metric"], pred=ptr.numpy(), label=ytr.numpy())),
                     n_test=float(len(yte)))
            if reg:
                r["chance_score"] = 0.0
                u, v = (extract_features(encoder, data[t][c], device, bsz) for c in spec["text"])
                r["test_cos_spearman"] = spearman(F.cosine_similarity(u, v).cpu().numpy(), yte.numpy())  # zero-shot
            else:
                maj = np.full(len(yte), _majority(ytr))
                r["chance_score"] = unit_score(dict(metric=spec["metric"], pred=maj, label=yte.numpy()))
                if spec["metric"] != "accuracy":
                    r["test_acc"] = float((pte[t] == yte).float().mean())
            res[t] = r
        out.append((res, units))
    return out


# ── entry points ──────────────────────────────────────────────────────────────

def evaluate_backbone(encoder: BertModel, tokenizer, eval_cfg: dict, device, return_units=False):
    """Frozen-backbone evaluation on every task in eval_cfg['tasks'] → {test name: metrics} (+ units)."""
    was_training = encoder.training
    encoder.eval()
    results, units = {}, {}
    for name in eval_cfg["tasks"]:
        (res, un), = run_task(encoder, tokenizer, name, eval_cfg, device)
        results.update(res)
        units.update(un)
        for t, r in res.items():
            extra = "".join(f"  {k[5:]}={v:.4f}" for k, v in r.items() if k in ("test_acc", "test_em", "test_cos_spearman"))
            print(f"    [downstream] {t:8s} {TASKS[name]['metric']:10s} train={r['train_score']:.4f}  "
                  f"test={r['test_score']:.4f}  chance={r['chance_score']:.4f}{extra}", flush=True)
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    encoder.train(was_training)
    return (results, units) if return_units else results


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
