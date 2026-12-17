# finetune.py
# ─────────────────────────────────────────────────────────────────────────────
# Full fine-tuning of the pretrained encoders (the paper evaluates frozen encoders only): every weight of the
# encoder evaluated downstream (cfg eval.encoder; EMA target encoder for the latent models) plus a linear head,
# with one recipe for every model and no search.
#   GLUE dev   cola (MCC), sst2 (acc), mrpc (F1, acc), stsb (Spearman, Pearson), rte (acc): sentence pairs joined
#              as [CLS] a [SEP] b [SEP], head on the [CLS] state; AdamW lr 2e-5, weight decay 0.01, batch 32,
#              3 epochs, linear warmup 10% then linear decay, bf16, gradient clipping 1.0, dropout 0.1
#   SQuAD v1.1 dev F1 / EM: the 128-token windows of downstream.py (stride 32, question ≤ 48 tokens; the backbone
#              has 128 positions), start/end head, lr 3e-5, 2 epochs, otherwise as GLUE; best span over windows
# The final model is scored (no checkpoint selection on dev). Token type ids are all 0, as in pretraining and
# the frozen evaluation. Results per (model, task, seed): <out>/<arm>/<task>_seed<s>.{json,npz} (per-example
# predictions for paired tests); finished runs are skipped, so a stopped job resumes.
# Expected before the run: the frozen-probe lead over BERT shrinks after fine-tuning (every weight adapts), to
# about 0 to 2 GLUE points, and BERT may match or pass the latent models; Energy and MSE top-k on par.
# Found (10M, three seeds): the T-JEPA models match BERT (GLUE-5 average 71.8 to 72.1 against 71.8, SQuAD F1
# 80.3 to 80.8 against 80.4), Data2vec below; paper appendix app:finetune (Table tab:finetune).
#
#   python src/finetune.py export --ckpt bert_mlm=<.pt> d2v=<.pt> mse_topk=<.pt> energy_topk_K16b15=<.pt> \
#       --out_dir runs/encoders_10M                                     # CPU: encoder weights + BERT config only
#   python src/finetune.py run --encoder runs/encoders_10M/bert_mlm.pt --tasks cola sst2 mrpc stsb rte \
#       --seeds 0 1 2 --out_dir results/finetune_10M                    # GPU
#   python src/finetune.py summarize --out_dir results/finetune_10M     # CPU → finetune.md, finetune.json
# ─────────────────────────────────────────────────────────────────────────────

from __future__ import annotations

import argparse
import json
import math
import time
from pathlib import Path

import numpy as np

GLUE_TASKS = ("cola", "sst2", "mrpc", "stsb", "rte")
NAMES = {"bert_mlm": "BERT", "d2v": "Data2vec", "mse_topk": "T-JEPA MSE top-k", "energy_topk_K16b15": "Energy T-JEPA"}
MAIN = {"cola": "mcc", "sst2": "acc", "mrpc": "f1", "stsb": "spearman", "rte": "acc", "squad": "f1"}


# ── export (CPU) ──────────────────────────────────────────────────────────────

def export(args):
    import torch
    from pretrain import build_model
    out = Path(args.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    for spec in args.ckpt:
        arm, path = spec.split("=", 1)
        c = torch.load(path, map_location="cpu", weights_only=False)
        model = build_model(c["cfg"], "ema")
        model.load_state_dict(c["model"])
        enc = model.backbone(c["cfg"]["eval"]["encoder"])
        torch.save(dict(config=enc.config.to_dict(), state={k: v.cpu() for k, v in enc.state_dict().items()},
                        epoch=c["epoch"], step=c["step"]), out / f"{arm}.pt")
        print(f"[{arm}] epoch {c['epoch']}, {sum(v.numel() for v in enc.state_dict().values()) / 1e6:.1f}M", flush=True)


# ── fine-tuning (GPU) ─────────────────────────────────────────────────────────

def load_encoder(path):
    import torch
    from transformers import BertConfig, BertModel
    d = torch.load(path, map_location="cpu", weights_only=False)
    enc = BertModel(BertConfig.from_dict(d["config"]), add_pooling_layer=False)
    state = {k: v for k, v in d["state"].items() if not k.startswith("pooler.")}
    missing, unexpected = enc.load_state_dict(state, strict=False)
    assert not missing and not unexpected, (missing, unexpected)
    return enc


def _pad(seqs, device):
    import torch
    L = max(len(s) for s in seqs)
    ids = torch.zeros(len(seqs), L, dtype=torch.long)
    attn = torch.zeros(len(seqs), L, dtype=torch.long)
    for r, s in enumerate(seqs):
        ids[r, :len(s)] = torch.as_tensor(s)
        attn[r, :len(s)] = 1
    return ids.to(device), attn.to(device)


def fit(model, n, loss_of, epochs, batch_size, lr, seed):
    """AdamW, linear warmup over 10% of the steps then linear decay to 0, bf16 autocast, clipping 1.0."""
    import torch
    steps = epochs * math.ceil(n / batch_size)
    warm = max(1, int(0.1 * steps))
    decay = [p for n_, p in model.named_parameters() if p.ndim > 1 and "LayerNorm" not in n_]
    rest = [p for n_, p in model.named_parameters() if not (p.ndim > 1 and "LayerNorm" not in n_)]
    opt = torch.optim.AdamW([dict(params=decay, weight_decay=0.01), dict(params=rest, weight_decay=0.0)], lr=lr)
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: min((s + 1) / warm, max(0.0, (steps - s) / (steps - warm))))
    g = torch.Generator().manual_seed(seed)
    model.train()
    for _ in range(epochs):
        order = torch.randperm(n, generator=g)
        for s in range(0, n, batch_size):
            with torch.autocast("cuda", dtype=torch.bfloat16):
                loss = loss_of(order[s:s + batch_size])
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            sched.step()
    model.eval()
    return steps


def glue_data(name, tok, max_length=128):
    from downstream import TASKS, _load_split
    spec = TASKS[name]
    out = {}
    for part, split in (("train", spec["train"]), ("dev", next(iter(spec["tests"].values())))):
        d = _load_split(spec, split).filter(lambda x: x["label"] is not None and x["label"] >= 0)
        enc = tok(*[list(d[c]) for c in spec["text"]], truncation=True, max_length=max_length)
        y = np.array(d["label"], dtype=np.float32 if spec["kind"] == "regression" else np.int64)
        out[part] = (enc["input_ids"], y)
    return out, spec


def glue_scores(name, pred, y) -> dict:
    from downstream import spearman
    if name == "stsb":
        return dict(spearman=spearman(pred, y), pearson=float(np.corrcoef(pred, y)[0, 1]))
    acc = float((pred == y).mean())
    tp, fp, fn = [float(((pred == a) & (y == b)).sum()) for a, b in ((1, 1), (1, 0), (0, 1))]
    tn = float(((pred == 0) & (y == 0)).sum())
    f1 = 2 * tp / max(2 * tp + fp + fn, 1)
    mcc = (tp * tn - fp * fn) / max(math.sqrt((tp + fp) * (tp + fn) * (tn + fp) * (tn + fn)), 1e-9)
    return dict(acc=acc, f1=f1, mcc=mcc)


def run_glue(enc_path, name, seed, tok, device, limit=None):
    import torch
    import torch.nn.functional as F
    data, spec = glue_data(name, tok)
    (xtr, ytr), (xdev, ydev) = data["train"], data["dev"]
    if limit:
        xtr, ytr = xtr[:limit], ytr[:limit]
    torch.manual_seed(seed)
    enc = load_encoder(enc_path).to(device)
    reg = spec["kind"] == "regression"
    head = torch.nn.Linear(enc.config.hidden_size, 1 if reg else spec["num_labels"]).to(device)
    drop = torch.nn.Dropout(0.1)
    model = torch.nn.ModuleDict(dict(enc=enc, head=head, drop=drop))           # drop follows train()/eval()
    ytr_t = torch.as_tensor(ytr, device=device)

    def logits(ids, attn):
        return head(drop(enc(input_ids=ids, attention_mask=attn).last_hidden_state[:, 0])).float()

    def loss_of(idx):
        ids, attn = _pad([xtr[i] for i in idx.tolist()], device)
        out = logits(ids, attn)
        return F.mse_loss(out[:, 0], ytr_t[idx]) if reg else F.cross_entropy(out, ytr_t[idx])

    t0 = time.time()
    steps = fit(model, len(xtr), loss_of, 3, 32, 2e-5, seed)
    outs = []
    with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
        for s in range(0, len(xdev), 256):
            outs.append(logits(*_pad(xdev[s:s + 256], device)).cpu())
    out = torch.cat(outs).numpy()
    pred = out[:, 0] if reg else out.argmax(1)
    return dict(glue_scores(name, pred, ydev), steps=steps, n_train=len(xtr), n_dev=len(ydev),
                minutes=(time.time() - t0) / 60), dict(pred=pred, label=ydev)


def run_squad(enc_path, seed, tok, device, cache_dir, limit=None):
    import torch
    import torch.nn.functional as F
    from downstream import _normalize_answer, _span_mask, _squad_f1, _unpack, load_task
    data = load_task("squad", tok, 128, cache_dir, dict(squad_doc_stride=32, squad_max_query=48))
    tr, te = data["train"], data["squad"]
    n_win = len(tr["input"]["offsets"]) - 1
    if limit:
        n_win = min(n_win, limit)
    torch.manual_seed(seed)
    enc = load_encoder(enc_path).to(device)
    head = torch.nn.Linear(enc.config.hidden_size, 2).to(device)
    model = torch.nn.ModuleDict(dict(enc=enc, head=head))

    def logits(ids, attn):
        return head(enc(input_ids=ids, attention_mask=attn).last_hidden_state).float()       # [B, L, 2]

    def loss_of(idx):
        ids, attn = _pad([_unpack(tr["input"], i).tolist() for i in idx.tolist()], device)
        lg = logits(ids, attn)
        allowed = _span_mask(idx, tr["ctx_range"], ids.shape[1], device)
        lg = lg.masked_fill(~allowed.unsqueeze(-1), -1e4)
        return (F.cross_entropy(lg[..., 0], tr["start"][idx].to(device))
                + F.cross_entropy(lg[..., 1], tr["end"][idx].to(device))) / 2

    t0 = time.time()
    steps = fit(model, n_win, loss_of, 2, 32, 3e-5, seed)
    best = {}
    n_te = len(te["input"]["offsets"]) - 1
    with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
        for s in range(0, n_te, 256):
            ws = list(range(s, min(s + 256, n_te)))
            lg = logits(*_pad([_unpack(te["input"], w).tolist() for w in ws], device)).cpu()
            for r, w in enumerate(ws):
                c0, c1 = te["ctx_range"][w].tolist()
                st, en = lg[r, c0:c1 + 1, 0], lg[r, c0:c1 + 1, 1]
                m = len(st)
                score = (st[:, None] + en[None, :]).masked_fill(
                    ~(torch.ones(m, m, dtype=torch.bool).triu() & ~torch.ones(m, m, dtype=torch.bool).triu(30)), -1e9)
                i, j = divmod(int(score.argmax()), m)
                ex = int(te["example"][w])
                if ex not in best or score[i, j] > best[ex][0]:
                    off = te["offsets"][w]
                    best[ex] = (float(score[i, j]), te["contexts"][ex][off[c0 + i][0]:off[c0 + j][1]])
    n_ex = len(te["answers"])
    em, f1 = np.zeros(n_ex), np.zeros(n_ex)
    for ex in range(n_ex):
        pred, golds = best.get(ex, (0, ""))[1], te["answers"][ex]
        em[ex] = max(float(_normalize_answer(pred) == _normalize_answer(g)) for g in golds)
        f1[ex] = max(_squad_f1(pred, g) for g in golds)
    return dict(f1=float(f1.mean()), em=float(em.mean()), steps=steps, n_train=n_win, n_dev=n_ex,
                minutes=(time.time() - t0) / 60), dict(f1=f1, em=em)


def run(args):
    import torch
    from transformers import BertTokenizerFast
    device = torch.device("cuda")
    tok = BertTokenizerFast.from_pretrained("bert-base-uncased")
    arm = Path(args.encoder).stem
    out = Path(args.out_dir) / arm
    out.mkdir(parents=True, exist_ok=True)
    for task in args.tasks:
        for seed in (args.squad_seeds if task == "squad" else args.seeds):
            stem = out / f"{task}_seed{seed}"
            if stem.with_suffix(".json").exists():
                continue
            if task == "squad":
                res, units = run_squad(args.encoder, seed, tok, device, args.cache_dir, args.limit)
            else:
                res, units = run_glue(args.encoder, task, seed, tok, device, args.limit)
            np.savez(stem.with_suffix(".npz"), **units)
            stem.with_suffix(".json").write_text(json.dumps(dict(arm=arm, task=task, seed=seed, **res), indent=1))
            print(f"[{arm}] {task} seed {seed}: " + json.dumps({k: round(v, 4) for k, v in res.items()}), flush=True)
            torch.cuda.empty_cache()


# ── summarize (CPU) ───────────────────────────────────────────────────────────

def summarize(args):
    out = Path(args.out_dir)
    rows = [json.loads(p.read_text()) for p in sorted(out.glob("*/*.json"))]
    tab = {}
    for r in rows:
        tab.setdefault((r["arm"], r["task"]), []).append(r[MAIN[r["task"]]] * 100)
    tasks = [t for t in (*GLUE_TASKS, "squad") if any(k[1] == t for k in tab)]
    arms = [a for a in NAMES if any(k[0] == a for k in tab)]
    lines = ["# Fine-tuning (dev; mean ± sd over seeds, ×100)", "",
             "| Model | " + " | ".join(f"{t} ({MAIN[t]})" for t in tasks) + " | GLUE avg (5) |",
             "|---|" + "---|" * (len(tasks) + 1)]
    summary = {}
    for a in arms:
        cells, glue = [], []
        for t in tasks:
            v = np.array(tab.get((a, t), []))
            summary[f"{a}/{t}"] = dict(mean=float(v.mean()) if len(v) else None, sd=float(v.std()) if len(v) else None, n=len(v))
            cells.append(f"{v.mean():.1f} ± {v.std():.1f} (n={len(v)})" if len(v) else "–")
            if t in GLUE_TASKS and len(v):
                glue.append(v.mean())
        lines.append(f"| {NAMES[a]} | " + " | ".join(cells) + f" | {np.mean(glue):.1f} |" if len(glue) == len(GLUE_TASKS)
                     else f"| {NAMES[a]} | " + " | ".join(cells) + " | – |")
    (out / "finetune.json").write_text(json.dumps(summary, indent=1))
    (out / "finetune.md").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))


def main():
    p = argparse.ArgumentParser()
    sub = p.add_subparsers(dest="cmd", required=True)
    e = sub.add_parser("export")
    e.add_argument("--ckpt", nargs="+", required=True)
    e.add_argument("--out_dir", required=True)
    r = sub.add_parser("run")
    r.add_argument("--encoder", required=True, help="<arm>.pt from export")
    r.add_argument("--tasks", nargs="+", default=[*GLUE_TASKS, "squad"])
    r.add_argument("--seeds", nargs="+", type=int, default=[0, 1, 2])
    r.add_argument("--squad_seeds", nargs="+", type=int, default=[0, 1, 2])
    r.add_argument("--cache_dir", default="data/downstream_cache")
    r.add_argument("--limit", type=int, default=None, help="train examples (smoke test)")
    r.add_argument("--out_dir", required=True)
    s = sub.add_parser("summarize")
    s.add_argument("--out_dir", required=True)
    args = p.parse_args()
    {"export": export, "run": run, "summarize": summarize}[args.cmd](args)


if __name__ == "__main__":
    main()
