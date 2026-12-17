# platonic.py
# ─────────────────────────────────────────────────────────────────────────────
# Do frozen text encoders represent what a sentence describes the way a vision model sees it? The alignment test
# of the Platonic Representation Hypothesis (Huh et al., 2024; used by Balestriero & LeCun, 2026): image–caption
# pairs of WIT (the PRH benchmark, huggingface minhuh/prh, revisions wit_1024 and wit_4096), each caption encoded by
# a text encoder and each image by a frozen vision encoder (DINOv2 ViT-B/14 CLS; CLIP ViT-L/14 vision tower,
# pooled), then
#   mutual k-NN   mean over pairs of |N_text(i) ∩ N_image(i)| / k, k = 10, cosine neighbours excluding i, no map
#                 fitted (chance k / (N − 1)); text: last layer mean-pooled, raw and centered, and the best of the
#                 13 layers (reported apart: a selection over layers)
#   few pairs     WIT-4096: a ridge map from text (last layer, centered, L2-normalized) to image features fitted on
#                 n ∈ {10, 100, 1000} pairs (5 draws) from 3,072 pairs, image→caption retrieval R@1 / R@5 among the
#                 other 1,024
# Text encoders: the encoders evaluated downstream of the 10M checkpoints (finetune.py export: BERT, Data2vec,
# T-JEPA MSE top-k, Energy T-JEPA) and an untrained BERT-base; mean pooling and 128 tokens as downstream.py.
# Each model minus BERT with a paired bootstrap over pairs (95% CI) for mutual k-NN.
# Expected before the first run: low alignment for every model (small, 10M sentences of C4, and masked spans are
# "bad views" in Balestriero & LeCun's theory); the latent models at or above BERT, more on the raw last layer
# (BERT's cone distorts its neighbours) than centered; Energy and MSE top-k on par. Found: Energy T-JEPA on par with
# BERT, the other latent models below it, and Energy above MSE top-k in all 8 settings. Second run (--ks, pairs):
# paired intervals between the latent models and k ∈ {5, 10, 20, 50}; expected: Energy above MSE top-k and Data2vec
# at every k on WIT-4096. Found: Energy > MSE top-k > Data2vec in all 32 settings (2 sets x 2 vision encoders x 4 k x
# raw/centered), paired intervals excluding zero; BERT on par with Energy at k = 10; a ridge map on 1,000 pairs
# retrieves equally for Energy and MSE top-k, more for BERT (paper: appendix app:platonic, Table tab:platonic).
#
#   python src/platonic.py --encoders runs/encoders_10M --out results/platonic_10M                   # GPU, minutes
#   → <out>/platonic.json, <out>/platonic.md
# ─────────────────────────────────────────────────────────────────────────────

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import torch

NAMES = {"random": "Untrained", "bert_mlm": "BERT", "d2v": "Data2vec", "mse_topk": "T-JEPA MSE top-k",
         "energy_topk_K16b15": "Energy T-JEPA"}
VISION = {"dinov2": "facebook/dinov2-base", "clip": "openai/clip-vit-large-patch14"}


def load_wit(revision):
    from datasets import load_dataset
    d = load_dataset("minhuh/prh", revision=revision, split="train")
    text_col = next(c for c in ("text", "caption", "texts") if c in d.column_names)
    texts = [t[0] if isinstance(t, list) else t for t in d[text_col]]
    return d["image"], texts


@torch.no_grad()
def image_features(images, name, device, batch_size=64):
    from transformers import AutoImageProcessor, AutoModel, CLIPVisionModel
    proc = AutoImageProcessor.from_pretrained(VISION[name])
    model = (CLIPVisionModel if name == "clip" else AutoModel).from_pretrained(VISION[name]).to(device).eval()
    out = []
    for s in range(0, len(images), batch_size):
        x = proc(images=[im.convert("RGB") for im in images[s:s + batch_size]], return_tensors="pt").to(device)
        with torch.autocast(device.type, dtype=torch.bfloat16):
            o = model(**x)
        out.append(o.pooler_output.float().cpu())                      # DINOv2: normalized CLS; CLIP: post-LN CLS
    return torch.cat(out)


@torch.no_grad()
def text_features(enc, tok, texts, device, batch_size=128):
    """Mean-pooled states of the 13 layers [13, N, D]."""
    enc.to(device).eval()
    out = []
    for s in range(0, len(texts), batch_size):
        b = tok(texts[s:s + batch_size], truncation=True, max_length=128, padding=True, return_tensors="pt").to(device)
        with torch.autocast(device.type, dtype=torch.bfloat16):
            hs = enc(input_ids=b["input_ids"], attention_mask=b["attention_mask"], output_hidden_states=True).hidden_states
        m = b["attention_mask"].unsqueeze(-1).float()
        out.append(torch.stack([(h.float() * m).sum(1) / m.sum(1) for h in hs]).cpu())
    enc.cpu()
    return torch.cat(out, 1)


def knn_overlap(a, b, k=10) -> np.ndarray:
    """Per-pair |N_a(i) ∩ N_b(i)| / k with cosine neighbours, i excluded."""
    def nn(x):
        x = torch.nn.functional.normalize(x.float(), dim=1)
        s = x @ x.T
        s.fill_diagonal_(-float("inf"))
        return s.topk(k, dim=1).indices
    na, nb = nn(a), nn(b)
    return (na.unsqueeze(2) == nb.unsqueeze(1)).any(2).float().mean(1).numpy()


def retrieval(t, v, n_fit, draws=5, n_test=1024, lam=1.0, seed=0) -> dict:
    """Ridge map text→image on n_fit pairs, image→caption R@1/R@5 on the last n_test pairs (mean over draws)."""
    t = torch.nn.functional.normalize(t - t[:-n_test].mean(0), dim=1).double()
    v = torch.nn.functional.normalize(v - v[:-n_test].mean(0), dim=1).double()
    pool, test = np.arange(len(t) - n_test), np.arange(len(t) - n_test, len(t))
    rng = np.random.default_rng(seed)
    r1, r5 = [], []
    for _ in range(draws):
        i = torch.as_tensor(rng.choice(pool, n_fit, replace=False))
        X, Y = t[i], v[i]
        W = torch.linalg.solve(X.T @ X + lam * torch.eye(X.shape[1], dtype=X.dtype), X.T @ Y)
        sim = v[test] @ torch.nn.functional.normalize(t[test] @ W, dim=1).T          # [image, caption]
        rank = (sim > sim.diagonal().unsqueeze(1)).sum(1)
        r1.append(float((rank < 1).double().mean())), r5.append(float((rank < 5).double().mean()))
    return dict(r1=float(np.mean(r1)), r5=float(np.mean(r5)), r1_sd=float(np.std(r1)))


def boot_diff(a, b, reps=2000, seed=0) -> dict:
    rng = np.random.default_rng(seed)
    d = a - b
    bs = [d[rng.integers(len(d), size=len(d))].mean() for _ in range(reps)]
    return dict(diff=float(d.mean()), lo=float(np.percentile(bs, 2.5)), hi=float(np.percentile(bs, 97.5)))


def main():
    from transformers import BertConfig, BertModel, BertTokenizerFast
    from finetune import load_encoder
    p = argparse.ArgumentParser()
    p.add_argument("--encoders", required=True, help="folder of finetune.py export files <arm>.pt")
    p.add_argument("--out", required=True)
    p.add_argument("--k", type=int, default=10)
    p.add_argument("--ks", type=int, nargs="+", default=[5, 10, 20, 50], help="k of the paired comparisons")
    args = p.parse_args()
    device = torch.device("cuda")
    tok = BertTokenizerFast.from_pretrained("bert-base-uncased")
    encs = {a: Path(args.encoders) / f"{a}.pt" for a in NAMES if (Path(args.encoders) / f"{a}.pt").exists()}
    cfg = load_encoder(next(iter(encs.values()))).config
    torch.manual_seed(0)
    models = {"random": BertModel(BertConfig.from_dict(cfg.to_dict()), add_pooling_layer=False),
              **{a: load_encoder(pth) for a, pth in encs.items()}}
    res = {}
    for rev in ("wit_1024", "wit_4096"):
        images, texts = load_wit(rev)
        vis = {v: image_features(images, v, device) for v in VISION}
        txt = {a: text_features(m, tok, texts, device) for a, m in models.items()}
        r = res[rev] = dict(n=len(texts), chance=args.k / (len(texts) - 1), knn={}, diff={}, retrieval={})
        for v, V in vis.items():
            per = {}
            for a, T in txt.items():
                last = T[-1]
                per[a] = dict(raw=knn_overlap(last, V, args.k), centered=knn_overlap(last - last.mean(0), V, args.k))
                layers = [float(knn_overlap(T[l], V, args.k).mean()) for l in range(T.shape[0])]
                r["knn"][f"{v}/{a}"] = dict(raw=float(per[a]["raw"].mean()), centered=float(per[a]["centered"].mean()),
                                            best_layer=float(max(layers)), best_layer_index=int(np.argmax(layers)),
                                            by_layer=layers)
            for a in per:
                if a != "bert_mlm" and "bert_mlm" in per:
                    r["diff"][f"{v}/{a}"] = {s: boot_diff(per[a][s], per["bert_mlm"][s]) for s in ("raw", "centered")}
            if rev == "wit_4096":
                for a, T in txt.items():
                    r["retrieval"][f"{v}/{a}"] = {str(n): retrieval(T[-1], V, n) for n in (10, 100, 1000)}
        # paired comparisons between models, on the last layer, at several k
        pairs = [("energy_topk_K16b15", "mse_topk"), ("energy_topk_K16b15", "d2v"), ("mse_topk", "d2v"),
                 ("energy_topk_K16b15", "bert_mlm"), ("mse_topk", "bert_mlm"), ("d2v", "bert_mlm")]
        r["paired"], r["by_k"] = {}, {}
        for v, V in vis.items():
            for k in args.ks:
                ov = {a: {s: knn_overlap(x, V, k) for s, x in (("raw", T[-1]), ("centered", T[-1] - T[-1].mean(0)))}
                      for a, T in txt.items()}
                r["by_k"][f"{v}/k{k}"] = {a: {s: float(o[s].mean()) for s in o} for a, o in ov.items()}
                for a, b in pairs:
                    if a in ov and b in ov:
                        r["paired"][f"{v}/k{k}/{a}-{b}"] = {s: boot_diff(ov[a][s], ov[b][s]) for s in ("raw", "centered")}
        print(f"[{rev}] done", flush=True)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    (out / "platonic.json").write_text(json.dumps(res, indent=1))
    lines = ["# Alignment of frozen text encoders with vision encoders (PRH benchmark, WIT)", ""]
    for rev, r in res.items():
        lines += [f"## {rev} ({r['n']} pairs, chance {r['chance']:.4f}), mutual {args.k}-NN", "",
                  "| Vision | Model | last layer | centered | best layer (index) | − BERT raw (95% CI) | − BERT centered |",
                  "|---|---|---|---|---|---|---|"]
        for key, m in r["knn"].items():
            v, a = key.split("/")
            d = r["diff"].get(key)
            cell = lambda s: f"{d[s]['diff']:+.4f} [{d[s]['lo']:+.4f}, {d[s]['hi']:+.4f}]" if d else "–"
            lines.append(f"| {v} | {NAMES[a]} | {m['raw']:.4f} | {m['centered']:.4f} | {m['best_layer']:.4f} "
                         f"({m['best_layer_index']}) | {cell('raw')} | {cell('centered')} |")
        if r["retrieval"]:
            lines += ["", "Few pairs (ridge map text→image, image→caption among 1,024; R@1 / R@5, mean of 5 draws):", "",
                      "| Vision | Model | n = 10 | n = 100 | n = 1000 |", "|---|---|---|---|---|"]
            for key, m in r["retrieval"].items():
                v, a = key.split("/")
                lines.append(f"| {v} | {NAMES[a]} | " + " | ".join(f"{m[n]['r1']:.3f} / {m[n]['r5']:.3f}"
                                                                for n in ("10", "100", "1000")) + " |")
        lines += ["", "Paired differences, last layer raw (95% CI):", "", "| Vision | k | pair | raw | centered |",
                  "|---|---|---|---|---|"]
        for key, d in r["paired"].items():
            v, k, pair = key.split("/")
            lines.append(f"| {v} | {k} | {pair} | {d['raw']['diff']:+.4f} [{d['raw']['lo']:+.4f}, {d['raw']['hi']:+.4f}] | "
                         f"{d['centered']['diff']:+.4f} [{d['centered']['lo']:+.4f}, {d['centered']['hi']:+.4f}] |")
        lines.append("")
    (out / "platonic.md").write_text("\n".join(lines))
    print("\n".join(lines))


if __name__ == "__main__":
    main()
