# clustering.py
# ─────────────────────────────────────────────────────────────────────────────
# Unsupervised clustering by part of speech, in the full dimension: do the token states of Energy T-JEPA fall
# into part-of-speech clusters more cleanly than those of T-JEPA MSE top-k? The sphere table of the paper finds
# so in a 2-D discriminant plane (nearest group centroid 88% against 68% for the targets, 1M after 10 epochs);
# this checks it without the projection and at 10M.
# Positions: words of one word piece in UD English EWT (train, gold UPOS), sampled as sphere_embeddings.py
# (at most --per_pos per tag and --per_type per word piece); the sentence is not masked. Spaces:
#   features   last layer of the encoder evaluated downstream (cfg eval.encoder)
#   targets    the model's loss-space targets (encode_targets; not BERT), the space of the sphere table
# each L2-normalized, raw and after subtracting the mean state (centered; removes the shared direction that
# anisotropy measures). Metrics against the gold labels, for the 17 UPOS tags and the 4 groups of the paper
# (INTJ, SYM, X left out of the groups):
#   NMI, ARI   k-means (k = number of labels, k-means++, --seeds runs): mean ± sd over the runs
#   silhouette cosine silhouette of the gold labels (--sil positions)
#   centroid   accuracy of the nearest gold-label centroid (in sample, as the sphere table)
# Expected before the run: Energy above MSE top-k on the targets at 1M (the sphere table), with a smaller gap in
# the full dimension; at 10M a small gap or none (Table 2: the two keep the completions equally apart; POS probe
# 95.8 against 94.9). Found: the 1M runs of 10 epochs keep the full gap (88.0% against 69.1%), the 1M runs of 50
# epochs and the 10M runs tie; BERT's last layer clusters the tags far less at 10M (paper: anisotropy appendix,
# Table tab:aniso-pos; the caveat on the sphere table in further_analysis).
#
#   python src/clustering.py --ckpt energy_topk_K16b15=<.pt> mse_topk=<.pt> d2v=<.pt> bert_mlm=<.pt> \
#       --out results/clustering_10M.json                                                         # GPU, minutes
#   → <out>.json (metrics) and <out>.md
# ─────────────────────────────────────────────────────────────────────────────

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import torch
from transformers import BertTokenizerFast

from centroid import _pad
from downstream import UPOS
from pretrain import build_model
from sphere_embeddings import pos_positions

GROUPS = {"nouns": ["NOUN", "PROPN", "NUM", "ADJ"], "verbs": ["VERB", "AUX"],
          "function words": ["ADP", "ADV", "CCONJ", "SCONJ", "PART", "PUNCT"], "pronouns, determiners": ["PRON", "DET"]}
NAMES = {"energy_topk_K16b15": "Energy T-JEPA", "mse_topk": "T-JEPA MSE top-k", "d2v": "Data2vec", "bert_mlm": "BERT"}


@torch.no_grad()
def states(model, rows, device, batch_size=256) -> dict:
    """features [N, D] and (if the model has targets) targets [N, D] at the given positions."""
    enc = model.backbone("target")
    out = {"features": [], "targets": []}
    for s in range(0, len(rows), batch_size):
        chunk = rows[s:s + batch_size]
        ids, attn = _pad([r[0] for r in chunk])
        ids, attn = ids.to(device), attn.to(device)
        j = torch.tensor([r[1] for r in chunk], device=device)
        ar = torch.arange(len(chunk), device=device)
        with torch.autocast(device_type=device.type, dtype=torch.bfloat16):
            out["features"].append(enc(input_ids=ids, attention_mask=attn).last_hidden_state.float()[ar, j])
            if hasattr(model, "encode_targets"):
                out["targets"].append(model.encode_targets(ids, attn).float()[ar, j])
    return {k: torch.cat(v) for k, v in out.items() if v}


def kmeans(x, k, seed, iters=100):
    g = torch.Generator(device=x.device).manual_seed(seed)
    c = x[torch.randint(len(x), (1,), generator=g, device=x.device)]
    for _ in range(k - 1):                                                    # k-means++
        d = torch.cdist(x, c).min(1).values.pow(2)
        c = torch.cat([c, x[torch.multinomial(d / d.sum(), 1, generator=g)]])
    for _ in range(iters):
        a = torch.cdist(x, c).argmin(1)
        n = torch.bincount(a, minlength=k)
        new = torch.zeros_like(c).index_add_(0, a, x) / n.clamp(min=1).unsqueeze(1)
        new[n == 0] = c[n == 0]
        if torch.allclose(new, c):
            break
        c = new
    return torch.cdist(x, c).argmin(1).cpu().numpy()


def nmi_ari(a, b) -> tuple[float, float]:
    """Normalized mutual information (arithmetic mean of the entropies) and adjusted Rand index."""
    _, a = np.unique(a, return_inverse=True)
    _, b = np.unique(b, return_inverse=True)
    t = np.zeros((a.max() + 1, b.max() + 1))
    np.add.at(t, (a, b), 1)
    n = t.sum()
    pa, pb, pab = t.sum(1) / n, t.sum(0) / n, t / n
    h = lambda p: -(p[p > 0] * np.log(p[p > 0])).sum()
    nz = pab > 0
    mi = (pab[nz] * np.log(pab[nz] / np.outer(pa, pb)[nz])).sum()
    c2 = lambda x: (x * (x - 1) / 2).sum()
    sab, sa, sb = c2(t), c2(t.sum(1)), c2(t.sum(0))
    exp = sa * sb / (n * (n - 1) / 2)
    return float(2 * mi / (h(pa) + h(pb))), float((sab - exp) / ((sa + sb) / 2 - exp))


def silhouette(x, y, n, seed=0) -> float:
    """Mean cosine silhouette of the labels y on a random subset of n points (x L2-normalized)."""
    i = np.random.default_rng(seed).permutation(len(y))[:n]
    x, y = x[torch.as_tensor(i, device=x.device)], torch.as_tensor(y[i], device=x.device)
    d = 1 - x @ x.T
    labs = y.unique()
    mean = torch.stack([d[:, y == l].mean(1) for l in labs], 1)                    # [n, L]
    own = (labs.unsqueeze(0) == y.unsqueeze(1))
    cnt = torch.stack([(y == l).sum() for l in labs]).float()
    a = (mean * own).sum(1) * cnt[own.float().argmax(1)] / (cnt[own.float().argmax(1)] - 1).clamp(min=1)
    b = mean.masked_fill(own, float("inf")).min(1).values
    return float(((b - a) / torch.maximum(a, b)).mean())


def centroid_acc(x, y) -> float:
    labs = np.unique(y)
    c = torch.stack([x[torch.as_tensor(y == l, device=x.device)].mean(0) for l in labs])
    pred = labs[(x @ torch.nn.functional.normalize(c, dim=1).T).argmax(1).cpu().numpy()]
    return float((pred == y).mean())


def evaluate(x, labels, seeds, n_sil) -> dict:
    res = {}
    for space, z in (("raw", x), ("centered", x - x.mean(0))):
        z = torch.nn.functional.normalize(z, dim=1)
        for name, y in labels.items():
            keep = y >= 0
            zz, yy = z[torch.as_tensor(keep, device=z.device)], y[keep]
            runs = [nmi_ari(kmeans(zz, len(np.unique(yy)), s), yy) for s in range(seeds)]
            nmi, ari = np.array(runs).T
            res[f"{space}/{name}"] = dict(nmi=float(nmi.mean()), nmi_sd=float(nmi.std()), ari=float(ari.mean()),
                                          ari_sd=float(ari.std()), silhouette=silhouette(zz, yy, n_sil),
                                          centroid=centroid_acc(zz, yy))
    return res


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--ckpt", nargs="+", required=True, help="<arm>=<checkpoint .pt with model, cfg>")
    p.add_argument("--per_pos", type=int, default=2000)
    p.add_argument("--per_type", type=int, default=16)
    p.add_argument("--max_positions", type=int, default=24000)
    p.add_argument("--seeds", type=int, default=5)
    p.add_argument("--sil", type=int, default=8000)
    p.add_argument("--label", default="10M, epoch 30")
    p.add_argument("--out", required=True)
    args = p.parse_args()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    tok = BertTokenizerFast.from_pretrained("bert-base-uncased")
    rows = pos_positions(tok, args.per_pos, args.per_type, args.max_positions)
    upos = np.array([r[2] for r in rows])
    gid = {UPOS.index(t): g for g, tags in enumerate(GROUPS.values()) for t in tags}
    labels = {"upos": upos, "groups": np.array([gid.get(t, -1) for t in upos])}
    res = dict(positions=len(rows), label=args.label)
    for spec in args.ckpt:
        arm, path = spec.split("=", 1)
        c = torch.load(path, map_location="cpu", weights_only=False)
        model = build_model(c["cfg"], "ema")
        model.load_state_dict(c["model"])
        model.to(device).eval()
        res[arm] = {space: evaluate(x, labels, args.seeds, args.sil) for space, x in states(model, rows, device).items()}
        res[arm]["epoch"] = c.get("epoch")
        print(f"[{arm}] epoch {c.get('epoch')}", flush=True)
        del model
        torch.cuda.empty_cache()
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(res, indent=1))
    arms = [a for a in NAMES if a in res]
    lines = [f"# Part-of-speech clustering ({args.label}, {len(rows)} UD EWT positions)", "",
             "k-means NMI and ARI (mean ± sd over k-means seeds), cosine silhouette of the gold labels, nearest gold "
             "centroid accuracy; L2-normalized, raw and centered.", ""]
    for space in ("targets", "features"):
        for key in ("raw/groups", "centered/groups", "raw/upos", "centered/upos"):
            rows_ = [(a, res[a][space][key]) for a in arms if space in res[a]]
            if not rows_:
                continue
            lines += [f"## {space}, {key}", "", "| Model | NMI | ARI | silhouette | centroid |", "|---|---|---|---|---|"]
            lines += [f"| {NAMES[a]} | {v['nmi']:.3f} ± {v['nmi_sd']:.3f} | {v['ari']:.3f} ± {v['ari_sd']:.3f} | "
                      f"{v['silhouette']:.3f} | {v['centroid']:.3f} |" for a, v in rows_]
            lines.append("")
    out.with_suffix(".md").write_text("\n".join(lines))
    print("\n".join(lines))


if __name__ == "__main__":
    main()
