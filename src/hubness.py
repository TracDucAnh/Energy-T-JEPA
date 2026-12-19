# hubness.py
# ─────────────────────────────────────────────────────────────────────────────
# Hubness of the frozen last layer (docs/ANISOTROPY.md). In high dimension a few points ("hubs") enter the k nearest
# neighbors of many others while many ("antihubs") enter none (Radovanović et al., 2010); it degrades k-NN search and
# retrieval and grows with a shared direction such as the cone of BERT's last layer. Does latent prediction, and the
# energy score in particular, reduce it?
# Two spaces, cosine, k = 10, raw and centered (the mean of the set subtracted):
#   sentences  mean-pooled last layer of 8,000 sentences drawn from the STS12-16 / SICK-R sentences and the
#              20 Newsgroups titles of frozen_uses.load_zeroshot (deduplicated)
#   tokens     last-layer states of 8,000 of the UD EWT positions of clustering.pos_positions
# Measures of the k-occurrence N_k (how many points have a given point among their k nearest neighbors):
#   skew       skewness of N_k (0: no hubness; the standard measure)
#   antihubs   share of points with N_k = 0
#   top1       share of all k-NN slots taken by the 1% of points with the largest N_k (1% without hubness)
# Five random draws of the 8,000 points (--draws), the same for every model: mean ± sd, and paired differences per draw.
# Expected before the run: BERT the most hubness-prone (largest skew, antihubs and top1) in the raw space of both
# sentences and tokens, the latent models lower in all five draws; centering lowers BERT's hubness most. Energy
# T-JEPA at most T-JEPA MSE top-k (its encoder is the most spread in the zero-shot tests); Data2vec, nearly isotropic
# at the last layer, is not predicted. The result goes in the paper only if Energy T-JEPA is below BERT as expected.
#
#   python src/hubness.py --ckpt bert_mlm=<.pt> d2v=<.pt> mse_topk=<.pt> energy_topk_K16b15=<.pt> \
#       --out results/hubness_10M.json                                                             # GPU, minutes
#   → <out>.json and <out>.md
# ─────────────────────────────────────────────────────────────────────────────

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import torch
import yaml
from transformers import BertTokenizerFast

from clustering import NAMES, states
from frozen_uses import STS, embed, load_zeroshot
from pretrain import build_model
from sphere_embeddings import pos_positions

K, N = 10, 8000


def k_occurrence(x, k=K):
    """N_k of every row of x [n, D] under cosine (self excluded)."""
    z = torch.nn.functional.normalize(x, dim=1)
    nk = torch.zeros(len(z), device=z.device)
    for s in range(0, len(z), 2048):
        sim = z[s:s + 2048] @ z.T
        r = torch.arange(len(sim), device=z.device)
        sim[r, r + s] = -2
        nk += torch.bincount(sim.topk(k, dim=1).indices.ravel(), minlength=len(z)).float()
    return nk.cpu().numpy()


def measures(nk, k=K) -> dict:
    sd = nk.std()
    top = np.sort(nk)[::-1][:max(1, len(nk) // 100)]
    return dict(skew=float(((nk - nk.mean()) ** 3).mean() / sd ** 3) if sd > 0 else 0.0,
                antihubs=float((nk == 0).mean()), top1=float(top.sum() / (k * len(nk))))


def space_measures(x, draws) -> dict:
    """{space: {measure: [value per draw]}} for x [pool, D] and draws of row indices."""
    out = {"raw": {}, "centered": {}}
    for idx in draws:
        xs = x[torch.as_tensor(idx, device=x.device)]
        for space, z in (("raw", xs), ("centered", xs - xs.mean(0))):
            for m, v in measures(k_occurrence(z)).items():
                out[space].setdefault(m, []).append(v)
    return out


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--ckpt", nargs="+", required=True, help="<arm>=<checkpoint .pt with model, cfg>")
    p.add_argument("--config", default="configs/default.yaml")
    p.add_argument("--draws", type=int, default=5)
    p.add_argument("--label", default="10M, epoch 30")
    p.add_argument("--out", required=True)
    args = p.parse_args()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    cfg = yaml.safe_load(open(args.config))
    tok = BertTokenizerFast.from_pretrained(cfg["data"]["tokenizer"])
    data = load_zeroshot()
    sents = list(dict.fromkeys([s for n in STS for s in data[n]["s1"] + data[n]["s2"]]
                               + [s for sents, _ in data["clusters"] for s in sents]))
    rows = pos_positions(BertTokenizerFast.from_pretrained("bert-base-uncased"), 2000, 16, 24000)
    rng = np.random.default_rng(0)
    draws = {"sentences": [rng.choice(len(sents), N, replace=False) for _ in range(args.draws)],
             "tokens": [rng.choice(len(rows), min(N, len(rows)), replace=False) for _ in range(args.draws)]}
    res = dict(label=args.label, k=K, n=N, pool=dict(sentences=len(sents), tokens=len(rows)))
    for spec in args.ckpt:
        arm, path = spec.split("=", 1)
        c = torch.load(path, map_location="cpu", weights_only=False)
        model = build_model(c["cfg"], "ema")
        model.load_state_dict(c["model"])
        model.to(device).eval()
        encoder = model.backbone(c["cfg"]["eval"]["encoder"])
        feats = {"sentences": embed(encoder, tok, sents, device, cfg["eval"]["max_length"]),
                 "tokens": states(model, rows, device)["features"]}
        res[arm] = {kind: space_measures(feats[kind], draws[kind]) for kind in feats}
        print(f"[{arm}] " + json.dumps({kd: {sp: {m: round(float(np.mean(v)), 3) for m, v in r.items()}
                                             for sp, r in d.items()} for kd, d in res[arm].items()}), flush=True)
        del model, encoder
        torch.cuda.empty_cache()
    arms = [a for a in NAMES if a in res]
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(res, indent=1))
    lines = [f"# Hubness of the last layer ({args.label}; k = {K}, {N} points, {args.draws} draws)", "",
             "Mean ± sd over the draws. skew: skewness of N_k; antihubs: share with N_k = 0; top1: share of k-NN slots "
             "taken by the top 1% (0.01 without hubness).", ""]
    for kind in ("sentences", "tokens"):
        for space in ("raw", "centered"):
            lines += [f"## {kind}, {space}", "", "| Model | skew | antihubs | top1 |", "|---|---|---|---|"]
            lines += [f"| {NAMES[a]} | " + " | ".join(f"{np.mean(res[a][kind][space][m]):.3f} ± "
                                                      f"{np.std(res[a][kind][space][m]):.3f}"
                                                      for m in ("skew", "antihubs", "top1")) + " |" for a in arms]
            lines.append("")
    for ref in ("bert_mlm", "mse_topk"):
        if "energy_topk_K16b15" not in res or ref not in res:
            continue
        lines += [f"## Energy T-JEPA minus {NAMES[ref]} (per draw: mean [min, max])", ""]
        for kind in ("sentences", "tokens"):
            for space in ("raw", "centered"):
                cells = []
                for m in ("skew", "antihubs", "top1"):
                    d = np.array(res["energy_topk_K16b15"][kind][space][m]) - np.array(res[ref][kind][space][m])
                    cells.append(f"{m} {d.mean():+.3f} [{d.min():+.3f}, {d.max():+.3f}]")
                lines.append(f"- {kind}, {space}: " + "; ".join(cells))
        lines.append("")
    out.with_suffix(".md").write_text("\n".join(lines))
    print("\n".join(lines))


if __name__ == "__main__":
    main()
