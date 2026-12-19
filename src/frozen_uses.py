# frozen_uses.py
# ─────────────────────────────────────────────────────────────────────────────
# Frozen encoders as they are used without fine-tuning (docs/ANISOTROPY.md): do the latent models keep an advantage
# over BERT beyond the linear probes of the main table?
#   zeroshot   sentence embeddings with no training at all (mean-pooled last layer, cosine), MTEB-style:
#              STS12-16 and SICK-R (Spearman), 20 Newsgroups title clustering (k-means NMI, k = number of
#              topics, mean over the 10 sets and 3 k-means seeds), SprintDuplicateQuestions (average precision of
#              the cosine). Raw, and centered (the mean embedding of the dataset's own sentences subtracted).
#   fewshot    linear probes trained on n ∈ {100, 1000} labeled examples (10 draws, the same for every model) of
#              SST-2 and QNLI, scored on the dev sets as in the main table.
# Three evaluation seeds (--seeds) on the same checkpoints: the k-means initializations, the few-shot pool, draws and
# head initializations change; the STS and duplicate cosines are deterministic, so they do not.
# Paired bootstrap (2,000 resamples) of each latent model minus BERT, and of Energy T-JEPA minus T-JEPA MSE top-k:
# over pairs for STS and duplicates (average of the datasets for STS), over the 10 topic sets for clustering (NMI
# averaged over the seeds), over the draws of every seed for the few-shot probes.
# Expected before the run:
#   zeroshot, raw: Energy T-JEPA and T-JEPA MSE top-k above BERT on the STS average (by about 10 points or more,
#     as zero-shot STS-B: 59.6 against 30.4), on clustering NMI and on duplicate AP, CIs excluding zero;
#     centered: the gap shrinks and BERT may tie or lead (as on STS-B: 61.7 against 55.0).
#   fewshot: at n = 1000, Energy T-JEPA above BERT on QNLI (full data: 73.5 against 70.6) and at least equal on
#     SST-2 (82.5 against 81.7); at n = 100, differences within the spread of the draws.
# A result goes in the paper only if it comes out as expected and favours the latent models over BERT.
#
#   python src/frozen_uses.py --ckpt bert_mlm=<.pt> d2v=<.pt> mse_topk=<.pt> energy_topk_K16b15=<.pt> \
#       --cache_dir data/downstream_cache --out results/frozen_uses_10M.json                      # GPU, minutes
#   → <out>.json and <out>.md
# ─────────────────────────────────────────────────────────────────────────────

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

import numpy as np
import torch
import yaml
from datasets import load_dataset
from transformers import BertTokenizerFast

from anisotropy import spearman
from clustering import NAMES, kmeans, nmi_ari
from downstream import TASKS, _pack, extract_features, load_task, task_features, train_head
from pretrain import build_model

BERT = "bert_mlm"
STS = {"STS12": "mteb/sts12-sts", "STS13": "mteb/sts13-sts", "STS14": "mteb/sts14-sts", "STS15": "mteb/sts15-sts",
       "STS16": "mteb/sts16-sts", "SICK-R": "mteb/sickr-sts"}
CLUSTER = "mteb/twentynewsgroups-clustering"
DUPLICATES = "mteb/sprintduplicatequestions-pairclassification"
FEWSHOT = {"sst2": "sst2", "qnli": "qnli"}          # task → result name in the main table
SIZES, DRAWS, POOL, BOOT = (100, 1000), 10, 20000, 2000


def flat(d, col):
    """Columns stored either one item per row or as lists in a few rows (older MTEB format)."""
    v = d[col]
    return [x for row in v for x in row] if len(v) and isinstance(v[0], list) else list(v)


def embed(encoder, tok, texts, device, max_length):
    feats = extract_features(encoder, _pack(tok(texts, truncation=True, max_length=max_length)["input_ids"]), device)
    return feats.float()


def cos_pairs(u, v, center):
    if center is not None:
        u, v = u - center, v - center
    return torch.nn.functional.cosine_similarity(u, v).cpu().numpy()


def average_precision(score, label):
    order = np.argsort(-score)
    y = np.asarray(label)[order]
    hits = np.cumsum(y)
    return float((hits[y == 1] / (np.flatnonzero(y == 1) + 1)).mean())


def load_zeroshot():
    data = {}
    for name, path in STS.items():
        d = load_dataset(path, split="test")
        data[name] = dict(s1=flat(d, "sentence1"), s2=flat(d, "sentence2"), y=np.array(flat(d, "score"), float))
    d = load_dataset(CLUSTER, split="test")
    if isinstance(d[0]["sentences"], list):                       # one topic set per row
        data["clusters"] = [(list(r["sentences"]), list(r["labels"])) for r in d]
    else:                                                         # flattened: one set
        data["clusters"] = [(list(d["sentences"]), list(d["labels"]))]
    d = load_dataset(DUPLICATES, split="test")
    lab = "labels" if "labels" in d.column_names else "label"
    c1, c2 = ("sentence1", "sentence2") if "sentence1" in d.column_names else ("sent1", "sent2")
    data["dup"] = dict(s1=flat(d, c1), s2=flat(d, c2), y=np.array(flat(d, lab), int))
    return data


def zeroshot(encoder, tok, data, device, max_length, seeds):
    """Per-item scores for the bootstrap: STS/duplicate cosines (raw, centered), clustering NMI [seed, set]."""
    out = {}
    for name in list(STS) + ["dup"]:
        u, v = embed(encoder, tok, data[name]["s1"], device, max_length), embed(encoder, tok, data[name]["s2"], device, max_length)
        center = torch.cat([u, v]).mean(0)
        out[name] = dict(raw=cos_pairs(u, v, None), centered=cos_pairs(u, v, center))
    nmi = {"raw": [], "centered": []}
    for sents, labels in data["clusters"]:
        x = embed(encoder, tok, sents, device, max_length)
        y = np.unique(labels, return_inverse=True)[1]
        for space, z in (("raw", x), ("centered", x - x.mean(0))):
            z = torch.nn.functional.normalize(z, dim=1)
            nmi[space].append([np.mean([nmi_ari(kmeans(z, int(y.max()) + 1, 3 * e + s), y)[0] for s in range(3)])
                               for e in seeds])
    out["clusters"] = {k: np.array(v).T for k, v in nmi.items()}                 # [seed, set]
    return out


def zeroshot_scores(z, data, idx=None):
    """{space: {metric: value}}; idx: {dataset: resampled item indices} (None: all items)."""
    res = {}
    for space in ("raw", "centered"):
        r = {}
        for name in STS:
            i = slice(None) if idx is None else idx[name]
            r[name] = 100 * spearman(z[name][space][i], data[name]["y"][i])
        r["STS avg"] = float(np.mean([r[n] for n in STS]))
        i = slice(None) if idx is None else idx["dup"]
        r["Duplicates AP"] = 100 * average_precision(z["dup"][space][i], data["dup"]["y"][i])
        i = slice(None) if idx is None else idx["clusters"]
        r["Clustering NMI"] = 100 * float(z["clusters"][space][:, i].mean())
        res[space] = r
    return res


def fewshot(encoder, tok, cfg, cache_dir, device, seeds):
    """{task: {n: [[dev score per draw] per seed]}}; the pool and the draws are seeded, so every model sees the same
    examples."""
    out = {}
    for task in FEWSHOT:
        out[task] = {n: [] for n in SIZES}
        for e in seeds:
            for n, scores in fewshot_seed(encoder, tok, cfg, cache_dir, device, task, e).items():
                out[task][n].append(scores)
    return out


def fewshot_seed(encoder, tok, cfg, cache_dir, device, task, seed):
    """{n: [dev score per draw]} for one evaluation seed (seed 0: the pool and draws of the first run)."""
    result, spec = FEWSHOT[task], TASKS[task]
    data = load_task(task, tok, cfg["eval"]["max_length"], cache_dir, cfg["eval"])
    n_train = len(data["train"]["labels"])
    pool = np.sort(np.random.default_rng(seed).choice(n_train, min(POOL, n_train), replace=False))
    train = data["train"]
    sub = {c: _pack([train[c]["ids"][train[c]["offsets"][i]:train[c]["offsets"][i + 1]].tolist() for i in pool])
           for c in spec["text"]}
    Xpool = task_features(encoder, sub, spec, device, 1024)
    ypool = train["labels"][torch.as_tensor(pool)]
    Xdev = task_features(encoder, data[result], spec, device, 1024)
    ydev = data[result]["labels"].numpy()
    out = {}
    for n in SIZES:
        scores = []
        for d in range(DRAWS):
            pick = torch.as_tensor(np.random.default_rng(100_000 * seed + 1000 * n + d).choice(len(pool), n,
                                                                                               replace=False))
            epochs = max(5, math.ceil(200 * 256 / n))                         # about 200 optimizer steps
            _, pred = train_head(Xpool[pick.to(Xpool.device)], ypool[pick], {"dev": Xdev}, spec["num_labels"],
                                 epochs=epochs, seed=100 * seed + d)
            scores.append(100 * float((pred["dev"].numpy() == ydev).mean()))
        out[n] = scores
    return out


def summarize(z, f, data, seeds):
    """Scores (mean over seeds) and their standard deviation over the evaluation seeds."""
    zs = zeroshot_scores(z, data)
    per_seed = [zeroshot_scores({**z, "clusters": {k: v[[e]] for k, v in z["clusters"].items()}}, data)
                for e in range(len(seeds))]
    zsd = {sp: {m: float(np.std([r[sp][m] for r in per_seed])) for m in zs[sp]} for sp in zs}
    fsum = {t: {str(n): dict(mean=float(np.mean(v)), sd_seeds=float(np.std([np.mean(x) for x in v])),
                             sd_draws=float(np.std(v))) for n, v in r.items()} for t, r in f.items()}
    return dict(zeroshot=zs, zeroshot_sd=zsd, fewshot=fsum)


def compare(a, b, zs, fs, res, data, boots):
    """a minus b: point difference and 95% paired bootstrap interval for every metric."""
    da, db = [zeroshot_scores(zs[a], data, x) for x in boots], [zeroshot_scores(zs[b], data, x) for x in boots]
    diff = {}
    for space in ("raw", "centered"):
        for m in res[a]["zeroshot"][space]:
            d = np.array([x[space][m] - y[space][m] for x, y in zip(da, db)])
            diff[f"{space}/{m}"] = dict(diff=res[a]["zeroshot"][space][m] - res[b]["zeroshot"][space][m],
                                        ci=[float(np.percentile(d, 2.5)), float(np.percentile(d, 97.5))])
    for t in FEWSHOT:
        for n in SIZES:
            d = (np.array(fs[a][t][n]) - np.array(fs[b][t][n])).ravel()
            bd = np.random.default_rng(1).choice(d, (BOOT, len(d))).mean(1)
            diff[f"fewshot/{t}/{n}"] = dict(diff=float(d.mean()), ci=[float(np.percentile(bd, 2.5)),
                                                                      float(np.percentile(bd, 97.5))],
                                            wins=int((d > 0).sum()), draws=len(d))
    return diff


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--ckpt", nargs="+", required=True, help="<arm>=<checkpoint .pt with model, cfg>")
    p.add_argument("--cache_dir", required=True, help="downstream cache (downstream.load_task)")
    p.add_argument("--config", default="configs/default.yaml")
    p.add_argument("--seeds", nargs="+", type=int, default=[0, 1, 2], help="evaluation seeds")
    p.add_argument("--label", default="10M, epoch 30")
    p.add_argument("--out", required=True)
    args = p.parse_args()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    cfg = yaml.safe_load(open(args.config))
    tok = BertTokenizerFast.from_pretrained(cfg["data"]["tokenizer"])
    data = load_zeroshot()
    sizes = {n: len(data[n]["y"]) for n in list(STS) + ["dup"]}
    print("zero-shot data:", sizes, "cluster sets:", len(data["clusters"]), "seeds:", args.seeds, flush=True)
    rng = np.random.default_rng(0)
    boots = [{**{n: rng.integers(0, sizes[n], sizes[n]) for n in sizes},
              "clusters": rng.integers(0, len(data["clusters"]), len(data["clusters"]))} for _ in range(BOOT)]
    res, zs, fs = dict(label=args.label, sizes=sizes, seeds=args.seeds), {}, {}
    for spec in args.ckpt:
        arm, path = spec.split("=", 1)
        c = torch.load(path, map_location="cpu", weights_only=False)
        model = build_model(c["cfg"], "ema")
        model.load_state_dict(c["model"])
        encoder = model.backbone(c["cfg"]["eval"]["encoder"]).to(device).eval()
        zs[arm] = zeroshot(encoder, tok, data, device, cfg["eval"]["max_length"], args.seeds)
        fs[arm] = fewshot(encoder, tok, c["cfg"], args.cache_dir, device, args.seeds)
        res[arm] = {**summarize(zs[arm], fs[arm], data, args.seeds), "epoch": c.get("epoch")}
        print(f"[{arm}] " + json.dumps(res[arm]), flush=True)
        del model, encoder
        torch.cuda.empty_cache()
    pairs = [(a, BERT) for a in zs if a != BERT and BERT in zs]
    if "energy_topk_K16b15" in zs and "mse_topk" in zs:
        pairs.append(("energy_topk_K16b15", "mse_topk"))
    for a, b in pairs:
        res[f"{a}-{b}"] = compare(a, b, zs, fs, res, data, boots)
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(res, indent=1))
    arms = [a for a in NAMES if a in res]
    lines = [f"# Frozen encoders without fine-tuning ({args.label}, evaluation seeds {args.seeds})", "",
             "Mean over the evaluation seeds ± standard deviation over the seeds (0 for the deterministic STS and "
             "duplicate scores).", ""]
    for space in ("raw", "centered"):
        keys = list(res[arms[0]]["zeroshot"][space])
        lines += [f"## Zero-shot embeddings, {space}", "", "| Model | " + " | ".join(keys) + " |",
                  "|---|" + "---|" * len(keys)]
        lines += [f"| {NAMES[a]} | " + " | ".join(f"{res[a]['zeroshot'][space][k]:.1f} ± "
                                                  f"{res[a]['zeroshot_sd'][space][k]:.1f}" for k in keys) + " |"
                  for a in arms]
        lines.append("")
    lines += [f"## Few-shot linear probes (dev; mean over {DRAWS} draws × {len(args.seeds)} seeds ± sd over seeds)", "",
              "| Model | " + " | ".join(f"{t} n={n}" for t in FEWSHOT for n in SIZES) + " |",
              "|---|" + "---|" * (len(FEWSHOT) * len(SIZES))]
    lines += [f"| {NAMES[a]} | " + " | ".join(f"{res[a]['fewshot'][t][str(n)]['mean']:.1f} ± "
                                              f"{res[a]['fewshot'][t][str(n)]['sd_seeds']:.1f}"
                                              for t in FEWSHOT for n in SIZES) + " |" for a in arms]
    lines += ["", "## Paired differences (95% paired bootstrap)", ""]
    for a, b in pairs:
        lines.append(f"**{NAMES[a]} minus {NAMES[b]}**: " + "; ".join(
            f"{k} {v['diff']:+.1f} [{v['ci'][0]:+.1f}, {v['ci'][1]:+.1f}]" for k, v in res[f"{a}-{b}"].items()))
        lines.append("")
    out.with_suffix(".md").write_text("\n".join(lines))
    print("\n".join(lines))


if __name__ == "__main__":
    main()
