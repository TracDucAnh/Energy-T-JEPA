# plot_point_clouds.py
# ─────────────────────────────────────────────────────────────────────────────
# Point clouds of the grid models side by side, one image per target type:
#   fig_points.png       data2vec · T-JEPA MSE · Energy T-JEPA EMA · Energy T-JEPA SIGReg  (top-8 targets)
#   fig_points_last.png  data2vec · the same three with last-layer targets
#   row 1: token embeddings of fixed val sentences, colored by lexical category
#   row 2: mean-pooled AG News test sentences (the downstream feature), colored by topic
# Embeddings are L2-normalized and projected with PCA on shared axes per row, so a
# collapsed model shows up as a dot and an anisotropic one as a thin streak (t-SNE/UMAP
# would rescale every cloud). Each panel reports the PC1/PC2 variance share, the total
# variance, the effective rank, the mean cosine and (sentences) the 10-NN topic accuracy.
#
#   python plot_point_clouds.py --grid_dir runs/grid      # run automatically by run_grid.sh
# ─────────────────────────────────────────────────────────────────────────────

from __future__ import annotations

import argparse
import math
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn.functional as F
import yaml
from transformers import BertTokenizerFast

from analyze_run import C1, C2, C3, C4, GRID, INK, MUTED
from data import SentenceDataset
from downstream import load_task
from tjepa import build_encoder

FIGURES = {  # output file → (target type, {grid arm: panel title}); data2vec is the shared reference column
    "fig_points.png": ("top-8 targets", {
        "d2v": "data2vec",
        "mse_top8": "T-JEPA · MSE (top-8)",
        "es_top8": "Energy T-JEPA · EMA (top-8)",
        "es_top8_sigreg": "Energy T-JEPA · SIGReg (top-8)",
    }),
    "fig_points_last.png": ("last-layer targets", {
        "d2v": "data2vec",
        "mse_last": "T-JEPA · MSE (last layer)",
        "es_last": "Energy T-JEPA · EMA (last layer)",
        "es_last_sigreg": "Energy T-JEPA · SIGReg (last layer)",
    }),
}
CATEGORIES = ["content word", "function word", "punctuation", "subword piece"]
CAT_COLORS = [C1, C2, C3, C4]
AG_CLASSES = ["World", "Sports", "Business", "Sci/Tech"]
AG_COLORS = [C1, C2, C3, C4]
FUNCTION_WORDS = set("""a an the and or but nor so yet for of in on at to from by with about as into onto over under
after before between through during without within than then is are was were be been being am do does did have has
had having will would shall should can could may might must not no it its this that these those there here he she
they we you i me him her them us my your his our their who whom whose which what when where why how all any each
both either neither some such only own same very just also too""".split())


def token_category(tok: str) -> int:
    if tok.startswith("##"):
        return 3
    if not any(ch.isalnum() for ch in tok):
        return 2
    return 1 if tok in FUNCTION_WORDS else 0


# ── data ──────────────────────────────────────────────────────────────────────

def unpack(packed: dict, idx) -> list[torch.Tensor]:
    ids, off = packed["ids"], packed["offsets"]
    return [ids[off[i]:off[i + 1]].long() for i in idx]


def load_samples(cfg: dict, tok, n_token_sents: int, per_class: int, seed: int = 0):
    """Fixed sample sets: sentences for the token cloud (pretraining val split if present, else
    AG News), and a class-balanced AG News test subset for the sentence cloud."""
    ev = cfg["eval"]
    ag = load_task("ag_news", tok, ev["max_length"], ev["cache_dir"])["ag_news"]
    labels = ag["labels"]
    g = torch.Generator().manual_seed(seed)
    picked = []
    for c in range(len(AG_CLASSES)):
        pool = (labels == c).nonzero().squeeze(1)
        picked.append(pool[torch.randperm(len(pool), generator=g)[:per_class]])
    sent_idx = torch.cat(picked)
    sent_seqs, sent_labels = unpack(ag["text"], sent_idx.tolist()), labels[sent_idx]

    val_dir = Path(cfg["data"]["data_dir"])
    if (val_dir / "val_ids.npy").exists():
        ds = SentenceDataset(val_dir, "val")
        tok_seqs, source = [ds[i] for i in range(min(n_token_sents, len(ds)))], "pretraining val sentences"
    else:
        rest = sorted(set(range(len(labels))) - set(sent_idx.tolist()))[:n_token_sents]
        tok_seqs, source = unpack(ag["text"], rest), "AG News test sentences (no pretraining val split found)"
    return tok_seqs, sent_seqs, sent_labels, source


@torch.no_grad()
def embed(encoder, seqs, device, batch_size=64):
    """Last-layer states of `seqs` → (their tokens without [CLS]/[SEP] [T, D], token ids [T],
    their mean-pooled sentence vectors [len(seqs), D])."""
    toks, ids, sents = [], [], []
    for s in range(0, len(seqs), batch_size):
        chunk = seqs[s:s + batch_size]
        L = max(len(x) for x in chunk)
        batch = torch.zeros(len(chunk), L, dtype=torch.long)
        attn = torch.zeros(len(chunk), L, dtype=torch.long)
        for r, x in enumerate(chunk):
            batch[r, :len(x)], attn[r, :len(x)] = x, 1
        h = encoder(input_ids=batch.to(device), attention_mask=attn.to(device)).last_hidden_state.float().cpu()
        m = attn.unsqueeze(-1).float()
        sents.append((h * m).sum(1) / m.sum(1))          # the downstream feature (mean-pool incl. specials)
        for r, x in enumerate(chunk):
            toks.append(h[r, 1:len(x) - 1])
            ids.append(x[1:-1])
    return torch.cat(toks), torch.cat(ids), torch.cat(sents)


# ── geometry ──────────────────────────────────────────────────────────────────

def geometry(X: torch.Tensor) -> dict:
    """PCA of L2-normalized embeddings (no rescaling, so clouds are comparable across models)."""
    Xn = F.normalize(X.double(), dim=-1)
    C = Xn - Xn.mean(0)
    _, S, Vh = torch.linalg.svd(C, full_matrices=False)
    var = S ** 2 / max(len(X) - 1, 1)
    evr = var / var.sum().clamp_min(1e-30)
    p = evr.clamp_min(1e-30)
    n = len(Xn)
    tot = Xn.sum(0)
    return dict(coords=(C @ Vh[:2].T).float().numpy(), evr=evr.float().numpy(), var=var.float().numpy(),
                eff_rank=float(torch.exp(-(p * p.log()).sum())),
                mean_cos=float(((tot @ tot) - n) / (n * (n - 1))),
                total_var=float(var.sum()), Xn=Xn.float())


def knn_accuracy(Xn: torch.Tensor, y: torch.Tensor, k: int = 10) -> float:
    """Leave-one-out cosine k-NN accuracy in the full space: a probe-free check of the sentence cloud."""
    sim = Xn @ Xn.T
    sim.fill_diagonal_(-2)
    nn_idx = sim.topk(k, dim=1).indices
    votes = torch.zeros(len(y), int(y.max()) + 1).scatter_add_(1, y[nn_idx], torch.ones(len(y), k))
    return float((votes.argmax(1) == y).float().mean())


# ── figures ───────────────────────────────────────────────────────────────────

def style_panel(ax, title, lim):
    ax.set_title(title, fontsize=10, color=INK, loc="left")
    ax.set_xlim(-lim, lim)
    ax.set_ylim(-lim, lim)
    ax.set_aspect("equal")
    ax.grid(True, color=GRID, linewidth=0.6)
    ax.tick_params(colors=MUTED, labelsize=7)
    ax.set_xlabel("PC1", fontsize=8, color=MUTED)
    ax.set_ylabel("PC2", fontsize=8, color=MUTED)
    for side in ax.spines.values():
        side.set_color(GRID)


def shared_limit(geoms):
    m = max(float(np.percentile(np.abs(g["coords"]), 99.5)) for g in geoms)
    return max(m * 1.1, 0.05)


def stats_text(g, extra=""):
    ev = g["evr"]
    return (f"PC1 {100 * ev[0]:.0f}% · PC2 {100 * ev[1]:.0f}% of variance · total var {g['total_var']:.2g}\n"
            f"eff. rank {g['eff_rank']:.0f} · mean cos {g['mean_cos']:.2f}" + extra)


def cloud_figure(models, tok_geoms, sent_geoms, tok_colors, sent_colors, knn, tok_title, sent_title, out):
    """One image: row 1 = token clouds (lexical category), row 2 = sentence clouds (AG News topic).
    Each row has shared axes across models and its own legend."""
    n = len(models)
    fig, axes = plt.subplots(2, n, figsize=(4.0 * n, 9.6), squeeze=False)
    rows = [(tok_geoms, tok_colors, list(zip(CATEGORIES, CAT_COLORS)), tok_title, [""] * n),
            (sent_geoms, sent_colors, list(zip(AG_CLASSES, AG_COLORS)), sent_title,
             [f"\n10-NN topic accuracy {100 * a:.1f}% (chance 25%)" for a in knn])]
    for r, (geoms, colors, items, title, extras) in enumerate(rows):
        lim = shared_limit(geoms)
        for j, (m, g) in enumerate(zip(models, geoms)):
            ax = axes[r, j]
            cols = colors[j]
            order = np.random.default_rng(0).permutation(len(g["coords"]))   # no category painted on top
            ax.scatter(g["coords"][order, 0], g["coords"][order, 1], c=[cols[i] for i in order],
                       s=2 if r == 0 else 7, alpha=0.35 if r == 0 else 0.55, linewidths=0, rasterized=True)
            style_panel(ax, m["label"], lim)
            ax.text(0.02, 0.02, stats_text(g, extras[j]), transform=ax.transAxes, fontsize=7.5,
                    color=INK, va="bottom", bbox=dict(fc="white", ec="none", alpha=0.85, pad=2))
        handles = [plt.Line2D([], [], ls="", marker="o", ms=6, color=c, label=l) for l, c in items]
        y = 0.99 if r == 0 else 0.49
        fig.text(0.01, y, title, fontsize=11, color=INK, ha="left", va="top")
        fig.legend(handles=handles, loc="upper left", ncol=len(handles), frameon=False, fontsize=9,
                   bbox_to_anchor=(0.005, y - 0.016), labelcolor=INK)          # own line, under the row title
    fig.tight_layout(rect=(0, 0, 1, 0.945), h_pad=5.5)
    fig.savefig(out, dpi=150, facecolor="white")
    plt.close(fig)


# ── main ──────────────────────────────────────────────────────────────────────

def load_backbone(path, device):
    ckpt = torch.load(path, map_location="cpu", weights_only=False)
    enc = build_encoder(ckpt["max_length"])
    enc.load_state_dict(ckpt["encoder"])
    return enc.eval().to(device)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--grid_dir", default="runs/grid")
    p.add_argument("--epoch", type=int, default=30)
    p.add_argument("--token_sentences", type=int, default=1000, help="≈ 25k tokens from the val split")
    p.add_argument("--sentences_per_class", type=int, default=1000, help="AG News test, 4 topics")
    p.add_argument("--out_dir", default=None, help="default: <grid_dir>/report")
    args = p.parse_args()

    grid = Path(args.grid_dir)
    ckpt = lambda name: grid / name / f"backbone_ep{args.epoch:03d}.pt"
    present = [n for _, arms in FIGURES.values() for n in arms if ckpt(n).exists()]
    if not present:
        raise SystemExit(f"no backbones under {grid}")
    cfg = yaml.safe_load(open(grid / present[0] / "config.yaml"))   # shared data / eval settings
    out_dir = Path(args.out_dir or grid / "report")
    out_dir.mkdir(parents=True, exist_ok=True)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    tok = BertTokenizerFast.from_pretrained(cfg["data"]["tokenizer"])
    tok_seqs, sent_seqs, sent_y, source = load_samples(cfg, tok, args.token_sentences, args.sentences_per_class,
                                                       cfg.get("seed", 0))
    sent_colors = [AG_COLORS[int(y)] for y in sent_y]

    cache = {}   # arm → (token geometry, sentence geometry, token colors, k-NN accuracy); data2vec is shared
    for fname, (target, arms) in FIGURES.items():
        models = []
        for name, label in arms.items():
            if not ckpt(name).exists():
                print(f"{fname}: no {ckpt(name)}, {name} left out")
                continue
            if name not in cache:
                enc = load_backbone(ckpt(name), device)
                T, ids, _ = embed(enc, tok_seqs, device)        # token cloud
                _, _, S = embed(enc, sent_seqs, device)          # labelled sentence cloud
                del enc
                g_s = geometry(S)
                cache[name] = (geometry(T), g_s, [CAT_COLORS[token_category(t)] for t in tok.convert_ids_to_tokens(ids)],
                               knn_accuracy(g_s["Xn"], sent_y))
                print(f"{label}: token eff. rank {cache[name][0]['eff_rank']:.0f}, cos {cache[name][0]['mean_cos']:.2f}; "
                      f"sentence 10-NN acc {cache[name][3]:.3f}", flush=True)
            models.append(dict(name=name, label=label))
        if not models:
            continue
        tg, sg, cats, knn = (list(x) for x in zip(*(cache[m["name"]] for m in models)))
        cloud_figure(models, tg, sg, cats, [sent_colors] * len(models), knn,
                     f"Token embeddings, {target} — {len(tg[0]['coords']):,} tokens from {len(tok_seqs)} {source} "
                     "(L2-normalized, PCA, shared axes per row)",
                     f"Sentence embeddings, {target} — mean-pool of {len(sent_y):,} AG News test sentences, balanced "
                     "(the downstream feature)", out_dir / fname)
        print(f"saved {out_dir / fname}")

if __name__ == "__main__":
    main()
