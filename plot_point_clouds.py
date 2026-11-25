# plot_point_clouds.py
# ─────────────────────────────────────────────────────────────────────────────
# Point clouds of the scale-study models on one 2 × 5 canvas per view:
#   row 1  Random initialization · BERT · SpanBERT · data2vec · BootBERT
#   row 2  VICReg · Barlow Twins · Naive T-JEPA (I-JEPA-style) · T-JEPA MSE (top-8, ours)
#          · Energy T-JEPA (top-8, ours)
#   fig_points_tokens.png     token embeddings of pretraining val sentences, colored by lexical category
#   fig_points_sentences.png  mean-pooled AG News test sentences (the downstream feature), colored by topic
# Random initialization = an untrained BERT-base with the pretraining seed (the shared starting
# point of every arm): the reference for "what training changed".
# Embeddings are L2-normalized and projected with PCA, all 8 panels on the same axes, so a
# collapsed model shows up as a dot and an anisotropic one as a thin streak (t-SNE/UMAP
# would rescale every cloud). Each panel reports the PC1/PC2 variance share, the total
# variance, the effective rank, the mean cosine and (sentences) the 10-NN topic accuracy.
#
#   python plot_point_clouds.py --run_dir runs/scale_1M      # run automatically by run_scale.sh
# ─────────────────────────────────────────────────────────────────────────────

from __future__ import annotations

import argparse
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

RANDOM = "random"
PANELS = [  # (arm, title, subtitle), row-major on the 2 × 5 canvas; the random baseline is always first
    (RANDOM, "Random init.", "untrained (reference)"),
    ("bert_mlm", "BERT", "MLM"),
    ("spanbert", "SpanBERT", "MLM + span boundary"),
    ("d2v", "data2vec", "latent, top-10 FFN"),
    ("bootbert", "BootBERT", "latent, EMA last layer"),
    ("vicreg", "VICReg", "joint embedding"),
    ("barlow_twins", "Barlow Twins", "joint embedding"),
    ("naive_tjepa", "Naive T-JEPA", "I-JEPA-style"),
    ("mse_topk", "T-JEPA MSE (ours)", "top-8, squared error"),
    ("energy_topk", "Energy T-JEPA (ours)", "top-8, β = 1, K = 4"),
]
NROWS, NCOLS = 2, 5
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
def embed(encoder, seqs, device, batch_size=128):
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

def geometry(X: torch.Tensor, chunk: int = 16384) -> dict:
    """PCA of L2-normalized embeddings (no rescaling, so clouds are comparable across models).
    Covariance accumulated in float64 over chunks, so ~10⁵ points stay cheap."""
    Xn = F.normalize(X.float(), dim=-1)
    n, D = Xn.shape
    tot = Xn.double().sum(0)
    mu = tot / n
    G = torch.zeros(D, D, dtype=torch.float64)
    for c in Xn.split(chunk):
        c = c.double() - mu
        G += c.T @ c
    var, V = torch.linalg.eigh(G / max(n - 1, 1))
    var, V = var.flip(0).clamp_min(0), V.flip(1)
    evr = var / var.sum().clamp_min(1e-30)
    p = evr.clamp_min(1e-30)
    return dict(coords=((Xn - mu.float()) @ V[:, :2].float()).numpy(), evr=evr.float().numpy(),
                eff_rank=float(torch.exp(-(p * p.log()).sum())),
                mean_cos=float(((tot @ tot) - n) / (n * (n - 1))),
                total_var=float(var.sum()), Xn=Xn)


def knn_accuracy(Xn: torch.Tensor, y: torch.Tensor, k: int = 10, chunk: int = 2048) -> float:
    """Leave-one-out cosine k-NN accuracy in the full space: a probe-free check of the sentence cloud."""
    hits = 0
    for s in range(0, len(Xn), chunk):
        sim = Xn[s:s + chunk] @ Xn.T
        r = torch.arange(len(sim))
        sim[r, s + r] = -2
        nn_idx = sim.topk(k, dim=1).indices
        votes = torch.zeros(len(sim), int(y.max()) + 1).scatter_add_(1, y[nn_idx], torch.ones(len(sim), k))
        hits += int((votes.argmax(1) == y[s:s + chunk]).sum())
    return hits / len(Xn)


# ── figure ────────────────────────────────────────────────────────────────────

# font sizes (pt): the 15 in wide canvas is printed at about text width (~0.47 scale)
FS_TITLE, FS_SUB, FS_STATS, FS_LEGEND = 18, 15, 14.5, 17


def style_panel(ax, title, subtitle, lim):
    """Title and subtitle above, no tick labels (PCA coordinates carry no meaning; the axes are shared)."""
    ax.set_title(f"{title}\n", fontsize=FS_TITLE, color=INK, loc="left", fontweight="bold", pad=2)
    ax.text(0, 1.012, subtitle, transform=ax.transAxes, fontsize=FS_SUB, color=MUTED, ha="left", va="bottom")
    ax.set_xlim(-lim, lim)
    ax.set_ylim(-lim, lim)
    ax.set_aspect("equal")
    ax.grid(True, color=GRID, linewidth=0.6)
    ax.tick_params(length=0, labelbottom=False, labelleft=False)
    for side in ax.spines.values():
        side.set_color(GRID)


def shared_limit(geoms):
    m = max(float(np.percentile(np.abs(g["coords"]), 99.5)) for g in geoms)
    return max(m * 1.1, 0.05)


def stats_text(g, extra=""):
    ev = g["evr"]
    return (f"PC1/2: {100 * ev[0]:.0f}%/{100 * ev[1]:.0f}% · var {g['total_var']:.2g}\n"
            f"eff. rank {g['eff_rank']:.0f} · cos {g['mean_cos']:.2f}" + extra)


def cloud_figure(panels, legend, out, size, alpha):
    """NROWS × NCOLS canvas. `panels`: one (title, subtitle, geometry or None, colors, extra text) per slot;
    all panels share the axes; the statistics sit under each panel. A missing checkpoint keeps its slot.
    No figure title: what is plotted belongs in the paper's caption."""
    n_lines = 2 + max(extra.count("\n") for *_, extra in panels)
    fig, axes = plt.subplots(NROWS, NCOLS, figsize=(3.0 * NCOLS, 4.05 * NROWS + 0.12 * n_lines), squeeze=False)
    fig.subplots_adjust(left=0.01, right=0.99, top=0.85, bottom=0.03 + 0.045 * n_lines,
                        wspace=0.12, hspace=0.38 + 0.11 * n_lines)
    lim = shared_limit([g for _, _, g, _, _ in panels if g is not None])
    for ax, (name, sub, g, cols, extra) in zip(axes.flat, panels):
        style_panel(ax, name, sub, lim)
        if g is None:
            ax.text(0.5, 0.5, "checkpoint\nnot found", transform=ax.transAxes, ha="center", va="center",
                    fontsize=FS_STATS, color=MUTED)
            continue
        order = np.random.default_rng(0).permutation(len(g["coords"]))   # no category painted on top
        ax.scatter(g["coords"][order, 0], g["coords"][order, 1], c=np.asarray(cols)[order],
                   s=size, alpha=alpha, linewidths=0, rasterized=True)
        ax.text(0, -0.03, stats_text(g, extra), transform=ax.transAxes, fontsize=FS_STATS,
                color=INK, ha="left", va="top", linespacing=1.15)
    handles = [plt.Line2D([], [], ls="", marker="o", ms=11, color=c, label=l) for l, c in legend]
    fig.legend(handles=handles, loc="upper center", ncol=len(handles), frameon=False, fontsize=FS_LEGEND,
               bbox_to_anchor=(0.5, 1.0), labelcolor=INK, handletextpad=0.3, columnspacing=1.8)
    fig.savefig(out, dpi=200, facecolor="white")
    plt.close(fig)


# ── main ──────────────────────────────────────────────────────────────────────

def load_backbone(path, device):
    ckpt = torch.load(path, map_location="cpu", weights_only=False)
    enc = build_encoder(ckpt["max_length"])
    enc.load_state_dict(ckpt["encoder"])
    return enc.eval().to(device)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--run_dir", default="runs/scale_1M")
    p.add_argument("--epoch", type=int, default=50)
    p.add_argument("--token_sentences", type=int, default=4000, help="≈ 100k tokens from the val split")
    p.add_argument("--sentences_per_class", type=int, default=1900, help="AG News test, 4 topics (1900 = all)")
    p.add_argument("--out_dir", default=None, help="default: <run_dir>/report")
    args = p.parse_args()

    run = Path(args.run_dir)
    ckpt = lambda name: run / name / f"backbone_ep{args.epoch:03d}.pt"
    present = [a for a, _, _ in PANELS if a != RANDOM and ckpt(a).exists()]
    if not present:
        raise SystemExit(f"no backbone_ep{args.epoch:03d}.pt under {run}")
    cfg = yaml.safe_load(open(run / present[0] / "config.yaml"))   # shared data / eval settings
    out_dir = Path(args.out_dir or run / "report")
    out_dir.mkdir(parents=True, exist_ok=True)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    tok = BertTokenizerFast.from_pretrained(cfg["data"]["tokenizer"])
    seed = cfg.get("seed", 0)
    tok_seqs, sent_seqs, sent_y, source = load_samples(cfg, tok, args.token_sentences, args.sentences_per_class, seed)
    sent_colors = [AG_COLORS[int(y)] for y in sent_y]
    tok_colors = None

    tok_panels, sent_panels = [], []
    for arm, name, sub in PANELS:
        if arm == RANDOM:
            torch.manual_seed(seed)                       # the arms' shared initialization
            enc = build_encoder(cfg["model"]["max_length"]).eval().to(device)
        elif ckpt(arm).exists():
            enc = load_backbone(ckpt(arm), device)
        else:
            print(f"no {ckpt(arm)}: {name} panel left empty")
            tok_panels.append((name, sub, None, None, ""))
            sent_panels.append((name, sub, None, None, ""))
            continue
        T, ids, _ = embed(enc, tok_seqs, device)          # token cloud
        _, _, S = embed(enc, sent_seqs, device)            # labelled sentence cloud
        del enc
        if tok_colors is None:
            tok_colors = [CAT_COLORS[token_category(t)] for t in tok.convert_ids_to_tokens(ids)]
        g_t, g_s = geometry(T), geometry(S)
        del T, S
        knn = knn_accuracy(g_s["Xn"], sent_y)
        for g in (g_t, g_s):
            g.pop("Xn")
        tok_panels.append((name, sub, g_t, tok_colors, ""))
        sent_panels.append((name, sub, g_s, sent_colors, f"\n10-NN acc. {100 * knn:.1f}%"))
        print(f"{name} ({sub}): token eff. rank {g_t['eff_rank']:.0f}, cos {g_t['mean_cos']:.2f}; "
              f"sentence 10-NN acc {knn:.3f}", flush=True)

    n_tok = len(tok_colors)
    cloud_figure(tok_panels, list(zip(CATEGORIES, CAT_COLORS)), out_dir / "fig_points_tokens.png",
                 size=0.5 if n_tok > 30000 else 1.2, alpha=0.25 if n_tok > 30000 else 0.35)
    cloud_figure(sent_panels, list(zip(AG_CLASSES, AG_COLORS)), out_dir / "fig_points_sentences.png",
                 size=2, alpha=0.45)
    print(f"epoch {args.epoch}: {n_tok:,} tokens from {len(tok_seqs):,} {source}; "
          f"{len(sent_y):,} AG News test sentences (for the captions)")
    print(f"saved {out_dir / 'fig_points_tokens.png'} and {out_dir / 'fig_points_sentences.png'}")


if __name__ == "__main__":
    main()
