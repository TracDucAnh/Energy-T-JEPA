# plot_point_clouds.py
# ─────────────────────────────────────────────────────────────────────────────
# Point clouds of the scale-study models, two canvases per view:
#   2 × 5  row 1  BERT · SpanBERT · ELECTRA (discriminator) · Data2vec · BootBERT
#          row 2  VICReg · Barlow Twins · Naive T-JEPA (I-JEPA-style) · T-JEPA MSE (top-8, ours)
#                 · Energy T-JEPA (top-8, ours)
#   2 × 2  the latent-prediction ladder: data2vec → Naive T-JEPA → T-JEPA MSE top-8 → Energy T-JEPA top-8
# Each panel shows the backbone evaluated downstream (ELECTRA: the discriminator, BootBERT: the
# student, the T-JEPA family and data2vec: the EMA target encoder).
#   fig_points_tokens[_2x2].{png,pdf}     token embeddings of pretraining val sentences, by lexical category
#   fig_points_sentences[_2x2].{png,pdf}  mean-pooled AG News test sentences (the downstream feature), by topic
# Embeddings are L2-normalized and projected with PCA, all panels of a canvas on the same axes, so a
# collapsed model shows up as a dot and an anisotropic one as a thin streak (t-SNE/UMAP
# would rescale every cloud). A cloud smaller than 10% of the shared axes is drawn as a ringed
# clump, with an inset zoomed to its own extent (the zoom factor is printed) so the clumped points
# stay visible. A diverged arm (divergence.py) is drawn at its last checkpoint before the onset, marked
# † with that epoch in its subtitle, as in the tables. Each panel reports the PC1/PC2 variance share, the total variance, the effective
# rank, the mean cosine and (sentences) the 10-NN topic accuracy. Fonts: Times New Roman
# (analyze_run.py), sized for the canvas printed at the paper's text (2 × 5) or column (2 × 2) width.
#
#   python src/plot_point_clouds.py --run_dir runs/scale_1M      # run automatically by run_scale.sh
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
from divergence import reported_epoch
from downstream import load_task
from tjepa import build_encoder

PANELS = [  # (arm, title, subtitle), row-major on the 2 × 5 canvas
    ("bert_mlm", "BERT", "MLM"),
    ("spanbert", "SpanBERT", "MLM + span boundary"),
    ("electra", "ELECTRA", "replaced token detection"),
    ("d2v", "Data2vec", "latent, top-10 FFN"),
    ("bootbert", "BootBERT", "latent, EMA last layer"),
    ("vicreg", "VICReg", "joint embedding"),
    ("barlow_twins", "Barlow Twins", "joint embedding"),
    ("naive_tjepa", "Naive T-JEPA", "I-JEPA-style"),
    ("mse_topk", "T-JEPA MSE (ours)", "top-8, squared error"),
    ("energy_topk_K16b15", "Energy T-JEPA (ours)", "top-8, β = 1.5, K = 16"),   # the configuration of the tables
]
LADDER = {"d2v": "Data2vec", "naive_tjepa": "Naive T-JEPA",            # the 2 × 2 canvas, row-major,
          "mse_topk": "T-JEPA MSE top-8", "energy_topk_K16b15": "Energy T-JEPA top-8"}   # with one-line titles
# canvas geometry in inches and font sizes in pt. The 2 × 5 canvas (~15 in) is printed at text
# width (~7 in, scale ≈ 0.47); the 2 × 2 canvas (~6.6 in square) at column width (~3.3 in, scale ≈ 0.5):
# printed sizes ≈ 8–9 pt titles, 7 pt statistics. `square`: the canvas is as tall as it is wide, the
# panels then are wider than tall (equal data aspect kept, the x range widened); `compact`: one-line
# titles and short statistics (effective rank, cosine, 10-NN), the configuration goes to the caption.
LAYOUTS = {
    "2x5": dict(nrows=2, ncols=5, side=2.75, gap=0.3, fs=dict(title=18, sub=15, stats=14.5, legend=17), legend_cols=4),
    "2x2": dict(nrows=2, ncols=2, side=3.0, gap=0.35, fs=dict(title=19, sub=16, stats=15, legend=14), legend_cols=4,
                square=True, compact=True),
}
CLUMP = 0.10            # a cloud whose extent is below this share of the shared axes gets a zoomed inset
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

def style_panel(ax, title, subtitle, lim, fs, ratio=1.0):
    """Title (and subtitle) above, no tick labels (PCA coordinates carry no meaning; the axes are shared).
    `ratio` = panel width / height: the x range is widened by it so the data aspect stays equal."""
    ax.set_title(f"{title}\n" if subtitle else title, fontsize=fs["title"], color=INK, loc="left",
                 fontweight="bold", pad=2 if subtitle else 4)
    if subtitle:
        ax.text(0, 1.012, subtitle, transform=ax.transAxes, fontsize=fs["sub"], color=MUTED, ha="left", va="bottom")
    ax.set_xlim(-lim * ratio, lim * ratio)
    ax.set_ylim(-lim, lim)
    ax.set_aspect("equal")
    ax.grid(True, color=GRID, linewidth=0.6)
    ax.tick_params(length=0, labelbottom=False, labelleft=False)
    for side in ax.spines.values():
        side.set_color(GRID)


def extent(g) -> float:
    return float(np.percentile(np.abs(g["coords"]), 99.5))


def shared_limit(geoms):
    return max(max(extent(g) for g in geoms) * 1.1, 0.05)


def stats_text(g, extra="", compact=False):
    if compact:
        return f"eff. rank {g['eff_rank']:.0f} · cos {g['mean_cos']:.2f}" + extra
    ev = g["evr"]
    return (f"PC1/2: {100 * ev[0]:.0f}%/{100 * ev[1]:.0f}% · var {g['total_var']:.2g}\n"
            f"eff. rank {g['eff_rank']:.0f} · cos {g['mean_cos']:.2f}" + extra)


def draw_cloud(ax, g, cols, lim, size, alpha, fs, ratio=1.0):
    """The cloud on the shared axes; a clump (extent < CLUMP · lim) is drawn opaque and ringed, with an
    inset zoomed to its own extent so its points stay visible."""
    order = np.random.default_rng(0).permutation(len(g["coords"]))   # no category painted on top
    xy, c = g["coords"][order], np.asarray(cols)[order]
    e = extent(g)
    if e >= CLUMP * lim:                                   # decided from the data, never by model name
        ax.scatter(xy[:, 0], xy[:, 1], c=c, s=size, alpha=alpha, linewidths=0, rasterized=True)
        return
    ax.scatter(xy[:, 0], xy[:, 1], c=c, s=max(size, 1) * 12, alpha=0.9, linewidths=0, rasterized=True)
    ring = max(1.3 * e, 0.06 * lim)                     # stays clear of the inset (top right)
    ax.add_patch(plt.Circle((0, 0), ring, fill=False, ls="--", lw=1.0, color=INK))
    ins = ax.inset_axes([0.97 - 0.42 / ratio, 0.55, 0.42 / ratio, 0.42])   # square in inches
    for side in ins.spines.values():
        side.set(color=INK, linestyle="--", linewidth=1.0)
    ins.set_facecolor("white")
    ins.tick_params(length=0, labelbottom=False, labelleft=False)
    ins.set_aspect("equal")
    if e < 1e-9:
        ins.text(0.5, 0.5, "all points\nidentical", transform=ins.transAxes, ha="center", va="center",
                 fontsize=fs["stats"] * 0.85, color=INK)
        return
    ins.scatter(xy[:, 0], xy[:, 1], c=c, s=max(size, 1) * 1.5, alpha=min(1.0, alpha * 1.5), linewidths=0,
                rasterized=True)
    ins.set_xlim(-1.2 * e, 1.2 * e)
    ins.set_ylim(-1.2 * e, 1.2 * e)
    ax.text(0.97, 0.53, f"zoom ×{lim / (1.2 * e):,.0f}", transform=ax.transAxes, ha="right", va="top",
            fontsize=fs["stats"] * 0.85, color=INK)                    # under the inset, clear of the points


def cloud_figure(panels, legend, out, size, alpha, layout="2x5"):
    """`layout` canvas (LAYOUTS). `panels`: one (title, subtitle, geometry or None, colors, extra text) per
    slot, row-major; all panels share the axes; the statistics sit under each panel; a missing
    checkpoint keeps its slot. Placement is in inches, so the font sizes hold for every canvas. No
    figure title: what is plotted belongs in the paper's caption. Saves <out>.png and <out>.pdf."""
    L = LAYOUTS[layout]
    nrows, ncols, aw, gap, fs = L["nrows"], L["ncols"], L["side"], L["gap"], L["fs"]
    compact = L.get("compact", False)
    n_lines = (1 if compact else 2) + max(extra.count("\n") for *_, extra in panels)
    pt = 1 / 72
    title_h = (1 if compact else 2) * fs["title"] * 1.25 * pt + 0.08
    stats_h = n_lines * fs["stats"] * 1.2 * pt + 0.25
    legend_rows = -(-len(legend) // L["legend_cols"])
    legend_h = legend_rows * fs["legend"] * 1.7 * pt + 0.2
    margin = 0.1
    W = 2 * margin + ncols * aw + (ncols - 1) * gap
    # panel height: square panels, or whatever makes the canvas square
    ah = (W - legend_h - margin) / nrows - title_h - stats_h if L.get("square") else aw
    row_h = title_h + ah + stats_h
    H = legend_h + nrows * row_h + margin
    fig = plt.figure(figsize=(W, H))
    lim = shared_limit([g for _, _, g, _, _ in panels if g is not None])
    for i, (name, sub, g, cols, extra) in enumerate(panels):
        r, c = divmod(i, ncols)
        bottom = H - legend_h - r * row_h - title_h - ah
        ax = fig.add_axes([(margin + c * (aw + gap)) / W, bottom / H, aw / W, ah / H])
        style_panel(ax, name, "" if compact else sub, lim, fs, ratio=aw / ah)
        if g is None:
            ax.text(0.5, 0.5, "checkpoint\nnot found", transform=ax.transAxes, ha="center", va="center",
                    fontsize=fs["stats"], color=MUTED)
            continue
        draw_cloud(ax, g, cols, lim, size, alpha, fs, ratio=aw / ah)
        ax.text(0, -0.03 * aw / ah, stats_text(g, extra, compact), transform=ax.transAxes, fontsize=fs["stats"],
                color=INK, ha="left", va="top", linespacing=1.15)
    handles = [plt.Line2D([], [], ls="", marker="o", ms=fs["legend"] * 0.65, color=c, label=l) for l, c in legend]
    fig.legend(handles=handles, loc="upper center", ncol=L["legend_cols"], frameon=False, fontsize=fs["legend"],
               bbox_to_anchor=(0.5, 1 - 0.08 / H), labelcolor=INK, handletextpad=0.1 if compact else 0.3,
               columnspacing=0.7 if compact else 1.8)
    for ext in ("png", "pdf"):
        fig.savefig(f"{out}.{ext}", dpi=300, facecolor="white")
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
    # a diverged arm is drawn at its last checkpoint before the onset, as in every table (divergence.py)
    ep_of = lambda name: reported_epoch(run / name, args.epoch)
    ckpt = lambda name: run / name / f"backbone_ep{ep_of(name):03d}.pt"
    present = [a for a, _, _ in PANELS if ckpt(a).exists()]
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

    tok_panel, sent_panel = {}, {}                       # arm → panel, computed once for both canvases
    for arm, name, sub in PANELS:
        if ep_of(arm) != args.epoch:
            name += "$^\\dagger$"
            sub += f", epoch {ep_of(arm)}"
        if ckpt(arm).exists():
            enc = load_backbone(ckpt(arm), device)
        else:
            print(f"no {ckpt(arm)}: {name} panel left empty")
            tok_panel[arm] = sent_panel[arm] = (name, sub, None, None, "")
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
        tok_panel[arm] = (name, sub, g_t, tok_colors, "")
        sent_panel[arm] = (name, sub, g_s, sent_colors, f"\n10-NN acc. {100 * knn:.1f}%")
        print(f"{name} ({sub}): token eff. rank {g_t['eff_rank']:.0f}, cos {g_t['mean_cos']:.2f}; "
              f"sentence 10-NN acc {knn:.3f}", flush=True)

    n_tok = len(tok_colors)
    tok_style = dict(size=0.5 if n_tok > 30000 else 1.2, alpha=0.25 if n_tok > 30000 else 0.35)
    saved = []
    for layout, arms, suffix in (("2x5", [a for a, _, _ in PANELS], ""), ("2x2", list(LADDER), "_2x2")):
        for view, panel, legend, style in (("tokens", tok_panel, list(zip(CATEGORIES, CAT_COLORS)), tok_style),
                                           ("sentences", sent_panel, list(zip(AG_CLASSES, AG_COLORS)),
                                            dict(size=2, alpha=0.45))):
            out = out_dir / f"fig_points_{view}{suffix}"
            panels = [panel[a] for a in arms]
            if layout == "2x2":                         # one-line ladder titles
                panels = [(LADDER[a] + ("$^\\dagger$" if ep_of(a) != args.epoch else ""), "", *p[2:])
                          for a, p in zip(arms, panels)]
            cloud_figure(panels, legend, out, layout=layout, **style)
            saved.append(f"{out.name}.{{png,pdf}}")
    print(f"epoch {args.epoch}: {n_tok:,} tokens from {len(tok_seqs):,} {source}; "
          f"{len(sent_y):,} AG News test sentences (for the captions)")
    print(f"saved in {out_dir}: " + ", ".join(saved))


if __name__ == "__main__":
    main()
