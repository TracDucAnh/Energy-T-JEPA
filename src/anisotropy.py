# anisotropy.py
# ─────────────────────────────────────────────────────────────────────────────
# Does a vocabulary readout cost the frozen features their geometry? (docs/ANISOTROPY.md)
# Layer by layer (0 = embeddings, 1..12), for the encoder evaluated downstream (cfg eval.encoder) of each checkpoint
# and an untrained encoder:
#   token anisotropy     mean cosine between the states of two random non-special tokens of different sentences
#                        (Ethayarajh, 2019): 0 = directions spread, 1 = every state in one narrow cone
#   sentence anisotropy  the same between mean-pooled embeddings of two different sentences
#   STS-B zero-shot      Spearman between the cosine of the mean-pooled embeddings of the two sentences and the
#                        human score (dev, 1,500 pairs), no training (Li et al., 2020); `centered`: the mean
#                        sentence embedding of the C4 sentences, at that layer, subtracted first
# Sentences for the anisotropy: C4 validation (held out of every pretraining corpus). Mean pooling, masks and
# bf16 as downstream.py, so layer 12 reproduces the logged `stsb/test_cos_spearman` (checked in checks.json).
#
#   python src/anisotropy.py collect --ckpt bert_mlm=<.pt> energy_topk_K16b15=<.pt> mse_topk=<.pt> d2v=<.pt> \
#       --data_dir data/c4_heldout --cache_dir data/downstream_cache --out_dir results/anisotropy_10M   # GPU
#   python src/anisotropy.py analyze --out_dir results/anisotropy_10M --label "10M, epoch 30"           # CPU
#   python src/anisotropy.py cone --out_dir results/anisotropy_10M                                     # CPU
#   python src/anisotropy.py summarize --dirs results/anisotropy_10M{,_seed1,_seed2} --out_dir results/anisotropy_10M_seeds
#   → layers_<arm>.npz, checks.json (collect); anisotropy.md, metrics.json, fig_layers.{png,pdf} (analyze);
#     fig_cone.{png,pdf}, cone.json (cone: the last-layer token states as rays around their mean direction);
#     anisotropy_seeds.md and the paper figure fig_anisotropy.{png,pdf} (summarize: mean ± sd over --seed, the
#     sample of sentences and pairs, with the checkpoints the same; 95% bootstrap bands for STS-B)
# ─────────────────────────────────────────────────────────────────────────────

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

ENERGY, BERT = "energy_topk_K16b15", "bert_mlm"
NAMES = {"random": "Untrained", BERT: "BERT", "d2v": "Data2vec", "mse_topk": "T-JEPA MSE top-k",
         ENERGY: "Energy T-JEPA"}
LOGGED = {"10M": {BERT: 0.304, "d2v": 0.504, "mse_topk": 0.571, ENERGY: 0.596}}   # stsb/test_cos_spearman, epoch 30
BOOT = 2000


def spearman(x, y) -> float:
    """Spearman correlation, ties at their mean rank (downstream.spearman, without its torch import)."""
    def rank(a):
        _, inv, cnt = np.unique(np.asarray(a, float), return_inverse=True, return_counts=True)
        return (np.cumsum(cnt) - (cnt - 1) / 2 - 1)[inv]
    rx, ry = rank(x), rank(y)
    return 0.0 if rx.std() == 0 or ry.std() == 0 else float(np.corrcoef(rx, ry)[0, 1])


# ── collect (GPU) ─────────────────────────────────────────────────────────────

def layer_states(encoder, packed, device, batch_size=256, with_tokens=True):
    """Per layer l = 0..12: mean-pooled embeddings [N, D] and (with_tokens) the states of the non-special tokens
    (list of [n_i, D], sentence order), float32 on the CPU."""
    import torch
    from downstream import _autocast, _batches
    n = len(packed["offsets"]) - 1
    pooled, tokens = None, None
    with torch.no_grad():
        for idx, batch, attn in _batches(packed, batch_size):
            batch, attn = batch.to(device), attn.to(device)
            with _autocast(device, torch.bfloat16):
                hs = encoder(input_ids=batch, attention_mask=attn, output_hidden_states=True).hidden_states
            m = attn.unsqueeze(-1).float()
            if pooled is None:
                pooled = torch.empty(len(hs), n, hs[0].shape[-1])
                tokens = [[None] * n for _ in hs]
            inner = attn.clone()
            inner[:, 0] = 0                                        # [CLS]
            inner[torch.arange(len(attn)), attn.sum(1) - 1] = 0    # [SEP]
            for l, h in enumerate(hs):
                h = h.float()
                pooled[l, idx] = ((h * m).sum(1) / m.sum(1)).cpu()
                for r, i in enumerate(idx.tolist() if with_tokens else []):
                    tokens[l][i] = h[r][inner[r].bool()].cpu()
    return pooled, tokens


def mean_cos_pairs(x, group, pairs, seed=0):
    """Mean cosine of `pairs` random pairs of rows of x [N, D] that belong to different groups."""
    import torch
    g = torch.Generator().manual_seed(seed)
    i = torch.randint(len(x), (2 * pairs,), generator=g)
    j = torch.randint(len(x), (2 * pairs,), generator=g)
    keep = group[i] != group[j]
    i, j = i[keep][:pairs], j[keep][:pairs]
    return float(torch.nn.functional.cosine_similarity(x[i], x[j]).mean())


def collect_arm(encoder, c4, sts, device, pairs, seed=0, keep=3000):
    import torch
    from torch.nn.functional import cosine_similarity
    pooled, tokens = layer_states(encoder, c4, device)
    u, _ = layer_states(encoder, sts["sentence1"], device, with_tokens=False)
    v, _ = layer_states(encoder, sts["sentence2"], device, with_tokens=False)
    L, n = pooled.shape[:2]
    out = {k: np.zeros(L) for k in ("tok_aniso", "sent_aniso")}
    out["cos_raw"], out["cos_centered"] = np.zeros((L, len(u[0]))), np.zeros((L, len(u[0])))
    sub = torch.randperm(sum(len(t) for t in tokens[0]), generator=torch.Generator().manual_seed(seed))[:keep]
    for l in range(L):
        tok = torch.cat(tokens[l])
        sent = torch.repeat_interleave(torch.arange(n), torch.tensor([len(t) for t in tokens[l]]))
        out["tok_aniso"][l] = mean_cos_pairs(tok, sent, pairs, seed)
        out["sent_aniso"][l] = mean_cos_pairs(pooled[l], torch.arange(n), pairs, seed)
        if l >= L - 2:                                     # token states of the last two layers, for `cone`
            out[f"tok_L{l}"] = tok[sub].half().numpy()
        mu = pooled[l].mean(0)
        out["cos_raw"][l] = cosine_similarity(u[l], v[l]).numpy()
        out["cos_centered"][l] = cosine_similarity(u[l] - mu, v[l] - mu).numpy()
    return out


def collect(args):
    import torch
    import yaml
    from transformers import BertTokenizerFast
    from data import SentenceDataset
    from downstream import _pack, load_task
    from pretrain import build_model
    from tjepa import build_encoder
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    out = Path(args.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    cfg = yaml.safe_load(open(args.config))
    tok = BertTokenizerFast.from_pretrained(cfg["data"]["tokenizer"])
    ds = SentenceDataset(args.data_dir, args.split)
    pick = np.random.default_rng(args.seed).choice(len(ds), min(args.n_sentences, len(ds)), replace=False)
    c4 = _pack([ds[int(i)].tolist() for i in np.sort(pick)])
    sts = load_task("stsb", tok, cfg["eval"]["max_length"], args.cache_dir, cfg["eval"])["stsb"]
    np.save(out / "sts_labels.npy", sts["labels"].numpy())
    checks = dict(n_sentences=len(pick), n_tokens=int(len(c4["ids"]) - 2 * len(pick)), n_sts=len(sts["labels"]),
                  pairs=args.pairs, seed=args.seed)
    specs = [("random", None)] * (not args.no_random) + [tuple(s.split("=", 1)) for s in args.ckpt]
    for arm, path in specs:
        if path is None:                                   # untrained BERT-base, the floor
            torch.manual_seed(0)
            encoder, info = build_encoder(cfg["eval"]["max_length"]), dict(epoch=0)
        else:
            c = torch.load(path, map_location="cpu", weights_only=False)
            model = build_model(c["cfg"], "ema")
            model.load_state_dict(c["model"])
            encoder, info = model.backbone(c["cfg"]["eval"]["encoder"]), dict(epoch=c["epoch"], step=c["step"])
        encoder.to(device).eval()
        res = collect_arm(encoder, c4, sts, device, args.pairs, args.seed)
        np.savez(out / f"layers_{arm}.npz", **res)
        info["sts_last_layer"] = spearman(res["cos_raw"][-1], sts["labels"].numpy())
        if arm in LOGGED.get(args.scale, {}):
            info["sts_logged"] = LOGGED[args.scale][arm]
        checks[arm] = info
        print(f"[{arm}] " + json.dumps(info), flush=True)
        del encoder
        torch.cuda.empty_cache()
    (out / "checks.json").write_text(json.dumps(checks, indent=1))


# ── analyze (CPU) ─────────────────────────────────────────────────────────────

def sts_curves(d, y):
    return {k: [spearman(c, y) for c in d[f"cos_{k}"]] for k in ("raw", "centered")}


def paired_diff(a, b, y, seed=0, reps=BOOT):
    """Spearman(a, y) − Spearman(b, y) over the same STS-B pairs, with a 95% bootstrap interval."""
    rng = np.random.default_rng(seed)
    point = spearman(a, y) - spearman(b, y)
    boots = []
    for _ in range(reps):
        i = rng.integers(len(y), size=len(y))
        boots.append(spearman(a[i], y[i]) - spearman(b[i], y[i]))
    lo, hi = np.percentile(boots, [2.5, 97.5])
    return dict(diff=point, lo=float(lo), hi=float(hi))


def analyze(args):
    out = Path(args.out_dir)
    y = np.load(out / "sts_labels.npy")
    checks = json.loads((out / "checks.json").read_text())
    arms = [a for a in NAMES if (out / f"layers_{a}.npz").exists()]
    data = {a: dict(np.load(out / f"layers_{a}.npz")) for a in arms}
    m = {"label": args.label, "arms": {}}
    for a in arms:
        s = sts_curves(data[a], y)
        best = int(np.argmax(s["raw"]))
        m["arms"][a] = dict(tok_aniso=data[a]["tok_aniso"].tolist(), sent_aniso=data[a]["sent_aniso"].tolist(),
                            sts_raw=s["raw"], sts_centered=s["centered"], best_layer=best,
                            drop_from_best=s["raw"][best] - s["raw"][-1])
    m["diff"] = {}
    for a in [a for a in arms if a not in (BERT, "random")] * (BERT in arms):
        last = len(data[a]["cos_raw"]) - 1
        m["diff"][a] = {f"{k}_layer{last}": paired_diff(data[a][f"cos_{k}"][last], data[BERT][f"cos_{k}"][last], y)
                        for k in ("raw", "centered")}
    (out / "metrics.json").write_text(json.dumps(m, indent=1))
    (out / "anisotropy.md").write_text("\n".join(report(m, checks)) + "\n")
    plot(m, out / "fig_layers.png")
    print((out / "anisotropy.md").read_text())


def report(m, checks):
    A = m["arms"]
    L = [f"# Anisotropy and zero-shot STS-B by layer ({m['label']})", "",
         "Encoder evaluated downstream (EMA target encoder for the latent models). Token / sentence anisotropy: mean "
         "cosine of random pairs from different C4 validation sentences (0 = spread, 1 = one cone). STS-B: Spearman "
         "×100 of the cosine of mean-pooled embeddings, dev, no training; centered: the mean C4 sentence embedding "
         "of the layer subtracted first.", "",
         f"{checks['n_sentences']:,} sentences, {checks['n_tokens']:,} tokens, {checks['pairs']:,} random pairs; "
         f"{checks['n_sts']:,} STS-B pairs.", ""]
    L += ["## Check: layer 12 against the logged zero-shot STS-B", "", "| model | here | logged |", "|---|---|---|"]
    L += [f"| {NAMES[a]} | {100 * checks[a]['sts_last_layer']:.1f} | "
          f"{100 * checks[a]['sts_logged']:.1f} |" for a in A if "sts_logged" in checks.get(a, {})]
    L += ["", "## Summary", "",
          "| model | token aniso. L12 | sentence aniso. L12 | STS-B L12 | STS-B best (layer) | drop best → L12 | "
          "STS-B L12 centered |", "|---|---|---|---|---|---|---|"]
    for a, r in A.items():
        b = r["best_layer"]
        L.append(f"| {NAMES[a]} | {r['tok_aniso'][-1]:.3f} | {r['sent_aniso'][-1]:.3f} | {100 * r['sts_raw'][-1]:.1f} | "
                 f"{100 * r['sts_raw'][b]:.1f} ({b}) | {100 * r['drop_from_best']:.1f} | "
                 f"{100 * r['sts_centered'][-1]:.1f} |")
    if m["diff"]:
        L += ["", "## Paired differences from BERT on STS-B, layer 12 (×100, 95% bootstrap over the 1,500 pairs)", "",
              "| model | raw | centered |", "|---|---|---|"]
        for a, d in m["diff"].items():
            cells = [f"{100 * v['diff']:+.1f} [{100 * v['lo']:+.1f}, {100 * v['hi']:+.1f}]" for v in d.values()]
            L.append(f"| {NAMES[a]} | " + " | ".join(cells) + " |")
    for key, title, scale, fmt in (("tok_aniso", "Token anisotropy", 1, "{:.3f}"),
                                   ("sent_aniso", "Sentence anisotropy", 1, "{:.3f}"),
                                   ("sts_raw", "STS-B zero-shot (×100)", 100, "{:.1f}"),
                                   ("sts_centered", "STS-B zero-shot, centered (×100)", 100, "{:.1f}")):
        n = len(next(iter(A.values()))[key])
        L += ["", f"## {title} by layer", "", "| model | " + " | ".join(map(str, range(n))) + " |",
              "|---|" + "---|" * n]
        L += [f"| {NAMES[a]} | " + " | ".join(fmt.format(scale * v) for v in r[key]) + " |" for a, r in A.items()]
    return L


def plot(m, out):
    """Text width, three panels by layer: token anisotropy, sentence anisotropy, zero-shot STS-B (dashed:
    centered)."""
    import matplotlib.pyplot as plt
    from analyze_run import C1, C2, C3, LW, MS, MUTED, TEXT_W, finish, paper_grid, style
    colors = {"random": "#b5b3ab", BERT: MUTED, "d2v": C3, "mse_topk": C2, ENERGY: C1}
    markers = {"random": "", BERT: "^", "d2v": "D", "mse_topk": "s", ENERGY: "o"}
    fig, axes = paper_grid(3, 3, width=TEXT_W, aspect=0.8, extra=0.45)
    for a, r in m["arms"].items():
        x = np.arange(len(r["tok_aniso"]))
        kw = dict(color=colors[a], marker=markers[a], lw=LW, ms=MS)
        axes[0].plot(x, r["tok_aniso"], label=NAMES[a], **kw)
        axes[1].plot(x, r["sent_aniso"], **kw)
        axes[2].plot(x, 100 * np.array(r["sts_raw"]), **kw)
        if a != "random":
            axes[2].plot(x, 100 * np.array(r["sts_centered"]), ls="--", color=colors[a], lw=0.8 * LW)
    for ax, t, yl in zip(axes, ("(a) Token anisotropy", "(b) Sentence anisotropy",
                                "(c) STS-B zero-shot (dashed: centered)"),
                         ("mean cosine, random pairs", "mean cosine, random pairs", "Spearman ×100")):
        style(ax, t, xlabel="layer", ylabel=yl)
        ax.set_xticks(range(0, 13, 2))
    finish(fig, out, legend_from=axes[0], ncol=5)
    plt.close(fig)


def cone_coords(x):
    """Token states [N, D] → unit vectors in R³ that keep each state's exact angle to the cone axis (the direction
    of the mean state, the pole [1, 0, 0]); the azimuth is the direction of its residual in the plane of the top two
    principal directions of the residuals. Returns (points [N, 3], angle to the axis in degrees [N])."""
    x = x.astype(np.float64)
    axis = x.mean(0) / np.linalg.norm(x.mean(0))
    norm = np.linalg.norm(x, axis=1)
    cos = np.clip(x @ axis / norm, -1, 1)
    r = x - np.outer(x @ axis, axis)
    _, _, vt = np.linalg.svd(r - r.mean(0), full_matrices=False)
    phi = np.arctan2(r @ vt[1], r @ vt[0])
    sin = np.sqrt(1 - cos ** 2)
    return np.stack([cos, sin * np.cos(phi), sin * np.sin(phi)], 1), np.degrees(np.arccos(cos))


def _hull(pts):
    """Convex hull of 2-D points (monotone chain), counter-clockwise."""
    pts = sorted(map(tuple, pts))
    cross = lambda o, a, b: (a[0] - o[0]) * (b[1] - o[1]) - (a[1] - o[1]) * (b[0] - o[0])
    lo, hi = [], []
    for q in pts:
        while len(lo) >= 2 and cross(lo[-2], lo[-1], q) <= 0:
            lo.pop()
        lo.append(q)
    for q in reversed(pts):
        while len(hi) >= 2 and cross(hi[-2], hi[-1], q) <= 0:
            hi.pop()
        hi.append(q)
    return np.array(lo[:-1] + hi[:-1])


def _blur(img, sigma):
    """Separable Gaussian blur (pixels)."""
    r = int(3 * sigma) + 1
    k = np.exp(-0.5 * (np.arange(-r, r + 1) / sigma) ** 2)
    k /= k.sum()
    img = np.apply_along_axis(lambda v: np.convolve(v, k, mode="same"), 0, img)
    return np.apply_along_axis(lambda v: np.convolve(v, k, mode="same"), 1, img)


def cone(args):
    """Text width: one solid cone per model, seen like the spheres of plot_sphere.py (same view, colormap, power 0.6
    and iso-density lines). Apex at the origin, axis (vertical) = the mean direction of the last-layer token states,
    half-angle = the angle that holds `--cover` of them. Only each state's angle to the axis is measured (cone_coords):
    its density p(θ) (Gaussian kernel, `--bandwidth` degrees) is swept evenly around the axis (the azimuth is not
    measured) and along unit rays. Color: the density of these rays in the projected cone, each ray point weighted by
    r² so that it measures rays per solid angle, not their convergence at the apex; relative to each cone's highest
    density: orange where the rays bundle, fading to the dark purple of the empty cone. Edges darkened: a solid.
    --hook: Figure 1, panels (a, b) above the spheres: column width, BERT and Energy T-JEPA, fig_cone_hook."""
    import matplotlib.pyplot as plt
    from matplotlib.path import Path as MPath
    import plot_sphere as ps
    from analyze_run import COL_W, INK, MUTED, TEXT_W
    out = Path(args.out_dir)
    arms = [a for a in args.arms if (out / f"layers_{a}.npz").exists()]
    f = -ps.view_dir()                                                # orthographic camera of the sphere figures
    right = ps.unit(np.cross(f, [0, 0, 1.0]))
    up = np.cross(right, f)
    proj = lambda P: np.stack([P @ right, P @ up], -1)
    X0, X1, Y0, Y1, px = -1.06, 1.06, -0.38, 1.06, args.pixels
    nx, ny = px, int(px * (Y1 - Y0) / (X1 - X0))
    gx, gy = np.meshgrid(np.linspace(X0, X1, nx), np.linspace(Y0, Y1, ny))
    grid = np.stack([gx.ravel(), gy.ravel()], 1)
    n, W = len(arms), (COL_W if args.hook else TEXT_W)
    f_title, f_label = (8.5, 6.5) if args.hook else (10, 8.5)
    titles = {BERT: "(a) BERT", ENERGY: "(b) Energy T-JEPA top-$k$"} if args.hook else NAMES
    subtitles = {BERT: "masked language modeling", ENERGY: "latent prediction"}

    def solid(t):
        """Silhouette (convex hull) and rim of the cone of half-angle t with its spherical cap, projected."""
        u = np.linspace(0, 2 * np.pi, 120)
        T, U = np.meshgrid(np.linspace(0, t, 30), u)
        rim3 = np.stack([np.sin(t) * np.cos(u), np.sin(t) * np.sin(u), np.full_like(u, np.cos(t))], -1)
        cap = np.stack([np.sin(T) * np.cos(U), np.sin(T) * np.sin(U), np.cos(T)], -1).reshape(-1, 3)
        return _hull(proj(np.concatenate([cap, np.zeros((1, 3)), rim3]))), proj(rim3)

    if args.hook:                     # two equal columns aligned with the spheres below, one scale: every panel spans
        tops = [np.radians(min(np.percentile(cone_coords(np.load(out / f"layers_{a}.npz")[f"tok_L{args.layer}"])[1],
                                             100 * args.cover), 89.0)) for a in arms]
        ghost, ghost_rim = solid(max(tops))                           # the widest cone, drawn dashed behind the others
        (gx0, gy0), (gx1, gy1) = ghost.min(0), ghost.max(0)
        gpad = 0.03 * (gy1 - gy0)
        box = (gx0 - gpad, gx1 + gpad, gy0 - gpad, gy1 + gpad)
        fig_h = (W / n) * (box[3] - box[2]) / (box[1] - box[0]) + 0.34          # + two title lines
        fig, axes = plt.subplots(1, n, figsize=(W, fig_h), squeeze=False)
    else:
        fig, axes = plt.subplots(1, n, figsize=(W, W / n * (Y1 - Y0) / (X1 - X0) + 0.5), squeeze=False)
    stats = {}
    rng = np.random.default_rng(0)
    for ax, a in zip(axes[0], arms):
        d = np.load(out / f"layers_{a}.npz")
        _, ang = cone_coords(d[f"tok_L{args.layer}"])
        tok, half = float(d["tok_aniso"][args.layer]), float(np.median(ang))
        top = float(min(np.percentile(ang, 100 * args.cover), 89.0))
        t = np.radians(top)
        stats[a] = dict(median_angle=half, angle_p10=float(np.percentile(ang, 10)),
                        angle_p90=float(np.percentile(ang, 90)), half_angle_drawn=top,
                        share_beyond=float((ang > top).mean()), tok_aniso=tok)
        th = np.radians(np.linspace(0, top, 240))
        bw = np.radians(args.bandwidth)
        p_th = np.exp(-0.5 * ((th[:, None] - np.radians(ang)[None]) / bw) ** 2).sum(1)   # states per unit angle
        n_phi = 360                                                   # jittered sweep: no moire pattern
        Th = np.repeat(th, n_phi) + rng.uniform(-0.5, 0.5, len(th) * n_phi) * (th[1] - th[0])
        Ph = (np.tile(np.arange(n_phi), len(th)) + rng.uniform(0, 1, len(th) * n_phi)) * 2 * np.pi / n_phi
        dirs = np.stack([np.sin(Th) * np.cos(Ph), np.sin(Th) * np.sin(Ph), np.cos(Th)], -1)
        r = (np.arange(args.steps)[None] + rng.uniform(0, 1, (len(dirs), args.steps))) / args.steps
        pts = proj((r[..., None] * dirs[:, None, :]).reshape(-1, 3))
        wts = (np.repeat(p_th, n_phi)[:, None] * r ** 2).ravel()
        h, _, _ = np.histogram2d(pts[:, 1], pts[:, 0], bins=(ny, nx), range=((Y0, Y1), (X0, X1)), weights=wts)
        dens = _blur(h, args.blur)
        # the solid: cone flank and spherical cap, projected; its silhouette is convex
        u = np.linspace(0, 2 * np.pi, 120)
        T, U = np.meshgrid(np.linspace(0, t, 30), u)
        shell = np.concatenate([np.stack([np.sin(T) * np.cos(U), np.sin(T) * np.sin(U), np.cos(T)], -1).reshape(-1, 3),
                                np.zeros((1, 3)), np.stack([np.sin(t) * np.cos(u), np.sin(t) * np.sin(u),
                                                            np.full_like(u, np.cos(t))], -1)])
        hull = _hull(proj(shell))
        inside = MPath(hull).contains_points(grid).reshape(ny, nx)
        seg = np.stack([hull, np.roll(hull, -1, 0)], 1)                # distance to the silhouette, for the shading
        dist = np.full(len(grid), np.inf)
        for p0, p1 in seg:
            v, w = p1 - p0, grid - p0
            c = np.clip(w @ v / (v @ v), 0, 1)
            dist = np.minimum(dist, np.linalg.norm(w - c[:, None] * v, axis=1))
        dist = dist.reshape(ny, nx)
        c = (dens / dens[inside].max()) ** ps.GAMMA
        rgb = ps.CMAP(0.1 + 0.88 * np.clip(c, 0, 1))[..., :3]
        frac = c * 7                                                  # iso-density lines, as on the spheres
        line = np.exp(-((frac - np.round(frac)) / 0.07) ** 2) * (c > 0.05) * (c < 0.95)
        rgb = rgb * (1 - 0.6 * line[..., None])
        rgb = rgb * (0.6 + 0.4 * np.clip(dist / 0.18, 0, 1) ** 0.5)[..., None]
        img = np.concatenate([rgb, inside[..., None].astype(float)], -1)
        if args.hook and t < max(tops) - 1e-6:                        # the room this cone leaves empty: a pale solid
            g_in = MPath(ghost).contains_points(grid).reshape(ny, nx)   # of the same purple, shaded toward its edges
            g_dist = np.full(len(grid), np.inf)
            for p0, p1 in np.stack([ghost, np.roll(ghost, -1, 0)], 1):
                v, w = p1 - p0, grid - p0
                cc = np.clip(w @ v / (v @ v), 0, 1)
                g_dist = np.minimum(g_dist, np.linalg.norm(w - cc[:, None] * v, axis=1))
            g_dist = g_dist.reshape(ny, nx)
            mix = 0.16 + 0.22 * (1 - np.clip(g_dist / 0.35, 0, 1)) ** 1.5   # more color near the silhouette
            pale = 1 - mix[..., None] * (1 - np.array(ps.CMAP(0.22)[:3]))
            ax.imshow(np.concatenate([pale, g_in[..., None].astype(float)], -1), origin="lower",
                      extent=(X0, X1, Y0, Y1), interpolation="bilinear", zorder=0)
            edge = ps.CMAP(0.3)
            ax.plot(*np.vstack([ghost, ghost[:1]]).T, color=edge, lw=0.7, ls=(0, (3, 2)), alpha=0.75, zorder=0.5)
            ax.plot(*ghost_rim.T, color=edge, lw=0.5, ls=(0, (3, 2)), alpha=0.55, zorder=0.5)
        ax.imshow(img, origin="lower", extent=(X0, X1, Y0, Y1), interpolation="bilinear", zorder=1)
        rim = proj(np.stack([np.sin(t) * np.cos(u), np.sin(t) * np.sin(u), np.full_like(u, np.cos(t))], -1))
        ax.plot(*np.vstack([hull, hull[:1]]).T, color=INK, lw=0.6, zorder=2)
        ax.plot(*rim.T, color=INK, lw=0.5, alpha=0.6, zorder=2)
        if args.hook:
            ax.set_xlim(box[0], box[1]); ax.set_ylim(box[2], box[3])
        else:
            ax.set_xlim(X0, X1); ax.set_ylim(Y0, Y1)
        ax.set_aspect("equal"); ax.set_anchor("C"); ax.axis("off")
        if args.hook:                                                 # titles on one line, centered on the columns
            k = arms.index(a)
            fig.text((k + 0.5) / n, 1 - 0.01 / fig_h, titles[a], ha="center", va="top", fontsize=f_title, color=INK,
                     fontweight="bold")
            fig.text((k + 0.5) / n, 1 - 0.16 / fig_h, subtitles[a], ha="center", va="top", fontsize=f_label,
                     color=MUTED)
        else:
            ax.set_title(titles[a], fontsize=f_title, color=INK, fontweight="bold")
        if not args.hook:                                             # Figure 1: the caption says it
            ax.text(0.5, 0.0, f"median angle {half:.0f}°, anisotropy {tok:.2f}",
                    transform=ax.transAxes, ha="center", va="top", fontsize=f_label, color=MUTED)
    if args.hook:
        fig.subplots_adjust(left=0.01, right=0.99, top=1 - 0.32 / fig_h, bottom=0.0, wspace=0.04)
    else:
        fig.subplots_adjust(left=0.01, right=0.99, top=0.88, bottom=0.1, wspace=0.04)
    name = "fig_cone_hook" if args.hook else "fig_cone"
    for ext in ("png", "pdf"):
        fig.savefig(out / f"{name}.{ext}", dpi=ps.DPI, facecolor="white")
    plt.close(fig)
    if not args.hook:
        (out / "cone.json").write_text(json.dumps(stats, indent=1))
    print(json.dumps(stats, indent=1))


def summarize(args):
    """Mean ± sd over sampling seeds of the layer-11 and layer-12 numbers (the checkpoints are the same)."""
    ms = [json.loads((Path(d) / "metrics.json").read_text()) for d in args.dirs]
    arms = [a for a in NAMES if all(a in m["arms"] for m in ms)]
    L = [f"# Anisotropy over {len(ms)} samples of sentences and pairs ({ms[0]['label']})", "",
         "Same checkpoints; each sample draws its own 2,000 C4 validation sentences and random pairs. "
         "STS-B raw does not depend on the sample (fixed dev pairs); centered does, through the mean.", "",
         "| model | token aniso. L11 | token aniso. L12 | sentence aniso. L12 | STS-B L11 | STS-B L12 | "
         "STS-B L12 centered |", "|---|---|---|---|---|---|---|"]
    ms_ = lambda v, f: f"{f.format(np.mean(v))} ± {f.format(np.std(v, ddof=1))}" if len(v) > 1 else f.format(v[0])
    for a in arms:
        g = lambda key, l, s=1: [s * m["arms"][a][key][l] for m in ms]
        L.append(f"| {NAMES[a]} | {ms_(g('tok_aniso', 11), '{:.3f}')} | {ms_(g('tok_aniso', 12), '{:.3f}')} | "
                 f"{ms_(g('sent_aniso', 12), '{:.3f}')} | {ms_(g('sts_raw', 11, 100), '{:.1f}')} | "
                 f"{ms_(g('sts_raw', 12, 100), '{:.1f}')} | {ms_(g('sts_centered', 12, 100), '{:.1f}')} |")
    out = Path(args.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    (out / "anisotropy_seeds.md").write_text("\n".join(L) + "\n")
    print("\n".join(L))
    figure(args.dirs, arms, out / "fig_anisotropy.png")


def figure(dirs, arms, out, reps=1000):
    """Paper figure, one column, by layer: (a) anisotropy, mean ± sd over the samples of sentences (dirs);
    (b) zero-shot STS-B of the first sample with a 95% bootstrap band over the STS-B pairs (dashed: BERT after
    subtracting the mean sentence embedding, the only centered curve drawn)."""
    import matplotlib.pyplot as plt
    from analyze_run import C1, C2, C3, COL_W, LW, MS, MUTED, finish, paper_grid, style
    colors = {"random": "#b5b3ab", BERT: MUTED, "d2v": C3, "mse_topk": C2, ENERGY: C1}
    markers = {"random": "", BERT: "^", "d2v": "D", "mse_topk": "s", ENERGY: "o"}
    y = np.load(Path(dirs[0]) / "sts_labels.npy")
    rng = np.random.default_rng(0)
    idx = rng.integers(len(y), size=(reps, len(y)))
    small = {"font.size": 9, "axes.titlesize": 9.5, "axes.labelsize": 9, "xtick.labelsize": 8.5,
             "ytick.labelsize": 8.5, "legend.fontsize": 8.5}                # one column, read at print size
    with plt.rc_context(small):
        fig, axes = paper_grid(2, 2, width=COL_W, aspect=1.0, extra=0.75)
        for a in arms:
            ds = [np.load(Path(d) / f"layers_{a}.npz") for d in dirs]
            tok = np.stack([d["tok_aniso"] for d in ds])
            x = np.arange(tok.shape[1])
            kw = dict(color=colors[a], marker=markers[a], lw=LW, ms=MS - 0.5)
            mu, sd = tok.mean(0), tok.std(0, ddof=1) if len(ds) > 1 else 0 * tok[0]
            axes[0].plot(x, mu, label=NAMES[a], **kw)
            axes[0].fill_between(x, mu - sd, mu + sd, color=colors[a], alpha=0.25, lw=0)
            for key, ls in (("cos_raw", "-"), ("cos_centered", "--")):
                if key == "cos_centered" and a != BERT:
                    continue
                c = ds[0][key]
                point = np.array([spearman(cl, y) for cl in c])
                boots = np.array([[spearman(cl[i], y[i]) for cl in c] for i in idx])
                lo, hi = np.percentile(boots, [2.5, 97.5], axis=0)
                axes[1].plot(x, 100 * point, ls=ls, **(kw if ls == "-" else dict(color=colors[a], lw=0.8 * LW)))
                axes[1].fill_between(x, 100 * lo, 100 * hi, color=colors[a], alpha=0.2 if ls == "-" else 0.1, lw=0)
        for ax, t, yl in zip(axes, ("(a) Anisotropy", "(b) STS-B zero-shot"), ("mean cosine", "Spearman ×100")):
            style(ax, t, xlabel="layer", ylabel=yl)
            ax.set_xticks(range(0, 13, 4))
        finish(fig, out, legend_from=axes[0], ncol=2)
        plt.close(fig)


def main():
    p = argparse.ArgumentParser()
    sub = p.add_subparsers(dest="cmd", required=True)
    c = sub.add_parser("collect")
    c.add_argument("--ckpt", nargs="+", required=True, help="<arm>=<checkpoint .pt with model, cfg, epoch>")
    c.add_argument("--data_dir", default="data/c4_heldout", help="prepare_data.py output (C4 validation)")
    c.add_argument("--split", default="val")
    c.add_argument("--cache_dir", default="data/downstream_cache")
    c.add_argument("--config", default="configs/default.yaml")
    c.add_argument("--n_sentences", type=int, default=2000)
    c.add_argument("--pairs", type=int, default=50_000)
    c.add_argument("--no_random", action="store_true", help="skip the untrained encoder")
    c.add_argument("--seed", type=int, default=0, help="sample of sentences, pairs and kept token states")
    c.add_argument("--scale", default="10M", help="which logged zero-shot STS-B the checkpoints are checked against")
    c.add_argument("--out_dir", required=True)
    a = sub.add_parser("analyze")
    a.add_argument("--out_dir", required=True)
    a.add_argument("--label", default="10M, epoch 30")
    k = sub.add_parser("cone")
    k.add_argument("--out_dir", required=True)
    k.add_argument("--layer", type=int, default=12)
    k.add_argument("--arms", nargs="+", default=[BERT, "mse_topk", ENERGY])
    k.add_argument("--steps", type=int, default=80, help="points sampled along each ray")
    k.add_argument("--bandwidth", type=float, default=1.5, help="kernel width of the angle density, degrees")
    k.add_argument("--pixels", type=int, default=700, help="width of the density image")
    k.add_argument("--blur", type=float, default=5.0, help="Gaussian blur of the density, pixels")
    k.add_argument("--cover", type=float, default=0.95, help="share of the states inside the drawn cone")
    k.add_argument("--hook", action="store_true", help="Figure 1 (a, b): column width, BERT and Energy T-JEPA")
    m = sub.add_parser("summarize")
    m.add_argument("--dirs", nargs="+", required=True)
    m.add_argument("--out_dir", required=True)
    args = p.parse_args()
    dict(collect=collect, analyze=analyze, cone=cone, summarize=summarize)[args.cmd](args)


if __name__ == "__main__":
    main()
