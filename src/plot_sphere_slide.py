# plot_sphere_slide.py
# ─────────────────────────────────────────────────────────────────────────────
# The three spheres of fig_sphere_global_lda (plot_sphere.py --projection lda: same projection, gain, rotation,
# bandwidth, colors, iso-lines and resolution, so the two spheres of the Figure 1 hook are the same as here),
# side by side for a 16:9 slide, with arrows to what matters:
#   Naive T-JEPA        the single spot every output collapses to
#   T-JEPA MSE top-k    its dominant mode, and the pole (the mean target, where a collapsed model sits)
#   Energy T-JEPA       the density peak of each of the four UPOS groups of the paper's Figure 1 caption,
#                       found from the gold tags (vMF density of the group's outputs, visible hemisphere)
#
# --paper: the full ICML text width (6.75 in), paper font sizes, and stats.json next to the figure: per model, in the
# LDA plane, the RMS radius of outputs and targets, the median angle from the pole, the angles between the four group
# peaks, and the accuracy of assigning each point to the nearest group centroid of the targets (Appendix figure).
# --hook: Figure 1, column width: T-JEPA MSE top-k and Energy T-JEPA only, at the size and placement of
# plot_sphere.figure's two-panel layout (so the spheres match fig_sphere_global_lda_mse_energy), labels in the corners.
#
#   python src/plot_sphere_slide.py --npz runs/sphere_1M_10ep/sphere_embeddings_pos.npz --out slide/fig_spheres.png
#   python src/plot_sphere_slide.py --npz runs/sphere_1M_10ep/sphere_embeddings_pos.npz \
#       --out results/paper_figures/figures_pos/fig_sphere_annotated.png --paper
#   python src/plot_sphere_slide.py --npz runs/sphere_1M_10ep/sphere_embeddings_pos.npz \
#       --out results/paper_figures/figures_pos/fig_sphere_hook_annotated.png --hook
# ─────────────────────────────────────────────────────────────────────────────

from __future__ import annotations

import argparse
import itertools
import json
from pathlib import Path

import matplotlib.patheffects as pe
import matplotlib.pyplot as plt
import numpy as np
from mpl_toolkits.mplot3d import proj3d

import plot_sphere as ps
from analyze_run import INK, MUTED

GROUPS = {"nouns": ["NOUN", "PROPN", "NUM", "ADJ"], "verbs": ["VERB", "AUX"],
          "function words": ["ADP", "ADV", "CCONJ", "SCONJ", "PART", "PUNCT"], "pronouns, determiners": ["PRON", "DET"]}
TITLES = {"naive_tjepa": "Naive T-JEPA", "mse_topk": "T-JEPA MSE top-$k$", "energy_topk_K16b15": "Energy T-JEPA"}


def rotated(outputs, kappa):
    """The subsample and rotation of plot_sphere.draw_sphere(face_peak=True): (rotation, subsample index)."""
    rng = np.random.default_rng(0)
    idx = np.arange(len(outputs))
    if len(outputs) > ps.MAX_POINTS:
        idx = rng.choice(len(outputs), ps.MAX_POINTS, replace=False)
    return ps.rotation(ps.most_varied(outputs[idx], kappa), ps.view_dir()), idx


def peak(points, kappa, n=160):
    """Densest direction of `points` on the visible hemisphere."""
    _, _, g = ps.grid(n)
    g = g.reshape(-1, 3)
    g = g[g @ ps.view_dir() > 0.25]
    return g[ps.kde(g, points, kappa).argmax()]


def stats(coords, groups, gain, kappa):
    """Per model, in the LDA plane (targets and outputs, the latter position-major): see the header."""
    _, _, g = ps.grid(160)
    g = g.reshape(-1, 3)
    rng = np.random.default_rng(1)
    pole = np.array([1.0, 0, 0])
    deg = lambda u, v: float(np.degrees(np.arccos(np.clip(u @ v, -1, 1))))
    out = {}
    for a, (T, O) in coords.items():
        K = len(O) // len(T)
        lab = np.repeat(groups, K)
        cent = np.stack([T[groups == i].mean(0) for i in range(len(GROUPS))])
        row = {"K": K}
        for name, X, y in (("targets", T, groups), ("outputs", O, lab)):
            m = y >= 0
            P = ps.lda_sphere(X, gain)
            peaks = []
            for i in range(len(GROUPS)):
                sel = np.flatnonzero(y == i)
                sel = rng.choice(sel, min(len(sel), 4000), replace=False)
                peaks.append(g[ps.kde(g, P[sel], kappa).argmax()])
            sep = [deg(peaks[i], peaks[j]) for i, j in itertools.combinations(range(len(GROUPS)), 2)]
            row[name] = dict(rms_radius=float(np.sqrt((X ** 2).sum(1).mean())),
                             median_angle_from_pole=float(np.median(np.degrees(np.arccos(np.clip(P @ pole, -1, 1))))),
                             peak_separation_min=min(sep), peak_separation_mean=float(np.mean(sep)),
                             nearest_centroid_acc=float((((X[m, None] - cent[None]) ** 2).sum(-1).argmin(1) == y[m]).mean()))
        out[a] = row
    return out


def screen(ax, p):
    x, y, _ = proj3d.proj_transform(*p, ax.get_proj())
    return x, y


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--npz", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--kappa", type=float, default=ps.KAPPA_GLOBAL)
    p.add_argument("--paper", action="store_true", help="full ICML text width, paper fonts, stats.json")
    p.add_argument("--hook", action="store_true", help="Figure 1: column width, MSE top-k and Energy only")
    p.add_argument("--dpi", type=int, default=ps.DPI, help="resolution of the rasterized spheres, PDF included")
    p.add_argument("--n_kde", type=int, default=ps.N_KDE, help="density grid (plot_sphere's)")
    p.add_argument("--n", type=int, default=ps.N_RENDER, help="render grid of each sphere (plot_sphere's)")
    args = p.parse_args()
    ps.N_KDE = args.n_kde
    data = np.load(args.npz)
    names = list(data["global/upos_names"])
    arms = [a for a, _ in ps.PANELS]
    coords = {a: ps.lda_coords(data[f"{a}/global/targets"], data[f"{a}/global/outputs"], data["global/upos"]) for a in arms}
    gain = ps.shared_gain(coords)
    pooled = {a: ps.lda_sphere(o, gain) for a, (_, o) in coords.items()}

    if args.hook:                                      # plot_sphere.figure, two panels: same size and placement
        drawn = ["mse_topk", "energy_topk_K16b15"]
        W, S, title_h, pad = ps.COL_W, min(1.66, ps.COL_W / 2), 0.1, 0.04
        H, y0, xs, s = pad + S + title_h, pad, [0.0, ps.COL_W - S], 1.0
        f_title, f_label = 8.5, 6.5
        titles = {"mse_topk": "(a) T-JEPA MSE top-$k$", "energy_topk_K16b15": "(b) Energy T-JEPA top-$k$"}
        title_y = lambda: (y0 + S + title_h - 0.03) / H
    else:
        drawn = arms
        W, H, S, y0 = 11.5, 4.3, 3.0, 0.3
        xs = [0.2, 3.85, 7.95]
        s = 6.75 / W if args.paper else 1.0              # placement below is relative, so only sizes scale
        f_title, f_label = (10, 8.5) if args.paper else (17, 13.5)
        titles = TITLES
        title_y = lambda: (H - 0.12) / H
    axes = {}
    fig = plt.figure(figsize=(W * s, H * s))
    for a, x0 in zip(drawn, xs):
        ax = fig.add_axes([x0 / W, y0 / H, S / W, S / H], projection="3d")
        ps.draw_sphere(ax, pooled[a], args.kappa, face_peak=True, n=args.n)
        fig.text((x0 + S / 2) / W, title_y(), titles[a], ha="center", va="top", fontsize=f_title,
                 color=INK, fontweight="bold")
        axes[a] = ax
    fig.canvas.draw()

    if args.hook:                                      # column width: thinner arrows, tighter boxes
        arrow = dict(arrowstyle="-|>", color="#00c2ff", lw=1.1, mutation_scale=7, shrinkA=1, shrinkB=0.5,
                     path_effects=[pe.withStroke(linewidth=2.2, foreground=INK)])
        box = dict(boxstyle="round,pad=0.2", fc="white", ec="#00a3d6", lw=0.6)
    else:
        arrow = dict(arrowstyle="-|>", color="#00c2ff", lw=2.4 * s ** 0.5, mutation_scale=18 * s ** 0.5, shrinkA=2,
                     shrinkB=1, path_effects=[pe.withStroke(linewidth=4.5 * s ** 0.5, foreground=INK)])
        box = dict(boxstyle="round,pad=0.3", fc="white", ec="#00a3d6", lw=1.2 * s ** 0.5)
    kw = dict(fontsize=f_label, color=INK, ha="center", va="center", bbox=box, arrowprops=arrow,
              annotation_clip=False, textcoords="axes fraction")
    pole = np.array([1.0, 0, 0])                       # lda_sphere: the mean target (origin of the plane)

    # Naive T-JEPA: the one spot
    if "naive_tjepa" in axes:
        a = "naive_tjepa"
        R, idx = rotated(pooled[a], args.kappa)
        axes[a].annotate("one point:\ncollapse", xy=screen(axes[a], peak(pooled[a][idx] @ R.T, args.kappa)),
                         xytext=(0.82, 0.86), **kw)

    # T-JEPA MSE top-k: its dominant mode and the pole it is pulled toward
    a = "mse_topk"
    R, idx = rotated(pooled[a], args.kappa)
    mode_text = "dominant\nmode" if args.hook else "dominant mode" if args.paper else "few modes"
    axes[a].annotate(mode_text, xy=screen(axes[a], peak(pooled[a][idx] @ R.T, args.kappa)),
                     xytext=(0.86, 0.83) if args.hook else (0.80, 1.06), **kw)
    axes[a].annotate("pulled to\nthe centroid", xy=screen(axes[a], R @ pole),
                     xytext=(0.17, 0.09) if args.hook else (0.22, 0.02), **kw)

    # Energy T-JEPA: one arrow per UPOS group, at the density peak of that group's outputs
    a = "energy_topk_K16b15"
    R, _ = rotated(pooled[a], args.kappa)
    labels = np.repeat(data["global/upos"], len(pooled[a]) // len(data["global/upos"]))   # position-major
    rng = np.random.default_rng(1)
    place = {"nouns": (-0.17, 0.42), "verbs": (0.93, -0.03), "function words": (0.86, 1.08),
             "pronouns, determiners": (0.20, 1.07)}
    if args.hook:                                      # the four corners of the panel
        place = {"nouns": (0.10, 0.10), "verbs": (0.90, 0.09), "function words": (0.89, 0.53),
                 "pronouns, determiners": (0.12, 0.64)}
    for g, tags in GROUPS.items():
        sel = np.flatnonzero(np.isin(labels, [names.index(t) for t in tags]))
        sel = rng.choice(sel, min(len(sel), 4000), replace=False)
        q = peak(pooled[a][sel] @ R.T, args.kappa)
        print(g, np.round(q, 3))
        text = g.replace(" ", "\n") if args.hook and g == "function words" else g.replace(", ", ",\n")
        axes[a].annotate(text, xy=screen(axes[a], q), xytext=place[g], **kw)

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=args.dpi, facecolor="white")
    fig.savefig(out.with_suffix(".pdf"), dpi=args.dpi, facecolor="white")     # dpi: the rasterized spheres
    if args.paper:
        groups = np.full(len(data["global/upos"]), -1)
        for i, tags in enumerate(GROUPS.values()):
            groups[np.isin(data["global/upos"], [names.index(t) for t in tags])] = i
        st = stats({a: coords[a] for a in arms}, groups, gain, args.kappa)
        (out.parent / "stats.json").write_text(json.dumps(st, indent=1))
        for a, r in st.items():
            print(a, {k: {q: round(v, 3) for q, v in r[k].items()} for k in ("targets", "outputs")})
    print(f"→ {out}")


if __name__ == "__main__":
    main()
