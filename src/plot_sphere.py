# plot_sphere.py
# ─────────────────────────────────────────────────────────────────────────────
# Predictions on the sphere, from REAL embeddings (sphere_embeddings.py), for
#   Naive T-JEPA · T-JEPA MSE top-k · Energy T-JEPA top-k (K = 16, β = 1.5)
# fig_sphere_global: pooled over the masked positions of sphere_embeddings.py (many word types, at most
#   a few positions each). Per model, the
#   top-3 uncentered singular directions of the targets give R³; every output is projected there and
#   normalized onto the unit sphere (its direction: cosine geometry, so collapse stays a single spot),
#   and each sphere is turned so that the hemisphere with the most structure (largest mean density
#   gradient) faces the viewer (a rotation).
# fig_sphere_<probe>: one masked word; the R³ of its plausible completions' targets (top-3 uncentered
#   singular directions), the centroid of the completions facing the viewer.
# --projection lda (positions from UD English EWT with gold POS tags): each model's outputs in the plane
#   of the two linear discriminant directions of the POS tags of its own targets (centered, divided by
#   the targets' norm), mapped onto the sphere by (a, b) ↦ unit(g, a, b) with one gain g shared by all
#   models: a collapsed model stays a spot at the pole (lda_coords, lda_sphere). g is the RMS radius of the
#   targets of the models that do not collapse (shared_gain), so it does not depend on which models are drawn:
#   every figure of these spheres (this one, plot_sphere_slide.py, plot_sphere_video.py) has the same geometry.
# Heat map: von Mises-Fisher kernel density of the predictor's outputs (one bandwidth per figure, the
# same for every model; a point predictor gives one output per position), with iso-density lines.
# Inverted triangle at column width (COL_W): Naive T-JEPA and T-JEPA MSE on top, Energy T-JEPA below;
# nothing drawn on the spheres but the density. Times New Roman (analyze_run.py), no figure title.
#
#   python src/plot_sphere.py --npz runs/sphere_1M_10ep/sphere_embeddings.npz --out_dir results/paper_figures
# ─────────────────────────────────────────────────────────────────────────────

from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

from analyze_run import COL_W, INK, MUTED

CMAP = plt.get_cmap("inferno")
VIEW = dict(elev=18, azim=-62)
KAPPA = 40.0          # vMF bandwidth, one masked word (≈ 9° kernel width)
KAPPA_GLOBAL = 60.0   # vMF bandwidth, pooled positions (≈ 7°: fine enough to separate many token groups)
MAX_POINTS = 4000     # outputs used for the density (a fixed random subset of larger sets); --max_points
N_KDE = 360           # density grid (upsampled to the render grid); --n_kde
N_RENDER = 900        # render grid of each sphere; --n
DPI = 600             # resolution of the rasterized spheres, PDF included; --dpi
GAMMA = 0.6           # color = density ** GAMMA: shows the tails of the density
PANELS = [("naive_tjepa", "Naive T-JEPA"), ("mse_topk", "T-JEPA MSE top-$k$"),
          ("energy_topk_K16b15", "Energy T-JEPA top-$k$")]


def unit(v):
    v = np.asarray(v, dtype=float)
    return v / np.linalg.norm(v, axis=-1, keepdims=True)


def view_dir():
    e, a = np.radians(VIEW["elev"]), np.radians(VIEW["azim"])
    return np.array([np.cos(e) * np.cos(a), np.cos(e) * np.sin(a), np.sin(e)])


def rotation(src, dst):
    """Rotation matrix taking unit vector src to unit vector dst (Rodrigues)."""
    v, c = np.cross(src, dst), float(src @ dst)
    if np.linalg.norm(v) < 1e-9:
        return np.eye(3) if c > 0 else -np.eye(3)
    k = np.array([[0, -v[2], v[1]], [v[2], 0, -v[0]], [-v[1], v[0], 0]])
    return np.eye(3) + k + k @ k / (1 + c)


def to_sphere(z_alt, samples):
    """(completions [M, 3], outputs [K, 3], centroid [3]) on the unit sphere, centroid facing the viewer
    and the first completion up-left of it."""
    basis = np.linalg.svd(z_alt, full_matrices=False)[2][:3]              # [3, D]
    alt, out = unit(z_alt @ basis.T), unit(samples @ basis.T)
    cen = unit(z_alt.mean(0) @ basis.T)
    R = rotation(cen, view_dir())
    alt, out, cen = alt @ R.T, out @ R.T, R @ cen
    up = unit(np.cross(np.cross(view_dir(), [0, 0, 1]), view_dir()))     # screen "up" on the sphere
    first = unit(alt[0] - (alt[0] @ cen) * cen)
    target = unit(up + 0.6 * np.cross(view_dir(), up))
    ang = np.arctan2(np.cross(first, target) @ cen, first @ target)
    c, s = np.cos(ang), np.sin(ang)
    k = np.array([[0, -cen[2], cen[1]], [cen[2], 0, -cen[0]], [-cen[1], cen[0], 0]])
    R2 = np.eye(3) + s * k + (1 - c) * k @ k                                # spin about the centroid
    return alt @ R2.T, out @ R2.T, cen


def shade(density, normals, levels=7):
    """Colormap of the density with soft iso-density lines, lit from the upper left (diffuse and a
    small specular highlight: a smooth, glossy sphere)."""
    d = (density / density.max()) ** GAMMA
    rgb = CMAP(0.1 + 0.88 * d)[..., :3]
    frac = d * levels
    line = np.exp(-((frac - np.round(frac)) / 0.07) ** 2) * (d > 0.05) * (d < 0.95)   # no dot at a peak
    if density.min() > 0.7 * density.max():          # nearly flat density: no lines, they would only
        line = 0 * line                              # trace sampling ripples of a few percent
    rgb = rgb * (1 - 0.7 * line[..., None])
    light = unit(view_dir() + np.array([-0.35, 0.2, 0.55]))
    rgb = rgb * (0.3 + 0.7 * np.clip(normals @ light, 0, 1)[..., None])
    spec = np.clip(normals @ unit(light + view_dir()), 0, 1) ** 400        # glossy surface: small, sharp,
    return np.clip(rgb + 0.15 * spec[..., None], 0, 1)                      # faint (not read as density)


def grid(n):
    u, v = np.linspace(0, 2 * np.pi, n), np.linspace(0, np.pi, n)
    pts = np.stack([np.outer(np.cos(u), np.sin(v)), np.outer(np.sin(u), np.sin(v)),
                    np.outer(np.ones_like(u), np.cos(v))], -1)
    return u, v, pts


def kde(points, outputs, kappa, chunk=1000):
    """vMF kernel density of `outputs` [K, 3] at `points` [..., 3]."""
    flat = points.reshape(-1, 3)
    d = np.zeros(len(flat))
    for s in range(0, len(outputs), chunk):
        d += np.exp(kappa * (flat @ outputs[s:s + chunk].T - 1)).sum(-1)
    return d.reshape(points.shape[:-1])


def most_varied(outputs, kappa, n_views=400, n=120):
    """The viewing direction whose visible hemisphere shows the most structure: mean magnitude of the
    surface gradient of the colored density (density ** GAMMA), weighted by how directly each point
    faces the viewer. Many lobes and iso-lines score high, a single peak on an empty sphere low. A
    rotation only: the data are unchanged."""
    u, v, pts = grid(n)                              # pts[i, j] at azimuth u[i], polar angle v[j]
    d = kde(pts, outputs, kappa)
    c = (d / d.max()) ** GAMMA
    dc_du, dc_dv = np.gradient(c, u, v)
    sin_v = np.clip(np.sin(v), 1e-3, None)[None, :]
    grad = np.sqrt((dc_du / sin_v) ** 2 + dc_dv ** 2).reshape(-1)
    area = np.broadcast_to(sin_v, c.shape).reshape(-1)          # surface element of the (u, v) grid
    k = np.arange(n_views) + 0.5                     # Fibonacci sphere of candidate views
    phi, z = np.pi * (1 + 5 ** 0.5) * k, 1 - 2 * k / n_views
    views = np.stack([np.sqrt(1 - z ** 2) * np.cos(phi), np.sqrt(1 - z ** 2) * np.sin(phi), z], -1)
    w = np.clip(views @ pts.reshape(-1, 3).T, 0, None) * area
    return views[((w * grad).sum(1) / w.sum(1)).argmax()]


def upsample(coarse, u0, v0, u1, v1):
    """Bilinear resampling of a density on the (u, v) grid."""
    rows = np.array([np.interp(v1, v0, r) for r in coarse])
    return np.array([np.interp(u1, u0, c) for c in rows.T]).T


def draw_sphere(ax, outputs, kappa, face_peak=False, n=None):
    rng, n_kde, n = np.random.default_rng(0), N_KDE, n or N_RENDER
    if len(outputs) > MAX_POINTS:
        outputs = outputs[rng.choice(len(outputs), MAX_POINTS, replace=False)]
    u0, v0, coarse_pts = grid(n_kde)
    if face_peak:                                   # turn the most varied hemisphere toward the viewer
        outputs = outputs @ rotation(most_varied(outputs, kappa), view_dir()).T
    u1, v1, pts = grid(n)
    density = upsample(kde(coarse_pts, outputs, kappa), u0, v0, u1, v1)
    ax.plot_surface(*pts.transpose(2, 0, 1), facecolors=shade(density, pts), rstride=1, cstride=1,
                    linewidth=0, antialiased=False, shade=False, rasterized=True)
    ax.view_init(**VIEW)
    ax.set_proj_type("ortho")
    for lim in (ax.set_xlim, ax.set_ylim, ax.set_zlim):   # equal ranges: a sphere, not an ellipsoid
        lim(-1, 1)
    ax.set_box_aspect((1, 1, 1), zoom=1.5)
    ax.set_axis_off()


def global_outputs(targets, outputs):
    """Outputs on the unit sphere: their directions in the targets' top-3 uncentered singular
    directions. Uncentered on purpose: the sphere is that of the layer-normalized targets and a point's
    place on it is its direction (cosine geometry), so a collapsed encoder, whose vectors share one
    direction, shows one spot; centering would blow its residual variation up to the whole sphere."""
    basis = np.linalg.svd(targets, full_matrices=False)[2][:3]
    return unit(outputs @ basis.T)


def lda_coords(targets, outputs, labels, min_class=50, reg=1e-3):
    """(targets, outputs) in the plane of the top two linear discriminant directions of the labels (POS
    tags) of the model's own targets, centered on the mean target and divided by the targets' RMS norm
    (the same for every model: layer-normalized targets), so that coordinates are comparable across
    models and a collapsed model, whose targets do not spread, sits at the origin."""
    keep = [c for c in np.unique(labels) if (labels == c).sum() >= min_class]
    mask = np.isin(labels, keep)
    T, y = targets[mask].astype(float), labels[mask]
    mu = T.mean(0)
    sw, sb = np.zeros((T.shape[1],) * 2), np.zeros((T.shape[1],) * 2)
    for c in keep:
        X = T[y == c]
        m = X.mean(0)
        sw += (X - m).T @ (X - m)
        sb += len(X) * np.outer(m - mu, m - mu)
    sw += reg * np.trace(sw) / len(sw) * np.eye(len(sw))
    evals, evecs = np.linalg.eig(np.linalg.solve(sw, sb))
    a, b = evecs[:, np.argsort(-evals.real)[:2]].real.T
    a = unit(a)
    b = unit(b - (b @ a) * a)
    basis = np.stack([a, b])
    norm = np.sqrt((targets.astype(float) ** 2).sum(1).mean())
    return ((targets - mu) @ basis.T) / norm, ((outputs.astype(float) - mu) @ basis.T) / norm


def shared_gain(coords):
    """RMS radius of the targets of the models whose targets spread (radius above 1% of the largest): a
    collapsed model, whose targets sit at the origin, would only shrink the gain, by an amount that depends on
    how many models are drawn. `coords`: {arm: (targets, outputs)} of lda_coords."""
    r2 = {a: (t ** 2).sum(1).mean() for a, (t, _) in coords.items()}
    top = max(r2.values())
    return float(np.sqrt(np.mean(np.concatenate([(t ** 2).sum(1) for a, (t, _) in coords.items()
                                                 if r2[a] > 1e-4 * top]))))


def lda_sphere(coords, gain):
    """Plane → sphere (gnomonic): (a, b) ↦ unit(gain, a, b). The origin, where a collapsed model sits,
    is one pole; `gain` is one constant shared by every model."""
    return unit(np.concatenate([np.full((len(coords), 1), gain), coords], 1))


def figure(points, out, kappa, face_peak=False):
    """Column width, nothing drawn on the spheres but the density; placement in inches, every 3-D axes
    square, so the spheres stay round. Three models: inverted triangle (two on top, one centered below,
    the color scale in the free corner beside it). Two models: side by side, larger and close together,
    no color scale (brighter = denser, said in the caption)."""
    panels = [(arm, title) for arm, title in PANELS if arm in points]
    W, S, title_h, pad = COL_W, 1.45, 0.24, 0.04
    if len(panels) == 3:
        S, title_h = W / 2, 0.1                     # two spheres fill the column width
        H = pad + S + title_h + S + title_h
        slots = [(0, H - title_h - S), (W - S, H - title_h - S), ((W - S) / 2, pad)]
    else:
        S, title_h = min(1.66, W / len(panels)), 0.1   # the 3-D axes leave a margin above the sphere
        H = pad + S + title_h
        slots = [(k * (W - S) / max(len(panels) - 1, 1), pad) for k in range(len(panels))]
    fig = plt.figure(figsize=(W, H))
    for (arm, title), (x0, y0) in zip(panels, slots):
        ax = fig.add_axes([x0 / W, y0 / H, S / W, S / H], projection="3d")
        draw_sphere(ax, points[arm], kappa, face_peak)
        fig.text((x0 + S / 2) / W, (y0 + S + title_h - 0.03) / H, title, ha="center", va="top", fontsize=8.5,
                 color=INK, fontweight="bold")
    if len(panels) == 3:                           # bottom-right corner, beside the lower sphere
        x, y0, h = (W + S) / 2 + 0.3, 0.35, 0.85
        cax = fig.add_axes([x / W, y0 / H, 0.07 / W, h / H])
        cb = fig.colorbar(plt.cm.ScalarMappable(cmap=CMAP), cax=cax, orientation="vertical")
        fig.text((x + 0.035) / W, (y0 + h + 0.04) / H, "high", ha="center", va="bottom", fontsize=7, color=MUTED)
        fig.text((x + 0.035) / W, (y0 - 0.04) / H, "low", ha="center", va="top", fontsize=7, color=MUTED)
        fig.text((x + 0.17) / W, (y0 + h / 2) / H, "density of outputs", ha="center", va="center",
                 fontsize=7, color=MUTED, rotation=90)
        cb.set_ticks([])
        cb.outline.set_visible(False)
    for ext in ("pdf", "png"):
        fig.savefig(out.with_suffix(f".{ext}"), dpi=DPI, facecolor="white")
    plt.close(fig)


def main():
    global MAX_POINTS, N_KDE, N_RENDER, DPI
    p = argparse.ArgumentParser()
    p.add_argument("--npz", required=True)
    p.add_argument("--out_dir", default="results/paper_figures")
    p.add_argument("--probes", nargs="*", default=None, help="default: every probe in the file")
    p.add_argument("--no_probes", action="store_true", help="only the pooled figure")
    p.add_argument("--kappa", type=float, default=KAPPA_GLOBAL, help="vMF bandwidth of the pooled figure")
    p.add_argument("--max_points", type=int, default=MAX_POINTS, help="outputs used for each density")
    p.add_argument("--n_kde", type=int, default=N_KDE, help="density grid size")
    p.add_argument("--n", type=int, default=N_RENDER, help="render grid of each sphere")
    p.add_argument("--dpi", type=int, default=DPI, help="resolution of the rasterized spheres, PDF included")
    p.add_argument("--arms", nargs="*", default=None, help="models to show (default: all three)")
    p.add_argument("--projection", choices=["svd", "lda"], default="svd",
                   help="pooled figure: top singular directions, or the directions separating the POS tags")
    args = p.parse_args()
    MAX_POINTS, N_KDE, N_RENDER, DPI = args.max_points, args.n_kde, args.n, args.dpi
    data = np.load(args.npz)
    out = Path(args.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    saved = []
    arms = [arm for arm, _ in PANELS if f"{arm}/global/targets" in data and (not args.arms or arm in args.arms)]
    if args.projection == "svd":
        pooled = {arm: global_outputs(data[f"{arm}/global/targets"], data[f"{arm}/global/outputs"]) for arm in arms}
    else:
        coords = {arm: lda_coords(data[f"{arm}/global/targets"], data[f"{arm}/global/outputs"], data["global/upos"])
                  for arm, _ in PANELS if f"{arm}/global/targets" in data}
        gain = shared_gain(coords)                     # every model in the file, drawn or not
        pooled = {arm: lda_sphere(coords[arm][1], gain) for arm in arms}
    if pooled:
        name = "fig_sphere_global" + ("_lda" if args.projection == "lda" else "")
        name += "" if len(arms) == len(PANELS) else "_" + "_".join(a.split("_")[0] for a in arms)
        figure(pooled, out / f"{name}.png", args.kappa, face_peak=True)
        saved.append(name)
    names = [] if args.no_probes else (args.probes or sorted({k.split("/")[1] for k in data.files
                                                              if k.startswith("probe/")}))
    for name in names:
        print(name, "|", str(data[f"probe/{name}/sentence"]), "|", ", ".join(map(str, data[f"probe/{name}/words"])))
        points = {arm: to_sphere(data[f"{arm}/{name}/z_alt"], data[f"{arm}/{name}/samples"])[1]
                  for arm, _ in PANELS if f"{arm}/{name}/z_alt" in data}
        figure(points, out / f"fig_sphere_{name}.png", KAPPA)
        saved.append(f"fig_sphere_{name}")
    print(f"saved in {out}: " + ", ".join(f"{n}.{{pdf,png}}" for n in saved))

if __name__ == "__main__":
    main()
