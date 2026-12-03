# plot_sphere_video.py
# ─────────────────────────────────────────────────────────────────────────────
# The three spheres of the sphere figure (plot_sphere.py) — Naive T-JEPA, T-JEPA MSE top-k, Energy T-JEPA
# top-k — drifting through black space on the figure-eight orbit of the three-body problem (Chenciner and
# Montgomery: three equal masses chasing each other on one closed curve), as a seamless loop: an MP4 and a
# smaller GIF for the README.
#
# Same data and density as the paper figure: POS-balanced LDA projection with one gain shared by the three
# models (lda_coords, lda_sphere), von Mises-Fisher kernel density (kappa 100) of the predictor outputs,
# color = density ** GAMMA with soft iso-density lines. The density is computed once per model on the whole
# sphere (a longitude × latitude texture). The orbit is integrated numerically (RK4, G = m = 1) over one
# period and seen in perspective by a camera looking down on the orbital plane (elevation 30°, azimuth -60°,
# the default 3-D view of matplotlib): far spheres are smaller and occluded, no traces are drawn. The LDA map
# puts every output on one hemisphere (lda_sphere: a gnomonic map around a pole); each sphere swings ±100°
# about the vertical axis around that pole facing the camera, so its colored side turns away now and then
# and comes back; it is lit from the upper left in camera space, so the shadow stays put. Spheres are rendered at 2× and downsampled (anti-aliased edges). Needs ffmpeg.
#
#   python src/plot_sphere_video.py --npz modal_runs/results/sphere_1M_10ep/sphere_embeddings_pos.npz
#   → results/paper_figures/sphere_video/threebody.{mp4,gif}
# ─────────────────────────────────────────────────────────────────────────────

from __future__ import annotations

import argparse
import subprocess
import tempfile
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont

from plot_sphere import CMAP, GAMMA, PANELS, kde, lda_coords, lda_sphere, rotation, unit

ELEV = np.radians(18)
FONTS = Path(__file__).resolve().parent.parent / "fonts"


# ── density texture and one sphere ────────────────────────────────────────────

def texture(outputs, kappa, n_u, n_v):
    """Density on a longitude (n_u, periodic) × colatitude (n_v) grid, normalized to its maximum."""
    u = np.linspace(0, 2 * np.pi, n_u, endpoint=False)
    v = np.linspace(0, np.pi, n_v)
    pts = np.stack([np.outer(np.cos(u), np.sin(v)), np.outer(np.sin(u), np.sin(v)),
                    np.outer(np.ones_like(u), np.cos(v))], -1)
    d = kde(pts, outputs, kappa)
    return d / d.max()


def lookup(tex, p):
    """Bilinear lookup of the texture at unit vectors p [..., 3]."""
    n_u, n_v = tex.shape
    fu = (np.arctan2(p[..., 1], p[..., 0]) % (2 * np.pi)) / (2 * np.pi) * n_u
    fv = np.arccos(np.clip(p[..., 2], -1, 1)) / np.pi * (n_v - 1)
    i0, j0 = np.floor(fu).astype(int), np.clip(np.floor(fv).astype(int), 0, n_v - 2)
    a, b = fu - i0, fv - j0
    i0 %= n_u
    i1 = (i0 + 1) % n_u
    return ((1 - a) * (1 - b) * tex[i0, j0] + a * (1 - b) * tex[i1, j0]
            + (1 - a) * b * tex[i0, j0 + 1] + a * b * tex[i1, j0 + 1])


def camera(elev=ELEV):
    """Columns: screen right, screen up and toward-the-viewer, in world coordinates (viewer at azimuth 0,
    elevation `elev`, world z up)."""
    d = np.array([np.cos(elev), 0, np.sin(elev)])
    right = unit(np.cross([0, 0, 1], d))
    return np.stack([right, np.cross(d, right), d], 1)


def sphere_rgba(tex, yaw, elev, size, roll=0.0, levels=7):
    """RGBA image [size, size, 4] of one sphere seen from azimuth yaw and elevation elev, its surface turned by
    roll about the line of sight (the lighting does not turn); alpha is the disk with a one-pixel soft edge,
    plus a faint violet rim glow outside it."""
    y, x = np.mgrid[1.08:-1.08:size * 1j, -1.08:1.08:size * 1j]
    r2 = x ** 2 + y ** 2
    r = np.sqrt(r2)
    n_cam = np.stack([x, y, np.sqrt(np.clip(1 - r2, 0, 1))], -1)
    c, s = np.cos(yaw), np.sin(yaw)
    cr, sr = np.cos(roll), np.sin(roll)
    n_tex = n_cam @ np.array([[cr, -sr, 0], [sr, cr, 0], [0, 0, 1]])  # surface turned about the line of sight
    p = n_tex @ (np.array([[c, -s, 0], [s, c, 0], [0, 0, 1]]) @ camera(elev)).T
    dens = lookup(tex, p) ** GAMMA
    rgb = CMAP(0.1 + 0.88 * dens)[..., :3]
    frac = dens * levels
    line = np.exp(-((frac - np.round(frac)) / 0.07) ** 2) * (dens > 0.05) * (dens < 0.95)
    rgb = rgb * (1 - 0.7 * line[..., None])
    light = unit(np.array([-0.40, 0.45, 0.80]))                        # upper left, in camera space
    lambert = np.clip(n_cam @ light, 0, 1)
    spec = np.clip(n_cam @ unit(light + np.array([0, 0, 1])), 0, 1) ** 60
    rgb = rgb * (0.22 + 0.85 * lambert ** 0.85)[..., None] + 0.18 * spec[..., None]
    rim = np.clip((r - 0.9) / 0.1, 0, 1) ** 2 * (r < 1) * np.clip(0.35 + lambert, 0, 1)
    rgb = rgb + 0.35 * rim[..., None] * np.array([.6, .7, 1.0])
    disk = np.clip((1 - r) * size / 2.2, 0, 1)                         # soft 1-pixel edge
    glow = np.exp(-np.clip(r - 1, 0, None) / 0.03) * (r >= 1)
    alpha = np.clip(disk + 0.55 * glow, 0, 1)
    color = np.where((r < 1)[..., None], np.clip(rgb, 0, 1), np.array([.55, .45, 1.0]))
    return np.dstack([color, alpha])


# ── the figure-eight orbit ────────────────────────────────────────────────────

def figure_eight(n_frames, substeps=40):
    """Positions [n_frames, 3, 2] of the figure-eight three-body orbit over one period (G = m = 1), RK4."""
    x1, v3 = np.array([0.97000436, -0.24308753]), np.array([-0.93240737, -0.86473146])
    pos, vel = np.array([x1, -x1, [0, 0]], float), np.array([-v3 / 2, -v3 / 2, v3], float)

    def acc(p):
        d = p[None] - p[:, None]                                       # d[i, j] = p_j - p_i
        r3 = np.linalg.norm(d, axis=-1) ** 3 + np.eye(3)
        return (d / r3[..., None]).sum(1)

    period, out = 6.32591398, []
    dt = period / (n_frames * substeps)
    for _ in range(n_frames):
        out.append(pos.copy())
        for _ in range(substeps):
            k1x, k1v = vel, acc(pos)
            k2x, k2v = vel + dt / 2 * k1v, acc(pos + dt / 2 * k1x)
            k3x, k3v = vel + dt / 2 * k2v, acc(pos + dt / 2 * k2x)
            k4x, k4v = vel + dt * k3v, acc(pos + dt * k3x)
            pos = pos + dt / 6 * (k1x + 2 * k2x + 2 * k3x + k4x)
            vel = vel + dt / 6 * (k1v + 2 * k2v + 2 * k3v + k4v)
    return np.array(out)


VIEW_ELEV, VIEW_AZIM, CAM_DIST = np.radians(30), np.radians(-60), 5.0   # matplotlib's default 3-D view
BOX = np.array([[-1.4, 1.4], [-0.75, 0.75], [-0.55, 0.55]])          # the 3-D grid around the orbit (z = 0)
GRID_STEP = 0.25


def project(p, elev=VIEW_ELEV, azim=VIEW_AZIM, cam_dist=CAM_DIST):
    """World positions [..., 3] → (screen x, screen y, scale, depth) for a camera at elevation elev and
    azimuth azim looking at the origin from distance cam_dist (perspective)."""
    d = np.array([np.cos(elev) * np.cos(azim), np.cos(elev) * np.sin(azim), np.sin(elev)])   # toward viewer
    right = unit(np.cross([0, 0, 1], d))
    up = np.cross(d, right)
    depth = p @ d
    scale = cam_dist / (cam_dist - depth)
    return (p @ right) * scale, (p @ up) * scale, scale, depth


def grid_segments():
    """3-D segments of the grid as in a matplotlib 3-D axes: the three back panes (floor and the two walls
    away from the camera) with grid lines, and their outer edges. Returns (panes, lines, edges)."""
    (x0, x1), (y0, y1), (z0, z1) = BOX
    d = np.array([np.cos(VIEW_ELEV) * np.cos(VIEW_AZIM), np.cos(VIEW_ELEV) * np.sin(VIEW_AZIM), np.sin(VIEW_ELEV)])
    xb = x0 if d[0] > 0 else x1                                        # back wall in x
    yb = y0 if d[1] > 0 else y1                                        # back wall in y
    zb = z0 if d[2] > 0 else z1                                        # floor
    ticks = lambda a, b: np.arange(np.ceil(a / GRID_STEP), np.floor(b / GRID_STEP) + 1) * GRID_STEP  # noqa: E731
    panes = [[(x0, y0, zb), (x1, y0, zb), (x1, y1, zb), (x0, y1, zb)],
             [(xb, y0, z0), (xb, y1, z0), (xb, y1, z1), (xb, y0, z1)],
             [(x0, yb, z0), (x1, yb, z0), (x1, yb, z1), (x0, yb, z1)]]
    lines = ([((x, y0, zb), (x, y1, zb)) for x in ticks(x0, x1)] + [((x0, y, zb), (x1, y, zb)) for y in ticks(y0, y1)]
             + [((xb, y, z0), (xb, y, z1)) for y in ticks(y0, y1)] + [((xb, y0, z), (xb, y1, z)) for z in ticks(z0, z1)]
             + [((x, yb, z0), (x, yb, z1)) for x in ticks(x0, x1)] + [((x0, yb, z), (x1, yb, z)) for z in ticks(z0, z1)])
    edges = [e for pane in panes for e in zip(pane, pane[1:] + pane[:1])]
    return panes, lines, edges


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--npz", required=True, help="sphere_embeddings.py output (--source ud: POS tags)")
    p.add_argument("--out_dir", default="results/paper_figures/sphere_video")
    p.add_argument("--kappa", type=float, default=100.0, help="vMF bandwidth (the paper figure: 100)")
    p.add_argument("--max_points", type=int, default=20000, help="outputs used for each density")
    p.add_argument("--seconds", type=float, default=20.0, help="one orbit (the loop)")
    p.add_argument("--fps", type=int, default=30)
    p.add_argument("--width", type=int, default=1280)
    p.add_argument("--height", type=int, default=720)
    p.add_argument("--gif_width", type=int, default=640, help="README GIF (12 fps)")
    args = p.parse_args()
    data = np.load(args.npz)
    out = Path(args.out_dir)
    out.mkdir(parents=True, exist_ok=True)

    # density textures, as in the figure
    arms = [arm for arm, _ in PANELS if f"{arm}/global/targets" in data]
    titles = dict(PANELS)
    coords = {arm: lda_coords(data[f"{arm}/global/targets"], data[f"{arm}/global/outputs"], data["global/upos"])
              for arm in arms}
    gain = np.sqrt(np.mean(np.concatenate([(t ** 2).sum(1) for t, _ in coords.values()])))   # shared
    rng, tex = np.random.default_rng(0), {}
    for arm in arms:
        pts = lda_sphere(coords[arm][1], gain)
        if len(pts) > args.max_points:
            pts = pts[rng.choice(len(pts), args.max_points, replace=False)]
        pts = pts @ rotation(np.array([1.0, 0, 0]), camera()[:, 2]).T   # the LDA pole faces the camera
        tex[arm] = texture(pts, args.kappa, 720, 360)
        print(f"{arm}: density done")

    # orbit and layout
    n = int(args.seconds * args.fps)
    orbit = figure_eight(n)
    W, H = args.width, args.height
    radius = 0.26
    sx, sy, sc, depth = project(np.concatenate([orbit, np.zeros(orbit.shape[:-1] + (1,))], -1))
    # fit the grid box, every sphere and its two label lines inside the frame
    lab = 34                                                           # label height below a sphere (px)
    corners = np.array([[x, y, z] for x in BOX[0] for y in BOX[1] for z in BOX[2]])
    bx, by, _, _ = project(corners)
    left, right = min(bx.min(), (sx - 1.08 * radius * sc).min()), max(bx.max(), (sx + 1.08 * radius * sc).max())
    top, bottom = max(by.max(), (sy + 1.08 * radius * sc).max()), min(by.min(), (sy - 1.08 * radius * sc).min())
    unit_px = min((W - 40) / (right - left), (H - lab - 30) / (top - bottom))
    ox, oy = W / 2 - unit_px * (left + right) / 2, (H - lab) / 2 + unit_px * (top + bottom) / 2

    def screen(p3):
        x, y, _, _ = project(np.asarray(p3, float))
        return ox + unit_px * x, oy - unit_px * y

    cx, cy = ox + unit_px * sx, oy - unit_px * sy
    # the grid is static: drawn once at 2× and downsampled (anti-aliased lines)
    panes, lines, edges = grid_segments()
    big = Image.new("RGB", (2 * W, 2 * H), (0, 0, 0))
    g = ImageDraw.Draw(big)
    for pane in panes:
        g.polygon([tuple(2 * np.array(screen(q))) for q in pane], fill=(13, 13, 18))
    for a, b in lines:
        g.line([tuple(2 * np.array(screen(a))), tuple(2 * np.array(screen(b)))], fill=(58, 58, 70), width=2)
    for a, b in edges:
        g.line([tuple(2 * np.array(screen(a))), tuple(2 * np.array(screen(b)))], fill=(120, 120, 135), width=3)
    background = big.resize((W, H), Image.LANCZOS)
    def load(name, size):                                           # Times New Roman if present (fonts/)
        f = FONTS / name
        return ImageFont.truetype(str(f), size) if f.exists() else ImageFont.load_default()
    font = load("Times New Roman Bold.ttf", 21)
    phases = [0.0, 2.1, 4.2]

    with tempfile.TemporaryDirectory() as tmp:
        for k in range(n):
            t = 2 * np.pi * k / n
            canvas = background.copy()
            draw = ImageDraw.Draw(canvas)
            for b in np.argsort(depth[k]):                              # far to near: occlusion
                arm, ph = arms[b], phases[b]
                d_px = int(2 * radius * unit_px * sc[k, b])
                img = sphere_rgba(tex[arm], np.radians(100) * np.sin(t + ph),   # swings ±100°: the colored side
                                  ELEV + np.radians(10) * np.sin(2 * t + ph),     # turns away now and then
                                  2 * int(d_px * 1.08))
                tile = Image.fromarray((img * 255).astype(np.uint8), "RGBA").resize((int(d_px * 1.08),) * 2,
                                                                                    Image.LANCZOS)
                x0, y0 = int(cx[k, b] - tile.width / 2), int(cy[k, b] - tile.height / 2)
                canvas.paste(tile, (x0, y0), tile)
                fade = int(255 * np.clip(0.55 + 0.45 * sc[k, b] / sc.max(), 0, 1))   # far labels dimmer
                text = titles[arm].replace("$k$", "k")
                tw = draw.textlength(text, font=font)
                draw.text((cx[k, b] - tw / 2, y0 + tile.height + 2), text, font=font, fill=(fade,) * 3)
            canvas.save(f"{tmp}/f{k:04d}.png")
        src = ["-framerate", str(args.fps), "-i", f"{tmp}/f%04d.png"]
        subprocess.run(["ffmpeg", "-y", "-loglevel", "error", *src, "-c:v", "libx264", "-pix_fmt", "yuv420p",
                        "-crf", "20", "-movflags", "+faststart", "-map_metadata", "-1",
                        str(out / "threebody.mp4")], check=True)
        subprocess.run(["ffmpeg", "-y", "-loglevel", "error", *src, "-vf",
                        f"fps=12,scale={args.gif_width}:-1:flags=lanczos,split[a][b];"
                        "[a]palettegen=stats_mode=full[p];[b][p]paletteuse=dither=sierra2_4a",
                        "-loop", "0", str(out / "threebody.gif")], check=True)
    print(f"→ {out}/threebody.{{mp4,gif}}")


if __name__ == "__main__":
    main()
