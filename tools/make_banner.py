# make_banner.py — header banner of the anonymous release (README.md)
# ─────────────────────────────────────────────────────────────────────────────
# A procedural deep-space background (blue and magenta nebula filaments, a star field, bright stars with
# diffraction spikes), the paper title and thesis in white Times New Roman, and the three spheres of the sphere
# figure (Naive T-JEPA → T-JEPA MSE top-k → Energy T-JEPA top-k) as glowing bodies, cut from its PDF with a
# circular mask. Stays in tools/ (not released); the PNG is copied to assets/ by tools/anonymize.sh.
#
#   python tools/make_banner.py               # → results/paper_figures/banner.png
#   python tools/make_banner.py 5 /tmp/b.png  # another background seed, another output
# ─────────────────────────────────────────────────────────────────────────────

import subprocess
import sys
import tempfile
from pathlib import Path

import matplotlib
import numpy as np
from matplotlib import font_manager
from matplotlib import patheffects as pe
from matplotlib.patches import FancyArrowPatch
from PIL import Image

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
SPHERE_PDF = ROOT / "results/paper_figures/figures_pos/fig_sphere_global_lda.pdf"
OUT = ROOT / "results/paper_figures/banner.png"
SEED = 8                                          # background (nebula and stars)
W, H, DPI = 3000, 870, 200
D, CY = 450, 492                                    # sphere diameter and centre height (pixels)
XS = [W / 2 - 1030, W / 2, W / 2 + 1030]            # sphere centres: the row spans the width
BLUE, MAGENTA, VIOLET = np.array([.25, .45, 1.0]), np.array([1.0, .25, .62]), np.array([.55, .30, 1.0])


def fonts():
    for f in (ROOT / "fonts").glob("Times New Roman*.ttf"):
        font_manager.fontManager.addfont(str(f))
    plt.rcParams.update({"font.family": "Times New Roman", "mathtext.fontset": "custom",
                         "mathtext.rm": "Times New Roman", "mathtext.it": "Times New Roman:italic",
                         "mathtext.bf": "Times New Roman:bold"})


def spheres():
    """The three disks of the sphere figure as RGBA arrays: Naive, MSE top-k, Energy top-k."""
    with tempfile.TemporaryDirectory() as d:
        subprocess.run(["pdftoppm", "-r", "900", "-png", "-singlefile", str(SPHERE_PDF), f"{d}/s"], check=True)
        im = np.asarray(Image.open(f"{d}/s.png").convert("RGB"))
    h, w, _ = im.shape
    nonwhite = im.astype(int).sum(-1) < 720
    # layout of the figure: Naive top left, MSE top right, Energy bottom centre (colour bar on the right)
    windows = [(0, .50, .045, .49), (.50, 1.0, .045, .49), (.255, .765, .54, 1.0)]
    out = []
    for fx0, fx1, fy0, fy1 in windows:
        x0, x1, y0, y1 = int(fx0 * w), int(fx1 * w), int(fy0 * h), int(fy1 * h)
        m = nonwhite[y0:y1, x0:x1]
        cols, rows = np.where(m.mean(0) > 0.02)[0], np.where(m.mean(1) > 0.02)[0]
        cx0, cy0 = x0 + cols.min(), y0 + rows.min()
        n = min(cols.max() - cols.min(), rows.max() - rows.min()) + 1
        disk = im[cy0:cy0 + n, cx0:cx0 + n].astype(float) / 255
        yy, xx = np.mgrid[:n, :n]
        r = np.hypot(xx - (n - 1) / 2, yy - (n - 1) / 2) / (n / 2)
        alpha = np.clip((0.995 - r) / 0.01, 0, 1)                  # soft 1-pixel edge, no white rim
        rim = np.clip((r - 0.86) / 0.13, 0, 1) ** 2 * (r < 1)       # thin atmospheric rim light
        lum = disk.mean(-1, keepdims=True)
        disk = np.clip(lum + 1.25 * (disk - lum), 0, 1) ** 0.9            # a little more saturation, brighter
        # 3-D shading: light from the upper left, Lambert term on the sphere normal, limb darkening, a soft
        # specular highlight; the lower-right hemisphere falls into shadow
        nx, ny = (xx - (n - 1) / 2) / (n / 2), (yy - (n - 1) / 2) / (n / 2)
        nz = np.sqrt(np.clip(1 - nx ** 2 - ny ** 2, 0, 1))
        light = np.array([-0.42, -0.50, 0.76]) / np.linalg.norm([-0.42, -0.50, 0.76])
        lambert = np.clip(nx * light[0] + ny * light[1] + nz * light[2], 0, 1)
        half = (light + np.array([0, 0, 1])) / np.linalg.norm(light + np.array([0, 0, 1]))
        spec = np.clip(nx * half[0] + ny * half[1] + nz * half[2], 0, 1) ** 40
        shade = (0.24 + 0.86 * lambert ** 0.8) * (0.62 + 0.38 * nz ** 0.5)
        disk = disk * shade[..., None] + 0.28 * spec[..., None]
        lit = np.clip(0.35 + lambert, 0, 1)                            # rim light stronger on the lit side
        disk = disk + 0.45 * (rim * lit)[..., None] * np.array([.60, .75, 1.0])
        out.append(np.dstack([np.clip(disk, 0, 1), alpha]))
    return out


def noise(h, w, rng, slope):
    """Fractal noise: white noise filtered by 1 / f^slope, normalized to zero mean, unit std."""
    fy, fx = np.fft.fftfreq(h)[:, None], np.fft.fftfreq(w)[None, :]
    f = np.hypot(fx, fy)
    f[0, 0] = 1
    n = np.fft.ifft2(np.fft.fft2(rng.normal(size=(h, w))) / f ** slope).real
    return (n - n.mean()) / n.std()


def blur(a, sigma):
    """Gaussian blur of a 2-D array (FFT)."""
    fy, fx = np.fft.fftfreq(a.shape[0])[:, None], np.fft.fftfreq(a.shape[1])[None, :]
    return np.fft.ifft2(np.fft.fft2(a) * np.exp(-2 * (np.pi * sigma) ** 2 * (fx ** 2 + fy ** 2))).real


def upsample(a):
    """Bicubic resize to (W, H); bicubic overshoot can go below 0, which the nebula must not."""
    return np.clip(np.asarray(Image.fromarray(a.astype(np.float32), mode="F").resize((W, H), Image.BICUBIC)), 0, None)


def space(rng):
    """RGB image of the background, values in [0, 1]."""
    h, w = H // 2, W // 2
    y, x = np.mgrid[0:1:h * 1j, 0:1:w * 1j]
    # deep space: indigo to violet, darker at the top where the title sits
    base = (np.array([.003, .002, .012]) * (1 - x[..., None]) + np.array([.010, .003, .020]) * x[..., None])
    # where the nebula lives: a broad band through the spheres, plus clouds; faint behind the title
    band = np.exp(-((y - 0.56) / 0.34) ** 2) * (0.75 + 0.25 * np.clip(noise(h, w, rng, 2.0), -2, 2) / 2)
    band *= np.clip((y - 0.05) / 0.40, 0.15, 1)
    cloud_b = np.exp(0.45 * np.clip(noise(h, w, rng, 2.3), -3, 2.2)) / 1.5   # smooth glowing clouds, no hot spots
    cloud_m = np.exp(0.45 * np.clip(noise(h, w, rng, 2.3), -3, 2.2)) / 1.5
    fil_b = np.clip(1 - np.abs(noise(h, w, rng, 1.75)), 0, None) ** 6               # ridged noise: soft filaments
    fil_m = np.clip(1 - np.abs(noise(h, w, rng, 1.85)), 0, None) ** 8
    # large-scale structure above (half resolution); fine detail below at full resolution: a dusty texture
    # and thin wisps that live inside the clouds and filaments, as in real nebula images
    base, band, cloud_b, cloud_m, fil_b, fil_m = (
        np.dstack([upsample(base[..., c]) for c in range(3)]), *map(upsample, (band, cloud_b, cloud_m, fil_b, fil_m)))
    det_b, det_m = noise(H, W, rng, 1.5), noise(H, W, rng, 1.55)       # mid frequencies: turbulent, not grainy
    tex_b, tex_m = np.exp(0.55 * det_b) / 1.2, np.exp(0.55 * det_m) / 1.2
    wisp_b, wisp_m = np.clip(1 - np.abs(det_b), 0, None) ** 8, np.clip(1 - np.abs(det_m), 0, None) ** 9
    neb = (0.09 * (cloud_b * tex_b)[..., None] * BLUE + 0.08 * (cloud_m * tex_m)[..., None] * MAGENTA
           + 0.55 * (fil_b * cloud_b * tex_b)[..., None] * BLUE + 0.50 * (fil_m * cloud_m * tex_m)[..., None] * MAGENTA
           + 0.40 * (wisp_b * fil_b)[..., None] * np.array([.55, .75, 1.0])
           + 0.35 * (wisp_m * fil_m)[..., None] * np.array([1.0, .55, .85]))
    neb = (2.8 * neb) ** 1.3                                           # dark gaps, bright structure
    inten = neb.max(-1, keepdims=True) + 1e-6                          # soft cap on intensity, hue kept:
    neb = neb / inten * 1.2 * (1 - np.exp(-inten / 1.2))               # gradients survive, nothing blows out
    neb = neb + 0.55 * np.clip(np.dstack([blur(neb[..., c], 22) for c in range(3)]), 0, None)   # bloom: glow
    img = base + band[..., None] * neb
    # star clusters: extra faint stars where the nebula is bright
    dens = (band[..., None] * neb).max(-1).ravel() ** 2
    pick = rng.choice(dens.size, 2600, p=dens / dens.sum())
    cluster = (pick % W + rng.uniform(-.5, .5, pick.size), pick // W + rng.uniform(-.5, .5, pick.size))
    # a dark moat around each sphere, outside its glow, so the nebula never competes with it
    yy, xx = np.mgrid[0:H, 0:W]
    for cx in XS:
        r = np.hypot(xx - cx, yy - CY) / (D / 2)
        img *= (1 - 0.6 * np.exp(-((r - 1.25) / 0.35) ** 2) * (r > 1))[..., None]
    # glow behind each sphere
    for cx in XS:
        r = np.hypot(xx - cx, yy - CY) / (D / 2)
        out = np.clip(r - 1, 0, None)
        img += np.exp(-out ** 2 / 0.05)[..., None] * (r > 0.9)[..., None] * 0.55 * VIOLET
        img += np.exp(-out / 0.035)[..., None] * (r > 0.97)[..., None] * 0.65 * np.array([.55, .70, 1.0])
    # star field: many faint stars, a few bright ones with diffraction spikes
    n = 5200
    sx, sy = rng.uniform(0, W, n), rng.uniform(0, H, n)
    sb = rng.pareto(2.4, n) * 0.16 + 0.04
    tint = np.where(rng.random(n)[:, None] < 0.75, np.ones(3), np.where(rng.random(n)[:, None] < 0.5,
                    np.array([.75, .85, 1.0]), np.array([1.0, .80, .90])))
    for x0, y0, b, c in zip(sx, sy, sb, tint):
        xi, yi, rad = int(x0), int(y0), 3
        ys, xs_ = slice(max(yi - rad, 0), min(yi + rad + 1, H)), slice(max(xi - rad, 0), min(xi + rad + 1, W))
        gy, gx = np.mgrid[ys, xs_]
        img[ys, xs_] += (min(b, 1.6) * np.exp(-((gx - x0) ** 2 + (gy - y0) ** 2) / 1.1))[..., None] * c
    for x0, y0, b in zip(*cluster, rng.pareto(3.0, len(cluster[0])) * 0.10 + 0.05):
        xi, yi = int(x0), int(y0)
        ys, xs_ = slice(max(yi - 2, 0), min(yi + 3, H)), slice(max(xi - 2, 0), min(xi + 3, W))
        gy, gx = np.mgrid[ys, xs_]
        img[ys, xs_] += (min(b, 0.9) * np.exp(-((gx - x0) ** 2 + (gy - y0) ** 2) / 0.8))[..., None]
    for _ in range(34):
        x0, y0 = rng.uniform(0, W), rng.uniform(0, H)
        if any(abs(x0 - cx) < D * 0.62 and abs(y0 - CY) < D * 0.62 for cx in XS) or abs(y0 - 140) < 90 and abs(x0 - W / 2) < 820:
            continue                                               # no spikes on the spheres
        b, L, rad = rng.uniform(0.3, 1.0), rng.uniform(8, 32), 55
        ys, xs_ = slice(max(int(y0) - rad, 0), min(int(y0) + rad, H)), slice(max(int(x0) - rad, 0), min(int(x0) + rad, W))
        gy, gx = np.mgrid[ys, xs_]
        dx, dy = gx - x0, gy - y0
        core = np.exp(-(dx ** 2 + dy ** 2) / 6)
        spikes = (np.exp(-np.abs(dx) / L) * np.exp(-dy ** 2 / 0.9) + np.exp(-np.abs(dy) / L) * np.exp(-dx ** 2 / 0.9))
        d1, d2 = (dx + dy) / np.sqrt(2), (dx - dy) / np.sqrt(2)
        diag = 0.35 * (np.exp(-np.abs(d1) / (L / 2.5)) * np.exp(-d2 ** 2 / 0.7)
                       + np.exp(-np.abs(d2) / (L / 2.5)) * np.exp(-d1 ** 2 / 0.7))
        halo = 0.12 * np.exp(-(dx ** 2 + dy ** 2) / 300)
        img[ys, xs_] += (b * (core + 0.9 * spikes + diag + halo))[..., None] * np.array([.92, .95, 1.0])
    # vignette, then a soft tone curve so bright stars saturate gracefully
    v = np.clip(1 - 0.55 * (((xx / W - 0.5) * 1.6) ** 2 + ((yy / H - 0.5) * 1.4) ** 2), 0.25, 1)
    return (1 - np.exp(-1.7 * np.clip(img * v[..., None], 0, None))) ** 1.12


def main():
    fonts()
    seed = int(sys.argv[1]) if len(sys.argv) > 1 else SEED
    out = Path(sys.argv[2]) if len(sys.argv) > 2 else OUT
    rng = np.random.default_rng(seed)
    fig = plt.figure(figsize=(W / DPI, H / DPI), dpi=DPI)
    ax = fig.add_axes((0, 0, 1, 1))
    ax.set_xlim(0, W)
    ax.set_ylim(H, 0)
    ax.axis("off")
    ax.imshow(space(rng), extent=(0, W, H, 0), zorder=0, interpolation="bilinear")

    shadow = [pe.withStroke(linewidth=6, foreground=(0.02, 0.0, 0.08, 0.55))]
    white = dict(color="white", ha="center", va="center", zorder=6, path_effects=shadow)
    ax.text(W / 2, 92, "Energy T-JEPA", fontsize=44, fontweight="bold", **white)
    ax.text(W / 2, 188, "Predict the distribution of what is missing, not its centroid", fontsize=18,
            style="italic", **white)

    labels = ["Naive T-JEPA", "T-JEPA MSE top-$k$", "Energy T-JEPA top-$k$"]
    notes = ["collapses to a point", "pulled toward the centroid", "keeps the spread of the completions"]
    for img, x, lab, note in zip(spheres(), XS, labels, notes):
        ax.imshow(img, extent=(x - D / 2, x + D / 2, CY + D / 2, CY - D / 2), zorder=4, interpolation="lanczos")
        ax.text(x, CY + D / 2 + 48, lab, fontsize=18, fontweight="bold", **white)
        ax.text(x, CY + D / 2 + 104, note, fontsize=13, style="italic", alpha=0.9, **white)
    fixes = ["average the teacher's\ntop-$k$ layers\n(fixes the encoder)",
             "energy score:\nsample the completions\n(fixes the predictor)"]
    for x0, x1, fix in zip(XS[:-1], XS[1:], fixes):
        a, b = x0 + D / 2 + 40, x1 - D / 2 - 40
        ax.add_patch(FancyArrowPatch((a, CY), (b, CY), arrowstyle="-|>", mutation_scale=26, lw=2.6,
                                     color="white", alpha=0.92, zorder=5,
                                     path_effects=[pe.withStroke(linewidth=7, foreground=(0.05, 0, 0.15, 0.5))]))
        ax.text((a + b) / 2, CY - 88, fix, fontsize=13, linespacing=1.2, alpha=0.95, **white)

    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=DPI)
    print(f"→ {out}")


if __name__ == "__main__":
    main()
