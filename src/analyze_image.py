# analyze_image.py
# ─────────────────────────────────────────────────────────────────────────────
# Report of the image experiment (docs/IMAGE_EXPERIMENT.md): results/image_in1k/report_image.md.
#   1. frozen evaluation per arm (top-1, mean ± sd over head seeds)
#   2. paired tests on the 50k validation images (seed 0): energy vs MSE at every block scale, smooth L1 vs
#      MSE at the default scale; exact McNemar, Holm; Δ with paired bootstrap 95% CI
#   3. H1: equivalence (TOST) of energy and MSE on the linear probe at the default scale, margin ±0.5 points
#      (90% bootstrap CI inside the margin)
#   4. H2: mechanism metrics of text and image runs side by side (mechanism.jsonl)
#   5. H3: dose-response over the block scale (realized masked patches, shrink, spread, Δ linear)
#
#   python src/analyze_image.py --res_dir results/image_in1k --run_dir runs/image_in1k
# ─────────────────────────────────────────────────────────────────────────────

from __future__ import annotations

import argparse
import csv
import json
from collections import defaultdict
from pathlib import Path

import numpy as np

from paired_test import holm, mcnemar_exact, paired_bootstrap

SCALES = {"": "0.15–0.20", "_s30": "0.25–0.30", "_s40": "0.35–0.40"}
EVALS = ["linear", "low1", "knn"]
MARGIN = 0.5


def read_jsonl(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()] if path.exists() else []


def compare(run_dir: Path, a: str, b: str, ev: str) -> dict | None:
    """b − a on per-image correctness (head seed 0)."""
    fa, fb = run_dir / a / f"correct_{ev}_s0.npy", run_dir / b / f"correct_{ev}_s0.npy"
    if not (fa.exists() and fb.exists()):
        return None
    ca, cb = np.load(fa), np.load(fb)
    d = 100 * (cb.mean() - ca.mean())
    boot = 100 * paired_bootstrap(lambda i: cb[i].mean() - ca[i].mean(), len(ca))
    return dict(a=a, b=b, eval=ev, delta=d, ci95=np.percentile(boot, [2.5, 97.5]),
                ci90=np.percentile(boot, [5, 95]),
                p=mcnemar_exact(int((cb & ~ca).sum()), int((ca & ~cb).sum())))


def masked_patches(run_dir: Path, arm: str) -> float | None:
    """Mean patches per target block over training (the I-JEPA CSV log, column mask-B)."""
    f = run_dir / arm / "jepa_r0.csv"
    if not f.exists():
        return None
    with open(f) as fh:
        vals = [float(r["mask-B"]) for r in csv.DictReader(fh)]
    return float(np.mean(vals)) if vals else None


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--res_dir", default="results/image_in1k")
    p.add_argument("--run_dir", default="runs/image_in1k")
    args = p.parse_args()
    res, run = Path(args.res_dir), Path(args.run_dir)
    L = ["# Image experiment", "", "ViT-S/16, ImageNet-1K, I-JEPA masking; docs/IMAGE_EXPERIMENT.md.", ""]

    # 1. frozen evaluation
    probe = defaultdict(list)
    for r in read_jsonl(res / "probe.jsonl"):
        probe[(r["arm"], r["eval"])].append(r["top1"])
    arms = sorted({a for a, _ in probe})
    L += ["## 1. Frozen evaluation (top-1, mean ± sd over head seeds)", "",
          "| arm | " + " | ".join(EVALS) + " |", "|---|" + "---:|" * len(EVALS)]
    for a in arms:
        cells = [f"{np.mean(v):.2f} ± {np.std(v, ddof=1) if len(v) > 1 else 0:.2f}" if (v := probe.get((a, e)))
                 else "–" for e in EVALS]
        L.append(f"| `{a}` | " + " | ".join(cells) + " |")

    # 2. paired tests
    rows = []
    for suf in SCALES:
        for ev in EVALS:
            rows.append(compare(run, f"img_mse{suf}", f"img_energy{suf}", ev))
    for ev in EVALS:
        rows.append(compare(run, "img_mse", "img_sl1", ev))
    rows = [r for r in rows if r]
    for r, ph in zip(rows, holm([r["p"] for r in rows])):
        r["p_holm"] = ph
    L += ["", f"## 2. Paired tests (head seed 0, 50k validation images; Holm over {len(rows)} tests)", "",
          "Δ = second − first, top-1 points.", "",
          "| first | second | eval | Δ [95% CI] | p | p (Holm) |", "|---|---|---|---|---|---|"]
    for r in rows:
        L.append(f"| `{r['a']}` | `{r['b']}` | {r['eval']} | {r['delta']:+.2f} [{r['ci95'][0]:+.2f}, "
                 f"{r['ci95'][1]:+.2f}] | {r['p']:.3g} | {r['p_holm']:.3g} |")

    # 3. H1 equivalence
    h1 = next((r for r in rows if r["a"] == "img_mse" and r["b"] == "img_energy" and r["eval"] == "linear"), None)
    L += ["", f"## 3. H1: equivalence of energy and MSE (linear probe, default scale, margin ±{MARGIN})", ""]
    if h1:
        lo, hi = h1["ci90"]
        verdict = ("equivalent" if -MARGIN < lo and hi < MARGIN else
                   "energy better" if lo > 0 else "energy worse" if hi < 0 else "inconclusive")
        L.append(f"Δ = {h1['delta']:+.2f}, 90% CI [{lo:+.2f}, {hi:+.2f}] → **{verdict}**.")
    else:
        L.append("not available yet")

    # 4. H2 mechanism
    mech = read_jsonl(res / "mechanism.jsonl")
    L += ["", "## 4. H2: mechanism metrics (text and image, same definitions; src/mechanism.py)", "",
          "| modality | arm | K | shrink (M1) | fvu (M2) | spread (M3) | spread–error ρ (M4) | ‖ŷ‖/‖z*‖ |",
          "|---|---|---:|---:|---:|---:|---:|---:|"]
    for r in mech:
        L.append(f"| {r['modality']} | `{r['arm']}` | {r['K']} | {r['shrink']:.3f} | {r['fvu']:.3f} | "
                 f"{r['spread']:.3f} | {r['spread_err']:.3f} | {r['norm_ratio']:.3f} |")

    # 5. H3 dose-response
    m = {r["arm"]: r for r in mech if r["modality"] == "image"}
    L += ["", "## 5. H3: dose-response over the target-block scale", "",
          "| block scale | patches per block | shrink (MSE) | spread (energy) | Δ linear (energy − MSE) |",
          "|---|---:|---:|---:|---|"]
    for suf, scale in SCALES.items():
        mse, en = f"img_mse{suf}", f"img_energy{suf}"
        r = next((x for x in rows if x["a"] == mse and x["b"] == en and x["eval"] == "linear"), None)
        mp = masked_patches(run, mse)
        patches = f"{mp:.1f}" if mp else "–"
        shrink = f"{m[mse]['shrink']:.3f}" if mse in m else "–"
        spread = f"{m[en]['spread']:.3f}" if en in m else "–"
        delta = f"{r['delta']:+.2f} [{r['ci95'][0]:+.2f}, {r['ci95'][1]:+.2f}]" if r else "–"
        L.append(f"| {scale} | {patches} | {shrink} | {spread} | {delta} |")

    out = res / "report_image.md"
    out.write_text("\n".join(L) + "\n")
    print(f"→ {out}")


if __name__ == "__main__":
    main()
