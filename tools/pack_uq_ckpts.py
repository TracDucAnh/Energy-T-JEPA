# pack_uq_ckpts.py
# ─────────────────────────────────────────────────────────────────────────────
# Packs the epoch-50 checkpoints of the 1M seed runs (run_ablation_extra.sh, arms <arm>_seed<n>) for
# uncertainty.py (UNCERTAINTY.md, section 8): weights and config only (no optimizer state, ~0.4–0.9 GB each),
# named <arm>_seed<n>.pt with the arm names of uncertainty.py, as modal_runs/app.py::uncertainty --seed <n> reads.
# Run from the repository root on the machine that holds the checkpoints:
#
#   python tools/pack_uq_ckpts.py                       # seeds 1 and 2 → runs/full_metric_1M/ckpt_1M_ep50_uq
#   modal volume put energy-tjepa runs/full_metric_1M/ckpt_1M_ep50_uq/energy_topk_K16b15_seed1.pt \
#       runs/full_metric_1M/ckpt_1M_ep50_uq/        # (each file, or the whole folder with --force)
# ─────────────────────────────────────────────────────────────────────────────

import argparse
from pathlib import Path

import torch
import yaml

ARMS = {"energy_K16_beta1.5": "energy_topk_K16b15", "mse_topk": "mse_topk", "d2v": "d2v", "bert_mlm": "bert_mlm"}


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--src", default="runs/ablation_extra_1M")
    p.add_argument("--out", default="runs/full_metric_1M/ckpt_1M_ep50_uq")
    p.add_argument("--seeds", type=int, nargs="+", default=[1, 2])
    p.add_argument("--epoch", type=int, default=50)
    args = p.parse_args()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    for seed in args.seeds:
        for src_arm, arm in ARMS.items():
            path = Path(args.src) / f"{src_arm}_seed{seed}" / "last.pt"
            if not path.exists():
                print(f"missing: {path}")
                continue
            c = torch.load(path, map_location="cpu", weights_only=False)
            if c["epoch"] != args.epoch or c["cfg"].get("seed") != seed:
                raise SystemExit(f"{path}: epoch {c['epoch']}, seed {c['cfg'].get('seed')} (expected {args.epoch}, {seed})")
            c["cfg"]["loss"].pop("infonce_temperature", None)   # setting of a removed objective
            dst = out / f"{arm}_seed{seed}.pt"
            torch.save(dict(model=c["model"], epoch=c["epoch"], step=c["step"], cfg=c["cfg"]), dst)
            (out / f"{arm}_seed{seed}_config.yaml").write_text(yaml.safe_dump(c["cfg"], sort_keys=False))
            print(f"{path} → {dst} ({dst.stat().st_size / 1e9:.2f} GB, step {c['step']})")


if __name__ == "__main__":
    main()
