# mechanism.py
# ─────────────────────────────────────────────────────────────────────────────
# Oracle-free mechanism metrics, the same for text and images (docs/IMAGE_EXPERIMENT.md, section 5).
# With layer-normed targets ‖z‖² = D, so E‖Z‖² = ‖μ‖² + tr Cov(Z | c): the squared-error optimum μ is
# shorter than the targets by exactly what the context leaves open.
#
#   shrink       M1  1 − ‖ŷ‖² / ‖z*‖²  of the predictor mean ŷ = mean_k ẑ_k  ≈ tr Cov(Z | c) / D
#   fvu          M2  E‖ŷ − z*‖² / E‖z* − z̄‖²   fraction of target variance left unexplained
#   spread       M3  mean pairwise d(ẑ_k, ẑ_l) / mean d(z*_i, z*_j) over unrelated positions
#                    (width of the predictive distribution; 0 for a point predictor)
#   spread_err   M4  Spearman between per-position spread and per-position error d(ŷ, z*)
#                    (do the samples widen where the prediction is hard?)
#   norm_ratio       mean ‖ŷ‖ / ‖z*‖;  sample_norm  mean ‖ẑ_k‖ / ‖z*‖
#
#   python src/mechanism.py text  --ckpt runs/full_metric_10M/mse_topk/last.pt --data_dir data/c4_sentences_10M
#   python src/mechanism.py image --run_dir runs/image_in1k/img_mse            # params-ijepa.yaml + jepa-latest
#   (both append one JSON line to --out, default results/mechanism.jsonl)
# ─────────────────────────────────────────────────────────────────────────────

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import torch


def _rms(u: torch.Tensor) -> torch.Tensor:
    return u.pow(2).mean(-1).sqrt()


def _rank(x: torch.Tensor) -> torch.Tensor:
    return x.argsort().argsort().float()


@torch.no_grad()
def mechanism_stats(samples: torch.Tensor, target: torch.Tensor, seed: int = 0) -> dict:
    """samples [K, N, D] (K = 1 for a point predictor), target [N, D]; float tensors."""
    samples, target = samples.float(), target.float()
    K, N, _ = samples.shape
    mean = samples.mean(0)
    t2 = target.pow(2).sum(-1)
    g = torch.Generator(device="cpu").manual_seed(seed)
    perm = torch.randperm(N, generator=g).to(target.device)
    ref = _rms(target - target[perm]).mean()                                    # unrelated positions
    out = dict(
        n=N, K=K,
        shrink=float(1 - (mean.pow(2).sum(-1) / t2).mean()),
        fvu=float((mean - target).pow(2).sum(-1).mean() / (target - target.mean(0)).pow(2).sum(-1).mean()),
        norm_ratio=float((mean.norm(dim=-1) / target.norm(dim=-1)).mean()),
        sample_norm=float((samples.norm(dim=-1) / target.norm(dim=-1)).mean()),
        spread=0.0, spread_err=float("nan"),
    )
    if K > 1:
        per_pos = torch.zeros(N, device=samples.device)
        for a in range(K):                                  # pair by pair: [K, K, N, D] would not fit
            for b in range(a + 1, K):
                per_pos += _rms(samples[a] - samples[b])
        per_pos /= K * (K - 1) / 2                                                # [N]
        err = _rms(mean - target)
        out["spread"] = float(per_pos.mean() / ref)
        rs, re = _rank(per_pos), _rank(err)
        out["spread_err"] = float(torch.corrcoef(torch.stack([rs, re]))[0, 1])
    return out


# ── text checkpoints (repository models) ──────────────────────────────────────

def text_samples(ckpt: Path, data_dir: str, n: int, batch_size: int, num_samples: int | None, device):
    from transformers import BertTokenizerFast
    from data import fixed_batches
    from pretrain import build_model, collate_kwargs
    c = torch.load(ckpt, map_location="cpu", weights_only=False)
    cfg = c["cfg"]
    model = build_model(cfg, "ema")
    model.load_state_dict(c["model"])
    model.eval().to(device)
    if num_samples and model.num_samples > 1:   # point predictors stay at K = 1
        model.num_samples = num_samples
    tok = BertTokenizerFast.from_pretrained(cfg["data"]["tokenizer"])
    S, T = [], []
    torch.manual_seed(0)
    for b in fixed_batches(data_dir, "val", n, batch_size, **collate_kwargs(cfg, tok)):
        b = {k: v.to(device) if torch.is_tensor(v) else v for k, v in b.items()}
        ids, attn, span = b["input_ids"], b["attention_mask"], b["span_mask"]
        with torch.autocast(device.type, dtype=torch.bfloat16, enabled=device.type == "cuda"):
            S.append(model.predict_samples(b["masked_input_ids"], attn, span).float())
            T.append(model.encode_targets(ids, attn)[span].float())
    return torch.cat(S, 1), torch.cat(T, 0)


# ── image checkpoints (src/image, I-JEPA) ─────────────────────────────────────

def image_samples(run_dir: Path, n: int, batch_size: int, num_samples: int | None, device):
    import yaml
    import torch.nn.functional as F
    sys.path.insert(0, str(Path(__file__).parent / "image"))
    from src.helper import init_model
    from src.masks.multiblock import MaskCollator
    from src.masks.utils import apply_masks
    from torchvision import transforms as tv
    from torchvision.datasets import ImageFolder
    args = yaml.safe_load((run_dir / "params-ijepa.yaml").read_text())
    meta, mask, data, loss = args["meta"], args["mask"], args["data"], args.get("loss", {})
    energy = loss.get("objective", "smooth_l1") == "energy"
    K = (num_samples or loss.get("num_samples", 16)) if energy else 1
    enc, pred = init_model(device, mask["patch_size"], meta["model_name"], data["crop_size"], meta["pred_depth"],
                           meta["pred_emb_dim"], loss.get("noise_dim", meta["pred_emb_dim"]) if energy else 0)
    ck = torch.load(run_dir / f"{args['logging']['write_tag']}-latest.pth.tar", map_location="cpu")
    strip = lambda sd: {k.removeprefix("module."): v for k, v in sd.items()}  # noqa: E731
    enc.load_state_dict(strip(ck["encoder"]))
    pred.load_state_dict(strip(ck["predictor"]))
    tgt = init_model(device, mask["patch_size"], meta["model_name"], data["crop_size"], meta["pred_depth"],
                     meta["pred_emb_dim"])[0]
    tgt.load_state_dict(strip(ck["target_encoder"]))
    for m in (enc, pred, tgt):
        m.eval()
    collator = MaskCollator(input_size=data["crop_size"], patch_size=mask["patch_size"],
                            pred_mask_scale=mask["pred_mask_scale"], enc_mask_scale=mask["enc_mask_scale"],
                            aspect_ratio=mask["aspect_ratio"], nenc=mask["num_enc_masks"],
                            npred=mask["num_pred_masks"], allow_overlap=mask["allow_overlap"],
                            min_keep=mask["min_keep"])
    transform = tv.Compose([tv.Resize(256), tv.CenterCrop(data["crop_size"]), tv.ToTensor(),   # deterministic
                            tv.Normalize((0.485, 0.456, 0.406), (0.229, 0.224, 0.225))])
    val = ImageFolder(str(Path(data["root_path"]) / data["image_folder"] / "val"), transform=transform)
    g = torch.Generator().manual_seed(0)
    idx = torch.randperm(len(val), generator=g)[:n].tolist()
    loader = torch.utils.data.DataLoader(torch.utils.data.Subset(val, idx), batch_size=batch_size,
                                         collate_fn=collator, num_workers=8)
    S, T = [], []
    torch.manual_seed(0)
    with torch.no_grad():
        for udata, m_enc, m_pred in loader:
            imgs = udata[0].to(device)
            m_enc = [m.to(device) for m in m_enc]
            m_pred = [m.to(device) for m in m_pred]
            with torch.autocast(device.type, dtype=torch.bfloat16, enabled=device.type == "cuda"):
                h = tgt(imgs)
                h = apply_masks(F.layer_norm(h, (h.size(-1),)), m_pred)
                z = pred(enc(imgs, m_enc), m_enc, m_pred, num_samples=K)
            z = z.float().view(-1, K, *z.shape[1:]).transpose(0, 1)
            S.append(z.reshape(K, -1, z.size(-1)))
            T.append(h.float().reshape(-1, h.size(-1)))
    return torch.cat(S, 1), torch.cat(T, 0)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("modality", choices=["text", "image"])
    p.add_argument("--ckpt", help="text: last.pt of a run")
    p.add_argument("--data_dir", help="text: the corpus of the run (its val split)")
    p.add_argument("--run_dir", help="image: run folder with params-ijepa.yaml and the latest checkpoint")
    p.add_argument("--n", type=int, default=None,
                   help="sentences (text, default 2048) or validation images (image, default 512)")
    p.add_argument("--batch_size", type=int, default=64)
    p.add_argument("--num_samples", type=int, default=None, help="K for energy models (default: the run's)")
    p.add_argument("--out", default="results/mechanism.jsonl")
    args = p.parse_args()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    args.n = args.n or (2048 if args.modality == "text" else 512)
    if args.modality == "text":
        s, t = text_samples(Path(args.ckpt), args.data_dir, args.n, args.batch_size, args.num_samples, device)
        name = Path(args.ckpt).parent.name
    else:
        s, t = image_samples(Path(args.run_dir), args.n, args.batch_size, args.num_samples, device)
        name = Path(args.run_dir).name
    row = dict(modality=args.modality, arm=name, **mechanism_stats(s, t))
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    with open(args.out, "a") as f:
        f.write(json.dumps(row) + "\n")
    print(json.dumps(row, indent=1))


if __name__ == "__main__":
    main()
