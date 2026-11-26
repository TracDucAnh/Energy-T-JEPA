# diagnostics.py
# ─────────────────────────────────────────────────────────────────────────────
# Collapse diagnostics, computed in eval mode on a FIXED set of validation
# sentences with FIXED masks and predictor noise, so curves are comparable
# over time and across the two settings.
#
#   eff_rank / norm_rank / pr : spectrum of the token (or sentence) covariance
#   std   : mean per-dim std of L2-normalized embeddings × √D
#           (≈1 isotropic, →0 complete collapse)
#   cos   : mean cosine between random pairs (→1 complete collapse)
#   disp_ratio = E d(X,X')^β / E d(X,z*)^β   (→0 predictor ignores ε,
#                ≈1 calibrated sample spread)
# ─────────────────────────────────────────────────────────────────────────────

from __future__ import annotations

from collections import defaultdict
from contextlib import nullcontext

import torch
import torch.nn.functional as F


LOSS_KEYS = ("loss", "energy_score", "attraction", "pair", "pred_cos", "target_std",
             "es_b1", "es_b2", "attraction_b1", "pair_b1", "mlm_acc",
             "mlm_loss", "sbo_loss", "sbo_acc", "latent_loss",              # SpanBERT, BootBERT
             "disc_loss", "disc_acc", "replaced_frac",                     # ELECTRA
             "inv_loss", "var_loss", "cov_loss", "on_diag", "off_diag")     # VICReg, Barlow Twins


def _ratios(stats: dict, prefix: str) -> dict:
    """Dispersion ratios, for models whose loss has energy-score terms (T-JEPA family)."""
    if f"{prefix}/pair" in stats:
        stats[f"{prefix}/disp_ratio"] = stats[f"{prefix}/pair"] / max(stats[f"{prefix}/attraction"], 1e-12)
        stats[f"{prefix}/disp_b1"] = stats[f"{prefix}/pair_b1"] / max(stats[f"{prefix}/attraction_b1"], 1e-12)
    return stats


@torch.no_grad()
def compute_effective_rank(z: torch.Tensor) -> dict:
    """exp(entropy of the covariance spectrum), its value / D, and the participation ratio."""
    z = z.float()
    z = z - z.mean(dim=0, keepdim=True)
    cov = (z.T @ z) / max(z.shape[0] - 1, 1)
    eig = torch.linalg.eigvalsh(cov).clamp(min=0.0)
    total = eig.sum()
    D = z.shape[1]
    if total < 1e-12:
        return dict(eff_rank=1.0, norm_rank=1.0 / D, pr=1.0)
    p = eig / total
    p = p[p > 1e-12]
    eff = float(torch.exp(-(p * p.log()).sum()))
    return dict(eff_rank=eff, norm_rank=eff / D, pr=float(total ** 2 / (eig ** 2).sum()))


@torch.no_grad()
def collapse_stats(z: torch.Tensor, prefix: str) -> dict:
    z = z.float()
    D = z.shape[1]
    zn = F.normalize(z, dim=-1)
    perm = torch.randperm(z.shape[0], device=z.device)
    stats = {f"{prefix}/{k}": v for k, v in compute_effective_rank(z).items()}
    stats[f"{prefix}/std"] = float(zn.std(dim=0).mean() * D ** 0.5)
    stats[f"{prefix}/cos"] = float((zn * zn[perm]).sum(-1).mean())
    stats[f"{prefix}/norm"] = float(z.norm(dim=-1).mean())
    return stats


def _autocast(device, amp_dtype):
    if amp_dtype is None:
        return nullcontext()
    return torch.autocast(device_type=torch.device(device).type, dtype=amp_dtype)


def _to(batch, device):
    return {k: v.to(device, non_blocking=True) for k, v in batch.items()}


def _fixed_rng(device):
    devices = [torch.device(device)] if torch.device(device).type == "cuda" else []
    return torch.random.fork_rng(devices=devices)


def _mean_pool(h, attn):
    m = attn.unsqueeze(-1).to(h.dtype)
    return (h * m).sum(1) / m.sum(1).clamp(min=1.0)


@torch.no_grad()
def run_diagnostics(model, batches: list[dict], device, amp_dtype=torch.bfloat16,
                    eval_encoder: str = "target") -> dict:
    """Eval-mode loss terms + collapse statistics on fixed batches (target / context stats for JEPA models)."""
    was_training = model.training
    has_targets = hasattr(model, "encode_targets")
    model.eval()
    sums, n = defaultdict(float), 0
    tgt_tok, feat_tok, ctx_tok, sent = [], [], [], []
    backbone = model.backbone(eval_encoder)

    with _fixed_rng(device):
        torch.manual_seed(0)
        for b in batches:
            b = _to(b, device)
            ids, attn = b["input_ids"], b["attention_mask"]
            valid = attn.bool()
            with _autocast(device, amp_dtype):
                out = model(b)
                if has_targets:
                    tgt_tok.append(model.encode_targets(ids, attn).float()[valid])
                h = backbone(input_ids=ids, attention_mask=attn).last_hidden_state.float()
                if model.use_ema:
                    c = model.context_encoder(input_ids=ids, attention_mask=attn).last_hidden_state.float()
                    ctx_tok.append(c[valid])
            for k in LOSS_KEYS:
                if k in out:
                    sums[k] += float(out[k])
            n += 1
            feat_tok.append(h[valid])
            sent.append(_mean_pool(h, attn))

        stats = _ratios({f"diag/{k}": v / n for k, v in sums.items()}, "diag")
        if tgt_tok:
            stats.update(collapse_stats(torch.cat(tgt_tok), "target_tok"))   # what the predictor regresses on
        stats.update(collapse_stats(torch.cat(feat_tok), "backbone_tok"))   # downstream features
        stats.update(collapse_stats(torch.cat(sent), "backbone_sent"))
        if ctx_tok:
            stats.update(collapse_stats(torch.cat(ctx_tok), "context_tok"))

    model.train(was_training)
    return stats


@torch.no_grad()
def evaluate_val_loss(model, loader, device, amp_dtype=torch.bfloat16) -> dict:
    """Mean eval-mode loss terms over the validation loader (fixed masks and noise)."""
    was_training = model.training
    model.eval()
    if hasattr(loader.collate_fn, "_rng"):
        loader.collate_fn._rng = None          # same masks at every evaluation
    sums, n = defaultdict(float), 0
    with _fixed_rng(device):
        torch.manual_seed(0)
        for b in loader:
            with _autocast(device, amp_dtype):
                out = model(_to(b, device))
            for k in LOSS_KEYS:
                if k in out:
                    sums[k] += float(out[k])
            n += 1
    model.train(was_training)
    return _ratios({f"val/{k}": v / max(n, 1) for k, v in sums.items()}, "val")
