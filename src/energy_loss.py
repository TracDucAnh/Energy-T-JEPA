# energy_loss.py
# ─────────────────────────────────────────────────────────────────────────────
# Objectives for Energy T-JEPA.
#   • energy_score : strictly proper scoring rule, replaces the squared error
#                    (proposal eq. 5 / estimator eq. 8). beta=2 recovers MSE.
# ─────────────────────────────────────────────────────────────────────────────

from __future__ import annotations

import torch


def _rms_dist(u: torch.Tensor, eps: float) -> torch.Tensor:
    """Smoothed RMS distance sqrt(‖u‖²/D + eps).

    Dividing by D only rescales the score by a positive constant (strict
    propriety is kept) and makes its magnitude independent of the hidden size.
    """
    return (u.pow(2).mean(dim=-1) + eps).sqrt()


def energy_score(samples: torch.Tensor, target: torch.Tensor,
                 beta: float = 1.0, eps: float = 1e-6) -> dict:
    """
    Unbiased energy-score estimator (eq. 8), averaged over target tokens.

        ES = 1/K Σ_k d(ẑ_k, z*)^β  −  1/(2K(K−1)) Σ_{k≠l} d(ẑ_k, ẑ_l)^β

    Parameters
    ----------
    samples : [K, N, D]  K predictor samples for N masked tokens (K = 1 only for a
                         deterministic point predictor)
    target  : [N, D]     observed target representation z*

    Returns
    -------
    dict(score, attraction, pair)
        attraction = E d(X, z*)^β     (pull samples to the target)
        pair       = E d(X, X')^β     (sample dispersion; 0 ⇒ predictor ignores ε)
    """
    K = samples.shape[0]
    attraction = _rms_dist(samples - target.unsqueeze(0), eps).pow(beta).mean(0)   # [N]
    if K == 1:
        # Only valid for a DETERMINISTIC predictor (point mass δ_ŷ): X = X' a.s., so the pair
        # term is exactly 0 and ES_β reduces to ‖ŷ − z‖^β (β = 2: squared error).
        pair = torch.zeros_like(attraction)
    else:
        i, j = torch.triu_indices(K, K, offset=1, device=samples.device)
        pair = _rms_dist(samples[i] - samples[j], eps).pow(beta).mean(0)            # [N]
    score = attraction - 0.5 * pair
    return dict(score=score.mean(), attraction=attraction.mean(), pair=pair.mean())

