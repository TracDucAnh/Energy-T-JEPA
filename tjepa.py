# tjepa.py
# ─────────────────────────────────────────────────────────────────────────────
# Energy T-JEPA: BERT-base context encoder, target encoder, and a small noisy
# BERT predictor trained with the energy score.
#
# Two anti-collapse settings (proposal §4):
#   • "ema"    : EMA target encoder + normalized multi-layer targets (data2vec)
#   • "sigreg" : one shared encoder (no EMA, no stop-grad) + SIGReg on the
#                target marginal (LeJEPA)
# ─────────────────────────────────────────────────────────────────────────────

from __future__ import annotations

import copy

import torch
import torch.nn as nn
import torch.nn.functional as F
from transformers import BertConfig, BertModel

from energy_loss import energy_score, sigreg


def build_bert_base_config(max_length: int = 128) -> BertConfig:
    return BertConfig(
        vocab_size=30522, hidden_size=768, num_hidden_layers=12,
        num_attention_heads=12, intermediate_size=3072, hidden_act="gelu",
        hidden_dropout_prob=0.1, attention_probs_dropout_prob=0.1,
        max_position_embeddings=max_length, type_vocab_size=2,
        initializer_range=0.02, layer_norm_eps=1e-12, pad_token_id=0,
        attn_implementation="sdpa",
    )


def build_encoder(max_length: int = 128) -> BertModel:
    return BertModel(build_bert_base_config(max_length), add_pooling_layer=False)


# ══════════════════════════════════════════════════════════════════════════════
# Predictor with a noise channel ε  →  emits samples, not a point
# ══════════════════════════════════════════════════════════════════════════════

class NoisyPredictor(nn.Module):
    """Narrow BERT predictor D → d → D with per-token Gaussian noise injected at the input."""

    def __init__(self, input_dim=768, predictor_dim=384, num_heads=6, num_layers=4,
                 ffn_dim=1536, noise_dim=384, max_length=128, dropout=0.0):
        super().__init__()
        self.noise_dim = noise_dim
        self.input_proj = nn.Linear(input_dim, predictor_dim)
        self.noise_proj = nn.Linear(noise_dim, predictor_dim)
        self.output_proj = nn.Linear(predictor_dim, input_dim)
        config = BertConfig(
            vocab_size=1, hidden_size=predictor_dim, num_hidden_layers=num_layers,
            num_attention_heads=num_heads, intermediate_size=ffn_dim, hidden_act="gelu",
            hidden_dropout_prob=dropout, attention_probs_dropout_prob=dropout,
            max_position_embeddings=max_length, type_vocab_size=2,
            initializer_range=0.02, layer_norm_eps=1e-12, pad_token_id=0,
            attn_implementation="sdpa",
        )
        self.bert = BertModel(config, add_pooling_layer=False)

    def forward(self, hidden, attention_mask, num_samples: int) -> torch.Tensor:
        """hidden [B, L, D] → K samples [K, B, L, D] (one noise draw ε_k per sample)."""
        B, L, _ = hidden.shape
        x = self.input_proj(hidden).repeat(num_samples, 1, 1)                  # [K·B, L, d]
        eps = torch.randn(num_samples * B, L, self.noise_dim, device=x.device, dtype=x.dtype)
        x = x + self.noise_proj(eps)
        x = self.bert(inputs_embeds=x, attention_mask=attention_mask.repeat(num_samples, 1),
                      return_dict=True).last_hidden_state
        return self.output_proj(x).view(num_samples, B, L, -1)


# ══════════════════════════════════════════════════════════════════════════════
# Energy T-JEPA
# ══════════════════════════════════════════════════════════════════════════════

class EnergyTJEPA(nn.Module):

    def __init__(self, anti_collapse="ema", max_length=128,
                 predictor_dim=384, predictor_layers=4, predictor_heads=6,
                 predictor_ffn_dim=1536, noise_dim=384, predictor_dropout=0.0,
                 target_top_k=8,
                 beta=1.0, num_samples=4, eps=1e-6,
                 sigreg_lambda=0.05, sigreg_slices=256, sigreg_max_tokens=8192):
        super().__init__()
        if anti_collapse not in ("ema", "sigreg"):
            raise ValueError(f"anti_collapse must be 'ema' or 'sigreg', got {anti_collapse!r}")
        self.anti_collapse = anti_collapse
        self.use_ema = anti_collapse == "ema"
        self.target_top_k = target_top_k
        self.beta, self.num_samples, self.eps = beta, num_samples, eps
        self.sigreg_lambda = sigreg_lambda
        self.sigreg_slices = sigreg_slices
        self.sigreg_max_tokens = sigreg_max_tokens

        self.context_encoder = build_encoder(max_length)
        self.hidden_dim = self.context_encoder.config.hidden_size
        if self.use_ema:
            self.target_encoder = copy.deepcopy(self.context_encoder)
            self.target_encoder.requires_grad_(False)
        else:
            self.target_encoder = None

        self.predictor = NoisyPredictor(
            input_dim=self.hidden_dim, predictor_dim=predictor_dim,
            num_heads=predictor_heads, num_layers=predictor_layers,
            ffn_dim=predictor_ffn_dim, noise_dim=noise_dim,
            max_length=max_length, dropout=predictor_dropout,
        )

    # ── encoders ──────────────────────────────────────────────────────────────

    def train(self, mode: bool = True):
        super().train(mode)
        if self.target_encoder is not None:
            self.target_encoder.eval()   # teacher never uses dropout
        return self

    def backbone(self, which: str = "target") -> BertModel:
        """Encoder used for downstream evaluation (in 'sigreg' both names are the same model)."""
        if which == "target" and self.use_ema:
            return self.target_encoder
        return self.context_encoder

    @torch.no_grad()
    def update_target_encoder(self, tau: float):
        """EMA: θ̄ ← τ·θ̄ + (1−τ)·θ."""
        tgt = list(self.target_encoder.parameters())
        ctx = list(self.context_encoder.parameters())
        torch._foreach_lerp_(tgt, ctx, 1.0 - tau)

    def _ema_targets(self, input_ids, attention_mask) -> torch.Tensor:
        """data2vec-style target: mean of the top-k layer outputs, each layer-normed, then normed again."""
        with torch.no_grad():
            hs = self.target_encoder(input_ids=input_ids, attention_mask=attention_mask,
                                     output_hidden_states=True, return_dict=True).hidden_states
            layers = hs[-self.target_top_k:]
            z = sum(F.layer_norm(h.float(), h.shape[-1:]) for h in layers) / len(layers)
            return F.layer_norm(z, z.shape[-1:])

    @torch.no_grad()
    def encode_targets(self, input_ids, attention_mask) -> torch.Tensor:
        """Loss-space target representation of the clean sentence [B, L, D]."""
        if self.use_ema:
            return self._ema_targets(input_ids, attention_mask)
        return self.context_encoder(input_ids=input_ids, attention_mask=attention_mask,
                                    return_dict=True).last_hidden_state

    # ── forward ───────────────────────────────────────────────────────────────

    def forward(self, batch: dict) -> dict:
        """
        batch: input_ids, masked_input_ids, attention_mask [B, L]; span_mask [B, L] bool.
        Returns the training loss plus detached diagnostics.
        """
        ids, masked = batch["input_ids"], batch["masked_input_ids"]
        attn, span = batch["attention_mask"], batch["span_mask"]

        if self.use_ema:
            ctx = self.context_encoder(input_ids=masked, attention_mask=attn,
                                       return_dict=True).last_hidden_state
            tgt = self._ema_targets(ids, attn)
        else:
            # Shared encoder, gradients flow through the target (LeJEPA: no stop-grad).
            both = self.context_encoder(input_ids=torch.cat([masked, ids]),
                                        attention_mask=torch.cat([attn, attn]),
                                        return_dict=True).last_hidden_state
            ctx, tgt = both.chunk(2)

        preds = self.predictor(ctx, attn, self.num_samples)          # [K, B, L, D]
        samples = preds[:, span].float()                             # [K, N, D]
        target = tgt[span].float()                                   # [N, D]
        es = energy_score(samples, target, beta=self.beta, eps=self.eps)

        out = dict(
            energy_score=es["score"],
            attraction=es["attraction"].detach(),
            pair=es["pair"].detach(),
            pred_cos=F.cosine_similarity(samples.mean(0), target, dim=-1).mean().detach(),
            target_std=target.std(dim=0).mean().detach(),
        )

        loss = es["score"]
        if not self.use_ema:
            z = tgt[attn.bool()].float()
            if z.shape[0] > self.sigreg_max_tokens:
                z = z[torch.randperm(z.shape[0], device=z.device)[: self.sigreg_max_tokens]]
            sig = sigreg(z, num_slices=self.sigreg_slices)
            loss = (1.0 - self.sigreg_lambda) * loss + self.sigreg_lambda * sig
            out["sigreg"] = sig.detach()

        out["loss"] = loss
        out["energy_score"] = out["energy_score"].detach()
        return out
