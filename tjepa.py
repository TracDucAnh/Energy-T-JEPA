# tjepa.py
# ─────────────────────────────────────────────────────────────────────────────
# Energy T-JEPA: BERT-base context encoder, target encoder, and a small noisy
# BERT predictor trained with the energy score.
#
# Default (proposal): context = "with_mask_tokens" — the context encoder reads the
# sentence with the target spans replaced by [MASK], and the predictor maps its
# states (+ latent ε) at the masked positions to the targets; target = "data2vec"
# — mean of the top-k layer-normed layers of the EMA encoder on the full sentence.
# Close to data2vec, but with a transformer predictor, a latent ε and the energy score.
#
# Ablation toward I-JEPA: context = "visible_only" (no token attends to the target
# spans, so z_C = f_θ(x_C); the predictor is queried by a learned mask token +
# position and gets ε only there); target = "last_layer" (+ parameter-free LN, as
# in I-JEPA) or "last_layer_raw". In a 3-epoch pilot this variant collapsed
# completely within 500 steps under both MSE and the energy score.
#
# Two anti-collapse settings (proposal §4):
#   • "ema"    : EMA target encoder + stop-grad
#   • "sigreg" : one shared encoder (no EMA, no stop-grad); targets use the same
#                recipe, computed in eval mode (no dropout) with gradient, and
#                λ·SIGReg pushes their marginal toward N(0, I) (LeJEPA)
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
    """Narrow BERT predictor D → d → D with per-token Gaussian noise injected at the input.

    Default: every position keeps its encoder state and gets noise. With `use_mask_token`
    (visible_only ablation) and a `target_mask`, target positions are replaced by a learned
    mask token (the BERT embeddings add each position's embedding, so the query is "predict
    position j") and only they receive noise.
    """

    def __init__(self, input_dim=768, predictor_dim=384, num_heads=6, num_layers=4,
                 ffn_dim=1536, noise_dim=384, max_length=128, dropout=0.0, use_mask_token=False):
        """noise_dim = 0 gives a deterministic point predictor (the MSE baseline)."""
        super().__init__()
        self.noise_dim = noise_dim
        self.input_proj = nn.Linear(input_dim, predictor_dim)
        if use_mask_token:          # created only when used: the default keeps the original params and init order
            self.mask_token = nn.Parameter(torch.zeros(predictor_dim))
            nn.init.trunc_normal_(self.mask_token, std=0.02)
        self.noise_proj = nn.Linear(noise_dim, predictor_dim) if noise_dim > 0 else None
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

    def forward(self, hidden, attention_mask, num_samples: int, target_mask=None) -> torch.Tensor:
        """hidden [B, L, D] → K samples [K, B, L, D] (one noise draw ε_k per sample)."""
        B, L, _ = hidden.shape
        x = self.input_proj(hidden)
        if target_mask is not None:
            x = torch.where(target_mask.unsqueeze(-1), self.mask_token.to(x.dtype), x)
        x = x.repeat(num_samples, 1, 1)                                          # [K·B, L, d]
        if self.noise_proj is not None:
            eps = torch.randn(num_samples * B, L, self.noise_dim, device=x.device, dtype=x.dtype)
            noise = self.noise_proj(eps)
            if target_mask is not None:
                noise = noise * target_mask.repeat(num_samples, 1).unsqueeze(-1).to(noise.dtype)
            x = x + noise
        x = self.bert(inputs_embeds=x, attention_mask=attention_mask.repeat(num_samples, 1),
                      return_dict=True).last_hidden_state
        return self.output_proj(x).view(num_samples, B, L, -1)


class LinearHead(nn.Module):
    """data2vec's regression head: one linear map D → D on the student's last layer (point prediction)."""

    def __init__(self, input_dim=768):
        super().__init__()
        self.proj = nn.Linear(input_dim, input_dim)

    def forward(self, hidden, attention_mask, num_samples: int, target_mask=None) -> torch.Tensor:
        assert num_samples == 1, "the linear head is a point predictor"
        return self.proj(hidden).unsqueeze(0)                                    # [1, B, L, D]


# ══════════════════════════════════════════════════════════════════════════════
# Energy T-JEPA
# ══════════════════════════════════════════════════════════════════════════════

class EnergyTJEPA(nn.Module):

    def __init__(self, anti_collapse="ema", max_length=128,
                 predictor_dim=384, predictor_layers=4, predictor_heads=6,
                 predictor_ffn_dim=1536, noise_dim=384, predictor_dropout=0.0,
                 context="with_mask_tokens", target="data2vec", target_top_k=8, predictor="transformer",
                 objective="energy", beta=1.0, num_samples=4, eps=1e-6, smooth_l1_beta=4.0,
                 sigreg_lambda=0.05, sigreg_slices=256, sigreg_max_tokens=8192):
        super().__init__()
        if anti_collapse not in ("ema", "sigreg"):
            raise ValueError(f"anti_collapse must be 'ema' or 'sigreg', got {anti_collapse!r}")
        if context not in ("visible_only", "with_mask_tokens"):
            raise ValueError(f"context must be 'visible_only' or 'with_mask_tokens', got {context!r}")
        if target not in ("last_layer", "last_layer_raw", "data2vec", "data2vec_ffn"):
            raise ValueError(f"target must be last_layer, last_layer_raw, data2vec or data2vec_ffn, got {target!r}")
        if predictor not in ("transformer", "linear"):
            raise ValueError(f"predictor must be 'transformer' or 'linear', got {predictor!r}")
        self.anti_collapse = anti_collapse
        self.use_ema = anti_collapse == "ema"
        self.context, self.target = context, target
        self.target_top_k = target_top_k
        if objective not in ("energy", "mse", "smooth_l1"):
            raise ValueError(f"objective must be 'energy', 'mse' or 'smooth_l1', got {objective!r}")
        if objective in ("mse", "smooth_l1"):
            # Point predictors (no ε, K = 1). mse: ‖ŷ − z‖²/D, the energy score of the point mass δ_ŷ
            # at β = 2. smooth_l1: data2vec's loss (per-dimension Huber with threshold smooth_l1_beta);
            # its energy-score terms at β = 2 are still logged for comparison.
            beta, num_samples, noise_dim = 2.0, 1, 0
        elif num_samples < 2:
            raise ValueError("the energy score needs num_samples >= 2")
        if predictor == "linear" and objective == "energy":
            raise ValueError("the linear head is a point predictor: use objective mse or smooth_l1")
        self.objective, self.smooth_l1_beta = objective, smooth_l1_beta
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

        if predictor == "linear":
            self.predictor = LinearHead(self.hidden_dim)
        else:
            self.predictor = NoisyPredictor(
                input_dim=self.hidden_dim, predictor_dim=predictor_dim,
                num_heads=predictor_heads, num_layers=predictor_layers,
                ffn_dim=predictor_ffn_dim, noise_dim=noise_dim,
                max_length=max_length, dropout=predictor_dropout,
                use_mask_token=context == "visible_only",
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

    def _targets(self, encoder, input_ids, attention_mask) -> torch.Tensor:
        """Target representation of the full sentence from `encoder`, shaped by `self.target`:
        last_layer (I-JEPA: parameter-free LN), last_layer_raw, data2vec (top-k block outputs,
        LN each, average, LN), or data2vec_ffn (as in the data2vec paper: the FFN output before the
        last residual of each of the top-k blocks, parameter-free LN each, then averaged).
        No no_grad here: the SIGReg setting backpropagates through its targets."""
        if self.target == "data2vec_ffn":
            feats = []
            hooks = [layer.output.dense.register_forward_hook(lambda m, i, o: feats.append(o))
                     for layer in encoder.encoder.layer[-self.target_top_k:]]
            try:
                encoder(input_ids=input_ids, attention_mask=attention_mask, return_dict=True)
            finally:
                for h in hooks:
                    h.remove()
            return sum(F.layer_norm(f.float(), f.shape[-1:]) for f in feats) / len(feats)
        out = encoder(input_ids=input_ids, attention_mask=attention_mask,
                      output_hidden_states=self.target == "data2vec", return_dict=True)
        if self.target == "last_layer_raw":
            return out.last_hidden_state.float()
        if self.target == "last_layer":
            h = out.last_hidden_state.float()
            return F.layer_norm(h, h.shape[-1:])
        layers = out.hidden_states[-self.target_top_k:]
        z = sum(F.layer_norm(h.float(), h.shape[-1:]) for h in layers) / len(layers)
        return F.layer_norm(z, z.shape[-1:])

    def _ema_targets(self, input_ids, attention_mask) -> torch.Tensor:
        with torch.no_grad():
            return self._targets(self.target_encoder, input_ids, attention_mask)

    def _shared_targets(self, input_ids, attention_mask) -> torch.Tensor:
        """[sigreg] targets from the shared encoder WITH gradient, but in eval mode (no dropout), as the
        EMA teacher is: otherwise dropout noise alone can make the targets look Gaussian to SIGReg."""
        enc = self.context_encoder
        was_training = enc.training
        enc.eval()
        try:
            return self._targets(enc, input_ids, attention_mask)
        finally:
            enc.train(was_training)

    @torch.no_grad()
    def encode_targets(self, input_ids, attention_mask) -> torch.Tensor:
        """Loss-space target representation of the clean sentence [B, L, D]."""
        if self.use_ema:
            return self._ema_targets(input_ids, attention_mask)
        return self._shared_targets(input_ids, attention_mask)

    # ── forward ───────────────────────────────────────────────────────────────

    def forward(self, batch: dict) -> dict:
        """
        batch: input_ids, masked_input_ids, attention_mask [B, L]; span_mask [B, L] bool.
        Returns the training loss plus detached diagnostics.
        """
        ids, masked = batch["input_ids"], batch["masked_input_ids"]
        attn, span = batch["attention_mask"], batch["span_mask"]
        visible = self.context == "visible_only"
        # visible_only: no token attends to a target span, so the context states are exactly
        # f_θ(x_C) (same as dropping the spans and keeping position ids); the states computed
        # at span positions are discarded below and replaced by the predictor's mask token.
        ctx_attn = attn * ~span if visible else attn

        # The two settings differ ONLY in where the targets come from (same recipe, `self.target`):
        #   ema    : EMA copy of the encoder, eval mode, no gradient
        #   sigreg : the shared encoder itself, eval mode, with gradient (LeJEPA: no stop-grad) + SIGReg
        ctx = self.context_encoder(input_ids=masked, attention_mask=ctx_attn, return_dict=True).last_hidden_state
        tgt = self._ema_targets(ids, attn) if self.use_ema else self._shared_targets(ids, attn)

        preds = self.predictor(ctx, attn, self.num_samples,
                               target_mask=span if visible else None)   # [K, B, L, D]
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
        # β-independent comparison: also log the score at β = 1 (strictly proper) and β = 2 (MSE of the mean)
        with torch.no_grad():
            for b in (1.0, 2.0):
                e = es if b == self.beta else energy_score(samples, target, beta=b, eps=self.eps)
                out[f"es_b{b:.0f}"] = e["score"].detach()
                if b == 1.0:
                    out["attraction_b1"], out["pair_b1"] = e["attraction"].detach(), e["pair"].detach()

        loss = es["score"]
        if self.objective == "smooth_l1":
            loss = F.smooth_l1_loss(samples[0], target, beta=self.smooth_l1_beta, reduction="none").mean(-1).mean()
        if not self.use_ema:
            # SIGReg on the very token targets the energy score predicts (random token subsample).
            z = tgt[attn.bool()].float()
            if z.shape[0] > self.sigreg_max_tokens:
                z = z[torch.randperm(z.shape[0], device=z.device)[: self.sigreg_max_tokens]]
            sig = sigreg(z, num_slices=self.sigreg_slices)
            loss = (1.0 - self.sigreg_lambda) * loss + self.sigreg_lambda * sig
            out["sigreg"] = sig.detach()

        out["loss"] = loss
        out["energy_score"] = out["energy_score"].detach()
        return out
