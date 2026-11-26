# baselines.py
# ─────────────────────────────────────────────────────────────────────────────
# Baselines on the same BERT-base backbone, data and budget (settings: BASELINES.md).
#   MLM
#     • BertMLM     : BERT (Devlin et al., 2019) — 15% single tokens, 80/10/10, tied LM head.
#     • SpanBERT    : SpanBERT (Joshi et al., 2020) — whole-word geometric spans, MLM + span
#                     boundary objective (SBO), no NSP (facebookresearch/SpanBERT).
#   replaced token detection
#     • ELECTRA     : ELECTRA (Clark et al., 2020) — a 1/3-width generator (MLM) fills the masked
#                     positions with samples, the discriminator (the backbone) detects replaced
#                     tokens; loss = MLM + 50 · BCE, shared embeddings (google-research/electra).
#   latent prediction
#     • BootBERT    : BootBERT (Samuel, 2023) — masked autoencoder: the student encoder never
#                     sees masked tokens, a 4-layer decoder predicts the layer-normed last-layer
#                     states of an EMA teacher (Smooth L1) + 0.1 · MLM (ltgoslo/boot-bert), here on
#                     a standard BERT transformer encoder instead of LTG-BERT.
#     • data2vec lives in tjepa.py (predictor=linear, objective=smooth_l1).
#   joint embedding (two independently span-masked views of a sentence, pooled)
#     • VICReg      : VICReg (Bardes et al., 2022) — invariance + variance + covariance on an
#                     8192-8192-8192 expander (facebookresearch/vicreg).
#     • BarlowTwins : Barlow Twins (Zbontar et al., 2021) — cross-correlation to identity on
#                     an 8192-8192-8192 projector (facebookresearch/barlowtwins).
# Every model exposes what pretrain.py relies on: forward(batch) → dict(loss, …),
# backbone(which) → the encoder evaluated downstream, and use_ema.
# ─────────────────────────────────────────────────────────────────────────────

from __future__ import annotations

import copy

import torch
import torch.nn as nn
import torch.nn.functional as F
from transformers import BertForMaskedLM, BertModel, ElectraConfig, ElectraForMaskedLM

from tjepa import build_bert_base_config, build_encoder


class BertMLM(nn.Module):
    use_ema = False

    def __init__(self, max_length=128):
        super().__init__()
        self.mlm = BertForMaskedLM(build_bert_base_config(max_length))   # LM head tied to the embeddings

    def backbone(self, which: str = "target"):
        return self.mlm.bert

    def forward(self, batch: dict) -> dict:
        span = batch["span_mask"]
        h = self.mlm.bert(input_ids=batch["masked_input_ids"], attention_mask=batch["attention_mask"],
                          return_dict=True).last_hidden_state
        logits = self.mlm.cls(h[span]).float()             # vocabulary logits at the masked positions only
        labels = batch["input_ids"][span]
        loss = F.cross_entropy(logits, labels)
        return dict(loss=loss, mlm_acc=(logits.argmax(-1) == labels).float().mean().detach())


# ── MLM: SpanBERT ─────────────────────────────────────────────────────────────

class SpanBERT(nn.Module):
    """MLM + SBO. SBO (pair_bert.py, BertPairTargetPredictionHead): every span token is predicted
    from the states of the two tokens just outside the span and a learned embedding of its offset,
    through Linear → GELU → LN → Linear → GELU → LN and the tied output embeddings (+ bias).
    Loss = MLM CE / #targets + sbo_weight · SBO CE / #targets (spanbert_loss.py)."""
    use_ema = False

    def __init__(self, max_length=128, sbo_weight=1.0, max_pair_targets=15, pair_pos_dim=200):
        super().__init__()
        self.mlm = BertForMaskedLM(build_bert_base_config(max_length))
        H, V = self.mlm.config.hidden_size, self.mlm.config.vocab_size
        self.sbo_weight = sbo_weight
        self.sbo_pos = nn.Embedding(max_pair_targets, pair_pos_dim)
        self.sbo_mlp = nn.Sequential(nn.Linear(2 * H + pair_pos_dim, H), nn.GELU(), nn.LayerNorm(H, eps=1e-12),
                                     nn.Linear(H, H), nn.GELU(), nn.LayerNorm(H, eps=1e-12))
        self.sbo_bias = nn.Parameter(torch.zeros(V))
        self.sbo_pos.apply(self.mlm._init_weights)          # BERT initialization, as init_bert_weights
        self.sbo_mlp.apply(self.mlm._init_weights)

    def backbone(self, which: str = "target"):
        return self.mlm.bert

    def forward(self, batch: dict) -> dict:
        ids, span = batch["input_ids"], batch["span_mask"]
        h = self.mlm.bert(input_ids=batch["masked_input_ids"], attention_mask=batch["attention_mask"],
                          return_dict=True).last_hidden_state
        logits = self.mlm.cls(h[span]).float()
        labels = ids[span]
        mlm_loss = F.cross_entropy(logits, labels)

        sel = batch["sbo_pos"] >= 0
        rows = sel.nonzero(as_tuple=True)[0]
        boundary = torch.cat([h[rows, batch["sbo_left"][sel]], h[rows, batch["sbo_right"][sel]],
                              self.sbo_pos(batch["sbo_pos"][sel]).to(h.dtype)], dim=-1)
        z = self.sbo_mlp(boundary)
        sbo_logits = (z @ self.mlm.bert.embeddings.word_embeddings.weight.T.to(z.dtype) + self.sbo_bias).float()
        sbo_labels = ids[sel]
        sbo_loss = F.cross_entropy(sbo_logits, sbo_labels) if len(sbo_labels) else mlm_loss.new_zeros(())
        return dict(loss=mlm_loss + self.sbo_weight * sbo_loss, mlm_loss=mlm_loss.detach(), sbo_loss=sbo_loss.detach(),
                    mlm_acc=(logits.argmax(-1) == labels).float().mean().detach(),
                    sbo_acc=(sbo_logits.argmax(-1) == sbo_labels).float().mean().detach())


# ── replaced token detection: ELECTRA ─────────────────────────────────────────

class ELECTRA(nn.Module):
    """run_pretraining.py: the generator is a BERT with hidden size round(H · 1/3) (ELECTRA-Base),
    the same depth, FFN 4× its width and width/64 heads, sharing the token, position and type
    embeddings (and their LayerNorm) with the discriminator through a projection E → hidden; its MLM
    head is dense → GELU → LN → tied embeddings. The masked positions are refilled with samples
    from the generator (temperature 1, no gradient); the discriminator — a standard BERT encoder,
    the backbone evaluated downstream — predicts for every real token whether it was replaced
    (dense → GELU → dense → 1 logit, sigmoid cross-entropy; a sample equal to the original counts as
    original). Loss = gen_weight · MLM + disc_weight · BCE."""
    use_ema = False

    def __init__(self, max_length=128, generator_hidden_frac=1 / 3, gen_weight=1.0, disc_weight=50.0,
                 temperature=1.0):
        super().__init__()
        cfg = build_bert_base_config(max_length)
        H = cfg.hidden_size
        self.discriminator = BertModel(cfg, add_pooling_layer=False)
        g = int(round(H * generator_hidden_frac))
        gcfg = ElectraConfig(vocab_size=cfg.vocab_size, embedding_size=H, hidden_size=g,
                             num_hidden_layers=cfg.num_hidden_layers, num_attention_heads=max(1, g // 64),
                             intermediate_size=4 * g, hidden_act=cfg.hidden_act,
                             hidden_dropout_prob=cfg.hidden_dropout_prob,
                             attention_probs_dropout_prob=cfg.attention_probs_dropout_prob,
                             max_position_embeddings=cfg.max_position_embeddings, type_vocab_size=cfg.type_vocab_size,
                             initializer_range=cfg.initializer_range, layer_norm_eps=cfg.layer_norm_eps)
        self.generator = ElectraForMaskedLM(gcfg)
        ge, de = self.generator.electra.embeddings, self.discriminator.embeddings
        for name in ("word_embeddings", "position_embeddings", "token_type_embeddings", "LayerNorm"):
            setattr(ge, name, getattr(de, name))                  # shared embeddings
        self.generator.generator_lm_head.weight = de.word_embeddings.weight
        self.disc_head = nn.Sequential(nn.Linear(H, H), nn.GELU(), nn.Linear(H, 1))
        self.disc_head.apply(self.discriminator._init_weights)
        self.gen_weight, self.disc_weight, self.temperature = gen_weight, disc_weight, temperature

    def backbone(self, which: str = "target"):
        return self.discriminator

    def forward(self, batch: dict) -> dict:
        ids, attn, sel = batch["input_ids"], batch["attention_mask"], batch["span_mask"]
        hg = self.generator.electra(input_ids=batch["masked_input_ids"], attention_mask=attn,
                                    return_dict=True).last_hidden_state[sel]
        gen_logits = self.generator.generator_lm_head(self.generator.generator_predictions(hg)).float()
        labels = ids[sel]
        gen_loss = F.cross_entropy(gen_logits, labels)
        with torch.no_grad():
            sampled = torch.distributions.Categorical(logits=gen_logits / self.temperature).sample()
        corrupted = ids.clone()
        corrupted[sel] = sampled
        real = attn.bool()
        is_fake = (corrupted != ids) & real
        h = self.discriminator(input_ids=corrupted, attention_mask=attn, return_dict=True).last_hidden_state
        disc_logits = self.disc_head(h).squeeze(-1).float()[real]
        disc_loss = F.binary_cross_entropy_with_logits(disc_logits, is_fake[real].float())
        return dict(loss=self.gen_weight * gen_loss + self.disc_weight * disc_loss, mlm_loss=gen_loss.detach(),
                    disc_loss=disc_loss.detach(), mlm_acc=(gen_logits.argmax(-1) == labels).float().mean().detach(),
                    disc_acc=((disc_logits > 0) == is_fake[real]).float().mean().detach(),
                    replaced_frac=is_fake[real].float().mean().detach())


# ── latent prediction: BootBERT ───────────────────────────────────────────────

class BootBERT(nn.Module):
    """Student = BERT encoder that attends only to the visible tokens (the masked tokens are
    removed in boot-bert; excluding them from the attention keys gives the same visible-token
    states, positions kept). Decoder = 4 BERT layers without dropout over the full sequence:
    encoder states at visible positions, a learned mask embedding at masked ones, plus the
    decoder's own position embeddings. Heads at the masked positions: MLM (Linear → GELU →
    LN → Dropout → tied embeddings) and latent (Linear → GELU → LN → Linear). Teacher = EMA of
    the student (embeddings and encoder), eval mode; its last-layer states at the masked
    positions, layer-normed without parameters, are the latent targets. The student is the
    backbone evaluated downstream (the teacher is discarded, as in the paper)."""
    use_ema = True

    def __init__(self, max_length=128, mlm_weight=0.1, decoder_layers=4):
        super().__init__()
        cfg = build_bert_base_config(max_length)
        H = cfg.hidden_size
        self.context_encoder = BertModel(cfg, add_pooling_layer=False)          # the student
        self.target_encoder = copy.deepcopy(self.context_encoder)               # the mean teacher
        self.target_encoder.requires_grad_(False)
        dcfg = copy.deepcopy(cfg)
        dcfg.num_hidden_layers, dcfg.vocab_size = decoder_layers, 1
        dcfg.hidden_dropout_prob = dcfg.attention_probs_dropout_prob = 0.0
        self.decoder = BertModel(dcfg, add_pooling_layer=False)                 # fed through inputs_embeds
        self.mask_embedding = nn.Parameter(torch.randn(H))
        self.mlm_head = nn.Sequential(nn.Linear(H, H), nn.GELU(), nn.LayerNorm(H, eps=cfg.layer_norm_eps,
                                      elementwise_affine=False), nn.Dropout(cfg.hidden_dropout_prob), nn.Linear(H, cfg.vocab_size))
        self.latent_head = nn.Sequential(nn.Linear(H, H), nn.GELU(), nn.LayerNorm(H, eps=cfg.layer_norm_eps,
                                         elementwise_affine=False), nn.Linear(H, H))
        for head in (self.mlm_head, self.latent_head):
            head.apply(self.context_encoder._init_weights)
        self.mlm_head[-1].weight = self.context_encoder.embeddings.word_embeddings.weight
        self.mlm_weight = mlm_weight

    def backbone(self, which: str = "target"):
        return self.context_encoder

    @torch.no_grad()
    def update_target_encoder(self, tau: float):
        """EMA: θ̄ ← τ·θ̄ + (1−τ)·θ, embeddings included."""
        torch._foreach_lerp_(list(self.target_encoder.parameters()), list(self.context_encoder.parameters()), 1.0 - tau)

    @torch.no_grad()
    def encode_targets(self, input_ids, attention_mask) -> torch.Tensor:
        was = self.target_encoder.training
        self.target_encoder.eval()
        h = self.target_encoder(input_ids=input_ids, attention_mask=attention_mask).last_hidden_state
        self.target_encoder.train(was)
        return F.layer_norm(h, h.shape[-1:])

    def _decode(self, masked, attn, span) -> torch.Tensor:
        visible = attn * ~span
        h = self.context_encoder(input_ids=masked, attention_mask=visible, return_dict=True).last_hidden_state
        x = torch.where(span.unsqueeze(-1), self.mask_embedding.to(h.dtype), h)
        return self.decoder(inputs_embeds=x, attention_mask=attn, return_dict=True).last_hidden_state[span]

    def predict_samples(self, masked, attn, span) -> torch.Tensor:
        """The latent prediction at the masked positions as a single sample: [1, N, D]."""
        return self.latent_head(self._decode(masked, attn, span)).float().unsqueeze(0)

    def forward(self, batch: dict) -> dict:
        ids, attn, span = batch["input_ids"], batch["attention_mask"], batch["span_mask"]
        d = self._decode(batch["masked_input_ids"], attn, span)
        target = self.encode_targets(ids, attn)[span].float()
        latent_loss = F.smooth_l1_loss(self.latent_head(d).float(), target)
        logits = self.mlm_head(d).float()
        labels = ids[span]
        mlm_loss = F.cross_entropy(logits, labels)
        return dict(loss=latent_loss + self.mlm_weight * mlm_loss, latent_loss=latent_loss.detach(),
                    mlm_loss=mlm_loss.detach(), mlm_acc=(logits.argmax(-1) == labels).float().mean().detach())


# ── joint embedding: VICReg, Barlow Twins ─────────────────────────────────────

def _off_diagonal(x: torch.Tensor) -> torch.Tensor:
    n, m = x.shape
    assert n == m
    return x.flatten()[:-1].view(n - 1, n + 1)[:, 1:].flatten()


class _TwoViews(nn.Module):
    """Shared part: one BERT encoder reads both span-masked views; the sentence vector is the
    mean of the last-layer states over the real tokens (pooling='mean') or the [CLS] state."""
    use_ema = False

    def __init__(self, max_length=128, pooling="mean"):
        super().__init__()
        if pooling not in ("mean", "cls"):
            raise ValueError(f"pooling must be 'mean' or 'cls', got {pooling!r}")
        self.encoder = build_encoder(max_length)
        self.pooling = pooling

    def backbone(self, which: str = "target"):
        return self.encoder

    def _views(self, batch):
        attn = batch["attention_mask"]
        h = self.encoder(input_ids=torch.cat([batch["masked_input_ids"], batch["view2_input_ids"]]),
                         attention_mask=torch.cat([attn, attn]), return_dict=True).last_hidden_state
        if self.pooling == "cls":
            y = h[:, 0]
        else:
            m = torch.cat([attn, attn]).unsqueeze(-1).to(h.dtype)
            y = (h * m).sum(1) / m.sum(1)
        return y.chunk(2)


class VICReg(_TwoViews):
    """main_vicreg.py: expander Linear-BN-ReLU × 2 + Linear (no bias);
    loss = sim·MSE(x, y) + std·(mean ReLU(1 − std(x)) + same for y)/2 + cov·(off-diag cov² / D for x and y)."""

    def __init__(self, max_length=128, pooling="mean", projector="8192-8192-8192",
                 sim_coeff=25.0, std_coeff=25.0, cov_coeff=1.0):
        super().__init__(max_length, pooling)
        f = [self.encoder.config.hidden_size] + [int(x) for x in projector.split("-")]
        layers = []
        for i in range(len(f) - 2):
            layers += [nn.Linear(f[i], f[i + 1]), nn.BatchNorm1d(f[i + 1]), nn.ReLU(True)]
        self.projector = nn.Sequential(*layers, nn.Linear(f[-2], f[-1], bias=False))
        self.num_features = f[-1]
        self.sim_coeff, self.std_coeff, self.cov_coeff = sim_coeff, std_coeff, cov_coeff

    def forward(self, batch: dict) -> dict:
        y1, y2 = self._views(batch)
        x, y = self.projector(y1).float(), self.projector(y2).float()
        repr_loss = F.mse_loss(x, y)
        x, y = x - x.mean(dim=0), y - y.mean(dim=0)
        std_x, std_y = torch.sqrt(x.var(dim=0) + 0.0001), torch.sqrt(y.var(dim=0) + 0.0001)
        std_loss = torch.mean(F.relu(1 - std_x)) / 2 + torch.mean(F.relu(1 - std_y)) / 2
        n = x.shape[0]
        cov_x, cov_y = (x.T @ x) / (n - 1), (y.T @ y) / (n - 1)
        cov_loss = (_off_diagonal(cov_x).pow(2).sum() + _off_diagonal(cov_y).pow(2).sum()) / self.num_features
        loss = self.sim_coeff * repr_loss + self.std_coeff * std_loss + self.cov_coeff * cov_loss
        return dict(loss=loss, inv_loss=repr_loss.detach(), var_loss=std_loss.detach(), cov_loss=cov_loss.detach())


class BarlowTwins(_TwoViews):
    """main.py: projector Linear(no bias)-BN-ReLU × 2 + Linear(no bias), BN(affine=False) on the
    outputs; c = bn(z1)ᵀ bn(z2) / N; loss = Σ (c_ii − 1)² + λ Σ_{i≠j} c_ij²."""

    def __init__(self, max_length=128, pooling="mean", projector="8192-8192-8192", lambd=0.005):
        super().__init__(max_length, pooling)
        f = [self.encoder.config.hidden_size] + [int(x) for x in projector.split("-")]
        layers = []
        for i in range(len(f) - 2):
            layers += [nn.Linear(f[i], f[i + 1], bias=False), nn.BatchNorm1d(f[i + 1]), nn.ReLU(inplace=True)]
        self.projector = nn.Sequential(*layers, nn.Linear(f[-2], f[-1], bias=False))
        self.bn = nn.BatchNorm1d(f[-1], affine=False)
        self.lambd = lambd

    def forward(self, batch: dict) -> dict:
        y1, y2 = self._views(batch)
        z1, z2 = self.projector(y1).float(), self.projector(y2).float()
        c = self.bn(z1).T @ self.bn(z2) / z1.shape[0]
        on_diag = torch.diagonal(c).add(-1).pow(2).sum()
        off_diag = _off_diagonal(c).pow(2).sum()
        return dict(loss=on_diag + self.lambd * off_diag, on_diag=on_diag.detach(), off_diag=off_diag.detach())
