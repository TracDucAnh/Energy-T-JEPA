# baselines.py
# ─────────────────────────────────────────────────────────────────────────────
# Non-JEPA baselines on the same BERT-base backbone, data and budget:
#   • BertMLM : standard BERT masked language modelling — the collator masks 15% of the
#               tokens (80% [MASK] / 10% random / 10% kept, `data.masking=bert`) and the
#               tied BERT LM head predicts the original token at those positions.
#   • InfoNCE : standard contrastive learning on raw text (unsupervised SimCSE): two
#               dropout views of each sentence, mean-pooled, cosine similarity / τ,
#               in-batch negatives, symmetric cross-entropy.
# Both expose the interface pretrain.py relies on: forward(batch) → dict(loss, …),
# backbone(which) → the encoder evaluated downstream, and use_ema = False.
# ─────────────────────────────────────────────────────────────────────────────

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F
from transformers import BertForMaskedLM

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


class InfoNCE(nn.Module):
    use_ema = False

    def __init__(self, max_length=128, temperature=0.05):
        super().__init__()
        self.encoder = build_encoder(max_length)
        self.temperature = temperature

    def backbone(self, which: str = "target"):
        return self.encoder

    def forward(self, batch: dict) -> dict:
        ids, attn = batch["input_ids"], batch["attention_mask"]          # raw text, no masking
        h = self.encoder(input_ids=torch.cat([ids, ids]), attention_mask=torch.cat([attn, attn]),
                         return_dict=True).last_hidden_state.float()     # dropout makes the two views differ
        m = torch.cat([attn, attn]).unsqueeze(-1).float()
        z = F.normalize((h * m).sum(1) / m.sum(1), dim=-1)
        z1, z2 = z.chunk(2)
        logits = z1 @ z2.T / self.temperature
        labels = torch.arange(len(z1), device=z1.device)
        loss = (F.cross_entropy(logits, labels) + F.cross_entropy(logits.T, labels)) / 2
        return dict(loss=loss, nce_acc=(logits.argmax(1) == labels).float().mean().detach())
