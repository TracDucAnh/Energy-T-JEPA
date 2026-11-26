# data.py
# ─────────────────────────────────────────────────────────────────────────────
# Pre-tokenized sentence dataset + span-mask collator for Energy T-JEPA.
#
# Each batch (dict, dynamic padding to a multiple of 8):
#   input_ids         [B, L]  clean sentence  (target encoder input)
#   masked_input_ids  [B, L]  spans replaced by [MASK]  (context encoder input)
#   attention_mask    [B, L]
#   span_mask         [B, L]  bool, True on masked positions (= target set T)
# plus, for masking="spanbert": sbo_left / sbo_right / sbo_pos [B, L] (span-boundary targets),
# and for masking="two_views": view2_input_ids / span_mask2 (a second, independent view).
# ─────────────────────────────────────────────────────────────────────────────

from __future__ import annotations

import math
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader, Dataset, Sampler, get_worker_info


class SentenceDataset(Dataset):
    """Reads {split}_ids.npy / {split}_offsets.npy written by prepare_data.py."""

    def __init__(self, data_dir: str | Path, split: str):
        data_dir = Path(data_dir)
        self.ids = np.load(data_dir / f"{split}_ids.npy", mmap_mode="r")
        self.offsets = np.load(data_dir / f"{split}_offsets.npy")
        self.lengths = np.diff(self.offsets)

    def __len__(self) -> int:
        return len(self.lengths)

    def __getitem__(self, i: int) -> torch.Tensor:
        return torch.from_numpy(self.ids[self.offsets[i]:self.offsets[i + 1]].astype(np.int64))


class LengthGroupedBatchSampler(Sampler):
    """Shuffle, sort by length inside chunks of `group_size` batches, shuffle the batches.
    Cuts padding a lot for sentence-level data while keeping batches random."""

    def __init__(self, lengths, batch_size, shuffle=True, drop_last=True, seed=0, group_size=50):
        self.lengths = np.asarray(lengths)
        self.batch_size, self.shuffle, self.drop_last = batch_size, shuffle, drop_last
        self.seed, self.group_size, self.epoch = seed, group_size, 0

    def set_epoch(self, epoch: int):
        self.epoch = epoch

    def _batches(self):
        rng = np.random.default_rng(self.seed + self.epoch)
        n = len(self.lengths)
        idx = rng.permutation(n) if self.shuffle else np.arange(n)
        chunk = self.batch_size * self.group_size
        batches = []
        for s in range(0, n, chunk):
            c = idx[s:s + chunk]
            c = c[np.argsort(self.lengths[c], kind="stable")]
            batches += [c[i:i + self.batch_size] for i in range(0, len(c), self.batch_size)]
        if self.drop_last:
            batches = [b for b in batches if len(b) == self.batch_size]
        if self.shuffle:
            batches = [batches[i] for i in rng.permutation(len(batches))]
        return batches

    def __iter__(self):
        for b in self._batches():
            yield b.tolist()

    def __len__(self) -> int:
        return len(self._batches())


class SpanMaskCollator:
    """
    masking="span" (T-JEPA): per sentence, mask ≈ mask_ratio of the real tokens (never
    [CLS]/[SEP]/[PAD]) with non-overlapping spans, length ~ U[1, max_span_length], all → [MASK].

    masking="bert" (BERT, data2vec): mask_ratio of the real tokens chosen individually; of
    those, 80% → [MASK], 10% → a random token, 10% unchanged. All are targets (`span_mask`).

    masking="spanbert" (SpanBERT, Joshi et al. 2020; facebookresearch/SpanBERT masking.py,
    PairWithSpanMaskingScheme + span_masking): ceil(mask_ratio · n) tokens, in spans of
    whole words whose length in words ~ Geo(0.2) truncated to [1, 10]; overlapping or
    adjacent spans merge; 80/10/10 decided once per span. Every span token up to the 15th
    is also a span-boundary target: sbo_left / sbo_right = the tokens just outside the span,
    sbo_pos = its offset in the span (-1 elsewhere). Needs `continuation` (WordPiece "##").

    masking="bootbert" (BootBERT, Samuel 2023; ltgoslo/boot-bert dataset.py,
    SpanMaskingStrategy): Binomial(n, mask_ratio) tokens (at least 1), spans of length
    Geo(1/3) mod 10 at uniform offsets until the count is reached (128 tries). The masked
    tokens are hidden from the encoder by the model, so their ids do not matter.

    masking="electra" (ELECTRA, Clark et al. 2020; google-research/electra pretrain_helpers.mask):
    max(1, round(mask_ratio · n)) positions, n counting [CLS]/[SEP], at most 19 (= max_predictions_per_seq
    for 128 tokens), drawn uniformly with replacement among the real tokens; 85% → [MASK], 15%
    unchanged (no random tokens). The generator predicts them; its samples replace them for the
    discriminator.

    masking="two_views" (VICReg / Barlow Twins on text): two independent "span" maskings of
    the same sentence, each covering a ratio ~ U[mask_ratio, mask_ratio_max].

    The RNG is created lazily inside each DataLoader worker (seeded from
    torch.initial_seed(), which differs per worker and per epoch), so workers
    never produce identical masks. Pass `seed` for fixed masks (validation).
    """

    MASKINGS = ("span", "bert", "spanbert", "bootbert", "electra", "two_views")
    ELECTRA_MAX_PREDICTIONS = 19                                      # int((0.15 + 0.005) · 128)
    SPANBERT_LENS = np.arange(1, 11)                                  # span length in words
    SPANBERT_P = 0.2 * 0.8 ** (SPANBERT_LENS - 1) / (0.2 * 0.8 ** (SPANBERT_LENS - 1)).sum()
    SBO_MAX_TARGETS = 15                                              # --max-pair-targets

    def __init__(self, mask_token_id: int, pad_token_id: int = 0, mask_ratio: float = 0.25,
                 max_span_length: int = 5, seed: int | None = None, pad_multiple: int = 8,
                 masking: str = "span", vocab_size: int = 30522, first_word_id: int = 999,
                 continuation: np.ndarray | None = None, mask_ratio_max: float | None = None):
        if masking not in self.MASKINGS:
            raise ValueError(f"masking must be one of {self.MASKINGS}, got {masking!r}")
        if masking == "spanbert" and continuation is None:
            raise ValueError("masking='spanbert' needs the WordPiece continuation table")
        self.mask_token_id, self.pad_token_id = mask_token_id, pad_token_id
        self.mask_ratio, self.max_span_length = mask_ratio, max_span_length
        self.mask_ratio_max = mask_ratio if mask_ratio_max is None else mask_ratio_max
        self.masking, self.vocab_size, self.first_word_id = masking, vocab_size, first_word_id
        self.continuation = continuation
        self.seed, self.pad_multiple = seed, pad_multiple
        self._rng = None

    def _get_rng(self) -> np.random.Generator:
        if self._rng is None:
            info = get_worker_info()
            base = self.seed if self.seed is not None else torch.initial_seed()
            self._rng = np.random.default_rng([base, info.id if info else 0])
        return self._rng

    def _sample_mask(self, n: int, rng: np.random.Generator, ratio: float | None = None) -> np.ndarray:
        """n = sentence length incl. [CLS] and [SEP]; maskable positions are 1..n-2."""
        mask = np.zeros(n, dtype=bool)
        num_real = n - 2
        if num_real < 1:
            return mask
        budget = max(1, int(round((self.mask_ratio if ratio is None else ratio) * num_real)))
        if self.masking == "bert":
            mask[1 + rng.choice(num_real, size=budget, replace=False)] = True
            return mask
        covered, tries = 0, 0
        while covered < budget and tries < 100:
            span = min(int(rng.integers(1, self.max_span_length + 1)), budget - covered)
            start = int(rng.integers(1, n - span))          # end = start+span-1 ≤ n-2
            if mask[start:start + span].any():
                tries += 1
                continue
            mask[start:start + span] = True
            covered += span
        return mask

    def _spanbert_mask(self, ids: np.ndarray, rng: np.random.Generator) -> np.ndarray:
        """Whole-word geometric spans; the sentence's [CLS]/[SEP] are never masked."""
        n = len(ids)
        mask = np.zeros(n, dtype=bool)
        lo, hi = 1, n - 1                                   # maskable positions lo..hi-1
        if hi <= lo:
            return mask
        cont = self.continuation[ids]
        budget, count, tries = math.ceil(self.mask_ratio * (hi - lo)), 0, 0
        word_end = lambda i: next((j for j in range(i + 1, hi) if not cont[j]), hi)
        while count < budget and tries < 1000:
            span_len = int(rng.choice(self.SPANBERT_LENS, p=self.SPANBERT_P))
            anchor = int(rng.integers(lo, hi))
            if mask[anchor]:
                tries += 1
                continue
            left = anchor
            while left > lo and cont[left]:
                left -= 1
            right, num_words = word_end(left), 1
            for i in range(left, right):
                if count >= budget:
                    break
                count += not mask[i]
                mask[i] = True
            while num_words < span_len and right < hi and count < budget:
                left2, right = right, word_end(right)
                num_words += 1
                for i in range(left2, right):
                    if count >= budget:
                        break
                    count += not mask[i]
                    mask[i] = True
        return mask

    def _bootbert_mask(self, n: int, rng: np.random.Generator) -> np.ndarray:
        mask = np.zeros(n, dtype=bool)
        num_real = n - 2
        if num_real < 1:
            return mask
        n_masked = min(num_real, max(1, int(rng.binomial(num_real, self.mask_ratio))))
        counter = 128
        while n_masked > mask.sum() and counter > 0:
            span_length = int(rng.geometric(1 / 3)) % 10
            offset = int(rng.integers(-(span_length - 1), n + span_length))
            mask[max(0, offset):min(n - 1, offset + span_length)] = True
            mask[0] = mask[n - 1] = False                   # [CLS] / [SEP] are preserved
            counter -= 1
        return mask

    def _electra_mask(self, n: int, rng: np.random.Generator) -> np.ndarray:
        mask = np.zeros(n, dtype=bool)
        if n - 2 < 1:
            return mask
        num = max(1, min(self.ELECTRA_MAX_PREDICTIONS, int(round(self.mask_ratio * n))))
        mask[1 + rng.integers(0, n - 2, num)] = True        # with replacement, as tf.random.categorical
        return mask

    def __call__(self, seqs: list[torch.Tensor]) -> dict[str, torch.Tensor]:
        rng = self._get_rng()
        B = len(seqs)
        L = max(len(s) for s in seqs)
        L = -(-L // self.pad_multiple) * self.pad_multiple
        input_ids = torch.full((B, L), self.pad_token_id, dtype=torch.long)
        attention_mask = torch.zeros(B, L, dtype=torch.long)
        span_mask = torch.zeros(B, L, dtype=torch.bool)
        span_mask2 = torch.zeros(B, L, dtype=torch.bool) if self.masking == "two_views" else None
        for i, s in enumerate(seqs):
            n = len(s)
            input_ids[i, :n] = s
            attention_mask[i, :n] = 1
            if self.masking == "spanbert":
                m = self._spanbert_mask(s.numpy(), rng)
            elif self.masking == "bootbert":
                m = self._bootbert_mask(n, rng)
            elif self.masking == "electra":
                m = self._electra_mask(n, rng)
            elif self.masking == "two_views":
                m = self._sample_mask(n, rng, rng.uniform(self.mask_ratio, self.mask_ratio_max))
                span_mask2[i, :n] = torch.from_numpy(
                    self._sample_mask(n, rng, rng.uniform(self.mask_ratio, self.mask_ratio_max)))
            else:
                m = self._sample_mask(n, rng)
            span_mask[i, :n] = torch.from_numpy(m)
        masked = input_ids.masked_fill(span_mask, self.mask_token_id)
        out = dict(input_ids=input_ids, masked_input_ids=masked, attention_mask=attention_mask, span_mask=span_mask)
        if self.masking == "bert":     # 80 / 10 / 10 among the selected positions
            u = torch.from_numpy(rng.random((B, L))).float()
            rand_tok = torch.from_numpy(rng.integers(self.first_word_id, self.vocab_size, (B, L)))
            masked = torch.where(span_mask & (u >= 0.8) & (u < 0.9), rand_tok, masked)
            out["masked_input_ids"] = torch.where(span_mask & (u >= 0.9), input_ids, masked)
        elif self.masking == "spanbert":
            out.update(self._spanbert_targets(input_ids, span_mask, rng))
        elif self.masking == "electra":       # 85% [MASK], 15% the original token
            keep = torch.from_numpy(rng.random((B, L)) >= 0.85)
            out["masked_input_ids"] = torch.where(span_mask & keep, input_ids, masked)
        elif self.masking == "two_views":
            out.update(view2_input_ids=input_ids.masked_fill(span_mask2, self.mask_token_id), span_mask2=span_mask2)
        return out

    def _spanbert_targets(self, input_ids, span_mask, rng) -> dict:
        """Per maximal masked run (= merged span): one 80/10/10 draw, and the boundary targets."""
        masked = input_ids.clone()
        left = torch.zeros_like(input_ids)
        right = torch.zeros_like(input_ids)
        pos = torch.full_like(input_ids, -1)
        sm = span_mask.numpy()
        for i in range(len(sm)):
            j, L = 0, len(sm[i])
            while j < L:
                if not sm[i, j]:
                    j += 1
                    continue
                k = j
                while k + 1 < L and sm[i, k + 1]:
                    k += 1
                u = rng.random()
                if u < 0.8:
                    masked[i, j:k + 1] = self.mask_token_id
                elif u < 0.9:
                    masked[i, j:k + 1] = torch.from_numpy(rng.integers(self.first_word_id, self.vocab_size, k + 1 - j))
                t = min(k + 1, j + self.SBO_MAX_TARGETS)
                left[i, j:t], right[i, j:t] = j - 1, k + 1
                pos[i, j:t] = torch.arange(t - j)
                j = k + 1
        return dict(masked_input_ids=masked, sbo_left=left, sbo_right=right, sbo_pos=pos)


def make_loader(data_dir, split, batch_size, num_workers=8, seed=0, train=True, **collate_kw) -> DataLoader:
    """collate_kw: SpanMaskCollator settings (mask ids, masking scheme, ratios, …)."""
    dataset = SentenceDataset(data_dir, split)
    sampler = LengthGroupedBatchSampler(dataset.lengths, batch_size, shuffle=train,
                                        drop_last=train, seed=seed)
    collator = SpanMaskCollator(seed=None if train else seed, **collate_kw)
    return DataLoader(dataset, batch_sampler=sampler, collate_fn=collator,
                      num_workers=num_workers, pin_memory=True,
                      persistent_workers=train and num_workers > 0)


def fixed_batches(data_dir, split, num_sentences, batch_size, seed=0, **collate_kw) -> list[dict]:
    """The first `num_sentences` sentences with fixed masks, for eval-mode diagnostics over time."""
    dataset = SentenceDataset(data_dir, split)
    collator = SpanMaskCollator(seed=seed, **collate_kw)
    n = min(num_sentences, len(dataset))
    return [collator([dataset[i] for i in range(s, min(s + batch_size, n))])
            for s in range(0, n, batch_size)]
