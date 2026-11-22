# data.py
# ─────────────────────────────────────────────────────────────────────────────
# Pre-tokenized sentence dataset + span-mask collator for Energy T-JEPA.
#
# Each batch (dict, dynamic padding to a multiple of 8):
#   input_ids         [B, L]  clean sentence  (target encoder input)
#   masked_input_ids  [B, L]  spans replaced by [MASK]  (context encoder input)
#   attention_mask    [B, L]
#   span_mask         [B, L]  bool, True on masked positions (= target set T)
# ─────────────────────────────────────────────────────────────────────────────

from __future__ import annotations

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
    Span masking: per sentence, mask ≈ mask_ratio of the real tokens (never
    [CLS]/[SEP]/[PAD]) with non-overlapping spans, length ~ U[1, max_span_length].

    masking="bert" (the data2vec / BERT recipe): mask_ratio of the real tokens chosen
    individually; of those, 80% → [MASK], 10% → a random token, 10% unchanged. All of
    them are prediction targets (`span_mask`).

    The RNG is created lazily inside each DataLoader worker (seeded from
    torch.initial_seed(), which differs per worker and per epoch), so workers
    never produce identical masks. Pass `seed` for fixed masks (validation).
    """

    def __init__(self, mask_token_id: int, pad_token_id: int = 0, mask_ratio: float = 0.25,
                 max_span_length: int = 5, seed: int | None = None, pad_multiple: int = 8,
                 masking: str = "span", vocab_size: int = 30522, first_word_id: int = 999):
        if masking not in ("span", "bert"):
            raise ValueError(f"masking must be 'span' or 'bert', got {masking!r}")
        self.mask_token_id, self.pad_token_id = mask_token_id, pad_token_id
        self.mask_ratio, self.max_span_length = mask_ratio, max_span_length
        self.masking, self.vocab_size, self.first_word_id = masking, vocab_size, first_word_id
        self.seed, self.pad_multiple = seed, pad_multiple
        self._rng = None

    def _get_rng(self) -> np.random.Generator:
        if self._rng is None:
            info = get_worker_info()
            base = self.seed if self.seed is not None else torch.initial_seed()
            self._rng = np.random.default_rng([base, info.id if info else 0])
        return self._rng

    def _sample_mask(self, n: int, rng: np.random.Generator) -> np.ndarray:
        """n = sentence length incl. [CLS] and [SEP]; maskable positions are 1..n-2."""
        mask = np.zeros(n, dtype=bool)
        num_real = n - 2
        if num_real < 1:
            return mask
        budget = max(1, int(round(self.mask_ratio * num_real)))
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

    def __call__(self, seqs: list[torch.Tensor]) -> dict[str, torch.Tensor]:
        rng = self._get_rng()
        B = len(seqs)
        L = max(len(s) for s in seqs)
        L = -(-L // self.pad_multiple) * self.pad_multiple
        input_ids = torch.full((B, L), self.pad_token_id, dtype=torch.long)
        attention_mask = torch.zeros(B, L, dtype=torch.long)
        span_mask = torch.zeros(B, L, dtype=torch.bool)
        for i, s in enumerate(seqs):
            n = len(s)
            input_ids[i, :n] = s
            attention_mask[i, :n] = 1
            span_mask[i, :n] = torch.from_numpy(self._sample_mask(n, rng))
        masked = input_ids.masked_fill(span_mask, self.mask_token_id)
        if self.masking == "bert":     # 80 / 10 / 10 among the selected positions
            u = torch.from_numpy(rng.random((B, L))).float()
            rand_tok = torch.from_numpy(rng.integers(self.first_word_id, self.vocab_size, (B, L)))
            masked = torch.where(span_mask & (u >= 0.8) & (u < 0.9), rand_tok, masked)
            masked = torch.where(span_mask & (u >= 0.9), input_ids, masked)
        return dict(
            input_ids=input_ids,
            masked_input_ids=masked,
            attention_mask=attention_mask,
            span_mask=span_mask,
        )


def make_loader(data_dir, split, batch_size, mask_token_id, pad_token_id=0, mask_ratio=0.25,
                max_span_length=5, num_workers=8, seed=0, train=True, masking="span",
                vocab_size=30522) -> DataLoader:
    dataset = SentenceDataset(data_dir, split)
    sampler = LengthGroupedBatchSampler(dataset.lengths, batch_size, shuffle=train,
                                        drop_last=train, seed=seed)
    collator = SpanMaskCollator(mask_token_id, pad_token_id, mask_ratio, max_span_length,
                                seed=None if train else seed, masking=masking, vocab_size=vocab_size)
    return DataLoader(dataset, batch_sampler=sampler, collate_fn=collator,
                      num_workers=num_workers, pin_memory=True,
                      persistent_workers=train and num_workers > 0)


def fixed_batches(data_dir, split, num_sentences, batch_size, mask_token_id, pad_token_id=0,
                  mask_ratio=0.25, max_span_length=5, seed=0, masking="span", vocab_size=30522) -> list[dict]:
    """The first `num_sentences` sentences with fixed masks, for eval-mode diagnostics over time."""
    dataset = SentenceDataset(data_dir, split)
    collator = SpanMaskCollator(mask_token_id, pad_token_id, mask_ratio, max_span_length, seed=seed,
                                masking=masking, vocab_size=vocab_size)
    n = min(num_sentences, len(dataset))
    return [collator([dataset[i] for i in range(s, min(s + batch_size, n))])
            for s in range(0, n, batch_size)]
