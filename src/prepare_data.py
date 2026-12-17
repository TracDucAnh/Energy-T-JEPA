# prepare_data.py
# ─────────────────────────────────────────────────────────────────────────────
# Build the pretraining corpus: ~1M English sentences split from C4 (streamed),
# deduplicated, then pre-tokenized with the bert-base-uncased vocabulary.
#
# Output (in --out_dir):
#   train.txt / val.txt                 one sentence per line
#   {split}_ids.npy      uint16  [T]    flat token ids incl. [CLS] ... [SEP]
#   {split}_offsets.npy  int64   [N+1]  sentence i = ids[offsets[i]:offsets[i+1]]
#   meta.json
#
#   python src/prepare_data.py --out_dir data/c4_sentences
#   python src/prepare_data.py --out_dir data/c4_heldout --split validation --num_train 0   # held out of every
#       corpus built from C4's train split (1M, 10M): probes for checkpoints of any scale (uncertainty.py)
# ─────────────────────────────────────────────────────────────────────────────

from __future__ import annotations

import argparse
import json
import random
import re
from pathlib import Path

import numpy as np
from datasets import load_dataset
from transformers import BertTokenizerFast

SENT_SPLIT = re.compile(r"(?<=[.!?])\s+(?=[\"'(\[]?[A-Z0-9])")
BAD_SUBSTRINGS = ("http", "www.", "{", "}", "|", "@", "javascript", "cookie", "lorem ipsum")


def keep_sentence(s: str, min_words: int, max_words: int) -> bool:
    n = len(s.split())
    if n < min_words or n > max_words:
        return False
    if s[-1] not in ".!?\"'" or not (s[0].isupper() or s[0] in "\"'("):
        return False
    low = s.lower()
    if any(b in low for b in BAD_SUBSTRINGS):
        return False
    return sum(c.isascii() for c in s) / len(s) > 0.98


def iter_sentences(ds, min_words, max_words):
    for doc in ds:
        for line in doc["text"].split("\n"):
            for s in SENT_SPLIT.split(line.strip()):
                s = " ".join(s.split())
                if s and keep_sentence(s, min_words, max_words):
                    yield s


def tokenize_split(sentences, tokenizer, max_length, out_dir: Path, split: str, chunk=20_000):
    # one uint16 array per chunk: a flat Python list of ids would need ~30 GB at 30M sentences
    ids, lengths = [], []
    for i in range(0, len(sentences), chunk):
        enc = tokenizer(sentences[i:i + chunk], truncation=True, max_length=max_length,
                        add_special_tokens=True)["input_ids"]
        ids.append(np.fromiter((t for e in enc for t in e), dtype=np.uint16))   # vocab 30522 < 65536
        lengths.append(np.fromiter((len(e) for e in enc), dtype=np.int64, count=len(enc)))
    ids = np.concatenate(ids)
    offsets = np.concatenate([[0], np.cumsum(np.concatenate(lengths))]).astype(np.int64)
    np.save(out_dir / f"{split}_ids.npy", ids)
    np.save(out_dir / f"{split}_offsets.npy", offsets)
    lengths = np.diff(offsets)
    return dict(num_sentences=len(lengths), num_tokens=int(lengths.sum()),
                mean_len=float(lengths.mean()), p99_len=float(np.percentile(lengths, 99)))


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--out_dir", default="data/c4_sentences")
    p.add_argument("--dataset", default="allenai/c4")
    p.add_argument("--dataset_config", default="en")
    p.add_argument("--split", default="train", help="C4 split to stream; validation is disjoint from train")
    p.add_argument("--num_train", type=int, default=1_000_000)
    p.add_argument("--num_val", type=int, default=20_000)
    p.add_argument("--min_words", type=int, default=6)
    p.add_argument("--max_words", type=int, default=64)
    p.add_argument("--max_length", type=int, default=128)
    p.add_argument("--tokenizer", default="bert-base-uncased")
    p.add_argument("--seed", type=int, default=0)
    args = p.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    target = args.num_train + args.num_val

    ds = load_dataset(args.dataset, args.dataset_config, split=args.split, streaming=True)
    seen, sentences = set(), []
    for s in iter_sentences(ds, args.min_words, args.max_words):
        h = hash(s.lower())
        if h in seen:
            continue
        seen.add(h)
        sentences.append(s)
        if len(sentences) % 200_000 == 0:
            print(f"  collected {len(sentences):,} / {target:,} sentences")
        if len(sentences) >= target:
            break
    del seen

    random.Random(args.seed).shuffle(sentences)
    splits = {"val": sentences[:args.num_val], "train": sentences[args.num_val:]}

    tokenizer = BertTokenizerFast.from_pretrained(args.tokenizer)
    tokenizer.save_pretrained(out_dir / "tokenizer")
    meta = dict(source=f"{args.dataset}/{args.dataset_config}/{args.split}", tokenizer=args.tokenizer,
                max_length=args.max_length)
    for split, sents in splits.items():
        if not sents:                                   # --num_train 0: a validation-only corpus
            continue
        with open(out_dir / f"{split}.txt", "w", encoding="utf-8") as f:
            for i in range(0, len(sents), 100_000):
                f.write("\n".join(sents[i:i + 100_000]) + "\n")
        meta[split] = tokenize_split(sents, tokenizer, args.max_length, out_dir, split)
        print(f"  {split}: {meta[split]}")
    (out_dir / "meta.json").write_text(json.dumps(meta, indent=2))
    print(f"Done → {out_dir}")


if __name__ == "__main__":
    main()
