# sphere_embeddings.py
# ─────────────────────────────────────────────────────────────────────────────
# Real embeddings for the sphere figure (plot_sphere.py). For each trained T-JEPA arm under
# --run_root (its last.pt) and each probe — a sentence with one masked word and its plausible
# completions — saves
#   z_alt    [M, D]  the targets of the M completions (the sentence completed with each word,
#                    encoded by the model's own target encoder, at the masked position)
#   samples  [K, D]  the predictor's outputs at that position from the masked sentence
#                    (Energy T-JEPA: K = --samples noise draws; point predictors: K = 1)
# Probes: the hook sentence of Figure 1 and the most ambiguous probes of the centroid probe set
# (centroid.py; oracle completions, top --alternatives).
# Pooled over many sentences ("global", the figure that covers the whole sphere): positions of
# --sentences validation sentences masked one at a time, at most --per_type per word piece (so that many
# token types appear, not mostly "the" and ".") and --max_positions in all; at each position the target
# and the predictor's outputs (Energy T-JEPA: its training K samples). To keep the file small, both are
# stored as coordinates on the top --dims uncentered singular directions of the targets:
#   global/targets [N, dims]   global/outputs [N·K, dims] (position-major)   global/sv [dims]
#   global/token_ids [N] (the masked word piece of each position)
# --source ud: the positions come from UD English EWT instead, one-piece words only, at most --per_pos
#   per gold UPOS tag (and --per_type per word piece); global/upos [N] holds the tags.
#
#   python src/sphere_embeddings.py --run_root runs/sphere_1M_10ep --out runs/sphere_1M_10ep/sphere_embeddings.npz
# ─────────────────────────────────────────────────────────────────────────────

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import torch
from transformers import BertTokenizerFast

from collections import Counter

from centroid import _pad, probe_path
from data import SentenceDataset
from downstream import TASKS, UPOS, _load_split
from pretrain import build_model

ARMS = ["naive_tjepa", "mse_topk", "energy_topk_K16b15"]
HOOK = ("she drank a cup of [MASK], which is hot and smells good.", ["coffee", "tea", "milk", "chocolate"])


def probes(tok, cfg, n_extra: int, m: int) -> list[dict]:
    """[{name, ids, pos, alt_ids, words}]: the hook sentence, then the most ambiguous centroid probes."""
    ids = tok(HOOK[0])["input_ids"]
    alt = tok.convert_tokens_to_ids(HOOK[1])
    assert tok.unk_token_id not in alt, "every hook completion must be one word piece"
    out = [dict(name="hook", ids=ids, pos=ids.index(tok.mask_token_id), alt_ids=alt, words=HOOK[1])]
    lg = cfg["logging"]
    path = probe_path(cfg["data"]["data_dir"], lg["centroid_probes"], lg["centroid_alternatives"])
    if n_extra and path.exists():
        pr = torch.load(path, weights_only=False)
        for i in pr["entropy"].argsort(descending=True)[:n_extra].tolist():
            a = pr["alt_ids"][i][:m].tolist()
            out.append(dict(name=f"probe{i}", ids=pr["ids"][i].tolist(), pos=int(pr["pos"][i]), alt_ids=a,
                            words=tok.convert_ids_to_tokens(a)))
    return out


@torch.no_grad()
def embed(model, probe, mask_id, samples, device):
    ids = torch.tensor([probe["ids"]], device=device)
    attn = torch.ones_like(ids)
    j, M = probe["pos"], len(probe["alt_ids"])
    ids_alt = ids.repeat(M, 1)
    ids_alt[:, j] = torch.tensor(probe["alt_ids"], device=device)
    z_alt = model.encode_targets(ids_alt, attn.repeat(M, 1))[:, j]            # [M, D]
    span = torch.zeros_like(ids, dtype=torch.bool)
    span[0, j] = True
    if model.num_samples > 1:                       # stochastic predictor: draw many samples
        model.num_samples = samples
    preds = model.predict_samples(ids.masked_fill(span, mask_id), attn, span)  # [K, 1, D]
    return z_alt.float().cpu().numpy(), preds[:, 0].float().cpu().numpy()


def pooled_positions(cfg, n_sent, per_type, max_pos, seed=0):
    """(sentence ids, masked position) pairs over n_sent validation sentences, every token but
    [CLS]/[SEP] in a random order, at most `per_type` positions per word piece and `max_pos` in all:
    without the cap a few frequent words (the, to, ".") would make up most of the positions."""
    ds = SentenceDataset(cfg["data"]["data_dir"], "val")
    rng = np.random.default_rng(seed)
    count, rows = {}, []
    for i in rng.permutation(min(n_sent, len(ds))):
        x = ds[int(i)]
        for j in rng.permutation(np.arange(1, len(x) - 1)):
            t = int(x[j])
            if count.get(t, 0) < per_type:
                count[t] = count.get(t, 0) + 1
                rows.append((x, int(j)))
        if len(rows) >= max_pos:
            break
    return rows[:max_pos]


def pos_positions(tok, per_pos, per_type, max_pos, max_length=128, seed=0):
    """(sentence ids, masked position, UPOS id) over UD English EWT (train, gold tags): words that are a
    single word piece (so one masked token is one word), at most `per_pos` per UPOS tag and `per_type` per
    word piece, so that every tag, not only nouns and function words, is represented."""
    d = _load_split(TASKS["pos"], "train")
    tag_id = {t: i for i, t in enumerate(UPOS)}
    rng = np.random.default_rng(seed)
    n_tag, n_type, rows = Counter(), Counter(), []
    for i in rng.permutation(len(d)):
        ex = d[int(i)]
        tags = [t if isinstance(t, int) else tag_id.get(t, -1) for t in ex["upos"]]
        enc = tok(list(ex["tokens"]), is_split_into_words=True, truncation=True, max_length=max_length)
        wid, ids = enc.word_ids(), torch.tensor(enc["input_ids"])
        pieces = Counter(w for w in wid if w is not None)
        for j in rng.permutation(len(wid)):
            w = wid[j]
            if w is None or pieces[w] != 1 or tags[w] < 0:
                continue
            t, y = int(ids[j]), tags[w]
            if n_tag[y] < per_pos and n_type[t] < per_type:
                n_tag[y] += 1
                n_type[t] += 1
                rows.append((ids, int(j), y))
        if len(rows) >= max_pos:
            break
    return rows[:max_pos]


@torch.no_grad()
def global_embed(model, rows, mask_id, dims, device, batch_size=256):
    """Targets [N, dims] and outputs [N·K, dims] (position-major: the K outputs of a position are
    consecutive) at the given masked positions."""
    targets, outputs = [], []
    for s in range(0, len(rows), batch_size):
        chunk = rows[s:s + batch_size]
        ids, attn = _pad([r[0] for r in chunk])
        ids, attn = ids.to(device), attn.to(device)
        j = torch.tensor([r[1] for r in chunk], device=device)
        ar = torch.arange(len(chunk), device=device)
        span = torch.zeros_like(ids, dtype=torch.bool)
        span[ar, j] = True
        with torch.autocast(device_type=torch.device(device).type, dtype=torch.bfloat16):
            targets.append(model.encode_targets(ids, attn).float()[ar, j])
            preds = model.predict_samples(ids.masked_fill(span, mask_id), attn, span).float()   # [K, b, D]
            outputs.append(preds.transpose(0, 1).flatten(0, 1))
    targets, outputs = torch.cat(targets), torch.cat(outputs)
    _, sv, vh = torch.linalg.svd(targets, full_matrices=False)
    basis = vh[:dims]
    return (targets @ basis.T).cpu().numpy(), (outputs @ basis.T).cpu().numpy(), sv[:dims].cpu().numpy()


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--run_root", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--samples", type=int, default=1000)
    p.add_argument("--extra_probes", type=int, default=8)
    p.add_argument("--alternatives", type=int, default=4)
    p.add_argument("--sentences", type=int, default=20000, help="pooled figure: validation sentences")
    p.add_argument("--per_type", type=int, default=16, help="pooled figure: masked positions per word piece")
    p.add_argument("--max_positions", type=int, default=30000, help="pooled figure: masked positions in all")
    p.add_argument("--dims", type=int, default=16, help="pooled figure: stored singular directions")
    p.add_argument("--source", choices=["c4", "ud"], default="c4",
                   help="pooled figure: C4 validation sentences, or UD English EWT with gold POS tags")
    p.add_argument("--per_pos", type=int, default=2000, help="pooled figure (ud): masked positions per UPOS tag")
    args = p.parse_args()
    device = "cuda" if torch.cuda.is_available() else "cpu"
    arrays, probe_list, rows = {}, None, None
    for arm in ARMS:
        ckpt_path = Path(args.run_root) / arm / "last.pt"
        if not ckpt_path.exists():
            print(f"no {ckpt_path}, skipped")
            continue
        ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
        cfg = ckpt["cfg"]
        model = build_model(cfg, "ema")
        model.load_state_dict(ckpt["model"])
        model.eval().to(device)
        tok = BertTokenizerFast.from_pretrained(cfg["data"]["tokenizer"])
        probe_list = probe_list or probes(tok, cfg, args.extra_probes, args.alternatives)
        torch.manual_seed(0)
        for pr in probe_list:
            z_alt, samples = embed(model, pr, tok.mask_token_id, args.samples, device)
            arrays[f"{arm}/{pr['name']}/z_alt"], arrays[f"{arm}/{pr['name']}/samples"] = z_alt, samples
        model.num_samples = cfg["loss"]["num_samples"] if model.num_samples > 1 else 1   # training K
        if rows is None:                              # the same positions for every model
            rows = (pos_positions(tok, args.per_pos, args.per_type, args.max_positions) if args.source == "ud"
                    else pooled_positions(cfg, args.sentences, args.per_type, args.max_positions))
            arrays["global/token_ids"] = np.array([int(r[0][r[1]]) for r in rows])
            if args.source == "ud":
                arrays["global/upos"] = np.array([r[2] for r in rows])
                arrays["global/upos_names"] = np.array(UPOS)
                print("positions per UPOS tag:", dict(Counter(UPOS[r[2]] for r in rows)))
        t, o, sv = global_embed(model, rows, tok.mask_token_id, args.dims, device)
        arrays[f"{arm}/global/targets"], arrays[f"{arm}/global/sv"] = t, sv
        arrays[f"{arm}/global/outputs"] = o.astype(np.float16)              # the largest array: half precision
        print(f"{arm}: pooled {len(t):,} positions, {len(o):,} outputs")
        arrays[f"{arm}/epoch"] = np.array(ckpt["epoch"])
        print(f"{arm}: epoch {ckpt['epoch']}, {len(probe_list)} probes, {samples.shape[0]} outputs per probe")
        del model
    for pr in probe_list or []:                     # the sentence as shown: the probed word masked
        shown = list(pr["ids"])
        shown[pr["pos"]] = tok.mask_token_id
        arrays[f"probe/{pr['name']}/words"] = np.array(pr["words"])
        arrays[f"probe/{pr['name']}/sentence"] = np.array(tok.decode(shown[1:-1]))
    np.savez(args.out, **arrays)
    print(f"saved {args.out}")


if __name__ == "__main__":
    main()
