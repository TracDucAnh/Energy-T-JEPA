# centroid.py
# ─────────────────────────────────────────────────────────────────────────────
# Mechanism-level test of centroid degeneracy (proposal §2, Eq. 3).
#
# Probe set (built once, fixed): validation sentences with ONE whole word masked. A frozen
# pretrained MLM *oracle* (bert-base-uncased; used only to build this evaluation set, never
# for training) proposes the M most likely completions v_1..v_M with probabilities p_m and the
# ambiguity of the position (entropy of its full predictive distribution). Completing the
# sentence with each v_m and encoding it with the model's own target encoder gives M plausible
# targets z_1..z_M at that position — the K-completion estimator of our diagnostic study.
#
# Per probe, with ẑ_k the predictor samples (K = 1 for point predictors) and c = Σ_m p_m z_m:
#   centroid_gap  mean_k [cos(ẑ_k, c) − max_m cos(ẑ_k, z_m)]   > 0: the output sits nearer the
#                 centroid of the plausible completions than ANY completion (centroid degeneracy);
#                 < 0: it sits on a specific completion (a mode)
#   offmanifold   mean_k min_m d(ẑ_k, z_m) / mean_{m≠m'} d(z_m, z_m')   distance to the nearest
#                 plausible completion, in units of the spacing between completions
#   pred_norm     ‖mean_k ẑ_k‖ / ‖z*‖   averaging separated, normalized targets shrinks the norm
#   sample_norm   mean_k ‖ẑ_k‖ / ‖z*‖   ≈ 1 when individual outputs stay on the target manifold
#   n_modes       number of distinct nearest completions among the K samples (1 for a point)
#   tgt_alt_spread_rel  spacing of the M completions in TARGET space / spacing of unrelated tokens
#   bb_alt_spread_rel   same in the downstream feature space (backbone last layer); for every
#                 model, incl. the MLM and joint-embedding baselines. A decrease over training = the encoder MERGES
#                 distinctions between plausible completions (the collapse incentive).
# Every metric is also reported on the more ambiguous half (suffix _hi, oracle entropy ≥ median)
# and the less ambiguous half (_lo). d(·,·) is the RMS distance ‖u − v‖ / √D.
#
#   python src/centroid.py build --data_dir data/c4_sentences    # done once by run_scale.sh
# ─────────────────────────────────────────────────────────────────────────────

from __future__ import annotations

import argparse
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from transformers import BertForMaskedLM, BertTokenizerFast

from data import SentenceDataset
from diagnostics import _autocast, _fixed_rng


def probe_path(data_dir, n, m) -> Path:
    return Path(data_dir) / f"centroid_probe_n{n}_m{m}.pt"


def _pad(seqs, pad_id=0):
    L = max(len(s) for s in seqs)
    ids = torch.full((len(seqs), L), pad_id, dtype=torch.long)
    attn = torch.zeros(len(seqs), L, dtype=torch.long)
    for r, s in enumerate(seqs):
        ids[r, :len(s)], attn[r, :len(s)] = s, 1
    return ids, attn


@torch.no_grad()
def build_probe(data_dir, tokenizer, n=1024, m=8, oracle="bert-base-uncased", seed=0, device="cpu",
                batch_size=128) -> dict:
    ds = SentenceDataset(data_dir, "val")
    vocab = tokenizer.convert_ids_to_tokens(list(range(tokenizer.vocab_size)))
    word_ok = torch.tensor([i >= 999 and t.isalpha() for i, t in enumerate(vocab)])   # whole alphabetic words
    rng = np.random.default_rng(seed)
    seqs, pos = [], []
    for i in rng.permutation(len(ds)):
        x = ds[int(i)]
        if len(x) < 8:
            continue
        toks = x.tolist()
        cand = [j for j in range(1, len(toks) - 1) if word_ok[toks[j]] and not vocab[toks[j + 1]].startswith("##")]
        if cand:
            seqs.append(x)
            pos.append(cand[int(rng.integers(len(cand)))])
        if len(seqs) == n:
            break

    model = BertForMaskedLM.from_pretrained(oracle).eval().to(device)
    alt_ids, alt_p, entropy, true_in = [], [], [], []
    for s in range(0, len(seqs), batch_size):
        ids, attn = _pad(seqs[s:s + batch_size])
        j = torch.tensor(pos[s:s + batch_size])
        rows = torch.arange(len(j))
        true = ids[rows, j].clone()
        ids[rows, j] = tokenizer.mask_token_id
        logp = model(input_ids=ids.to(device), attention_mask=attn.to(device)).logits[rows, j].float().log_softmax(-1).cpu()
        entropy.append(-(logp.exp() * logp).sum(-1))
        p = logp.exp().masked_fill(~word_ok, 0)
        top = p.topk(m, dim=-1)
        alt_ids.append(top.indices)
        alt_p.append(top.values / top.values.sum(-1, keepdim=True))
        true_in.append((top.indices == true[:, None]).any(-1))
    del model
    return dict(ids=seqs, pos=torch.tensor(pos), alt_ids=torch.cat(alt_ids), alt_p=torch.cat(alt_p),
                entropy=torch.cat(entropy), true_in_alts=torch.cat(true_in), oracle=oracle)


def load_probe(data_dir, tokenizer, n=1024, m=8, oracle="bert-base-uncased", device="cpu") -> dict:
    path = probe_path(data_dir, n, m)
    if not path.exists():
        torch.save(build_probe(data_dir, tokenizer, n, m, oracle, device=device), path)
    return torch.load(path, weights_only=False)


# ── metrics ───────────────────────────────────────────────────────────────────

def _rms(x):
    return x.pow(2).mean(-1).sqrt()


def _pair_spread(z):
    """Mean RMS distance between the M completions of each probe: [B, M, D] → [B]."""
    M = z.shape[1]
    d = torch.cdist(z, z) / z.shape[-1] ** 0.5
    return d.sum((1, 2)) / (M * (M - 1))


def _ref_spread(z, seed=0):
    """Mean RMS distance between the true-completion vectors of unrelated probes (scalar)."""
    g = torch.Generator().manual_seed(seed)
    perm = torch.randperm(len(z), generator=g)
    keep = perm != torch.arange(len(z))
    return float(_rms(z[keep] - z[perm[keep]]).mean())


@torch.no_grad()
def centroid_stats(model, probe, device, amp_dtype=torch.bfloat16, eval_encoder="target", mask_token_id=103,
                   batch_size=64, return_units=False):
    """`cd/*` summary statistics (overall, _hi, _lo); with return_units also the per-probe arrays."""
    was_training = model.training
    model.eval()
    has_pred = hasattr(model, "predict_samples")
    backbone = model.backbone(eval_encoder)
    rows = defaultdict(list)
    n, M = len(probe["ids"]), probe["alt_ids"].shape[1]

    with _fixed_rng(device):
        torch.manual_seed(0)
        for s in range(0, n, batch_size):
            idx = list(range(s, min(s + batch_size, n)))
            ids, attn = _pad([probe["ids"][i] for i in idx])
            ids, attn = ids.to(device), attn.to(device)
            j = probe["pos"][idx].to(device)
            B, ar = len(idx), torch.arange(len(idx), device=device)
            ids_alt = ids.repeat_interleave(M, 0)
            j_rep, ar_rep = j.repeat_interleave(M), torch.arange(B * M, device=device)
            ids_alt[ar_rep, j_rep] = probe["alt_ids"][idx].to(device).flatten()
            attn_alt = attn.repeat_interleave(M, 0)

            with _autocast(device, amp_dtype):
                hb_alt = backbone(input_ids=ids_alt, attention_mask=attn_alt).last_hidden_state.float()[ar_rep, j_rep]
                hb_true = backbone(input_ids=ids, attention_mask=attn).last_hidden_state.float()[ar, j]
            D = hb_alt.shape[-1]
            hb_alt, hb_true = F.layer_norm(hb_alt, (D,)).view(B, M, D), F.layer_norm(hb_true, (D,))
            rows["bb_alt_spread"].append(_pair_spread(hb_alt).cpu())
            rows["_bb_true"].append(hb_true.cpu())

            if has_pred:
                span = torch.zeros_like(ids, dtype=torch.bool)
                span[ar, j] = True
                masked = ids.masked_fill(span, mask_token_id)
                with _autocast(device, amp_dtype):
                    z_alt = model.encode_targets(ids_alt, attn_alt).float()[ar_rep, j_rep].view(B, M, -1)
                    z_true = model.encode_targets(ids, attn).float()[ar, j]
                    samples = model.predict_samples(masked, attn, span).float()          # [K, B, D]
                p = probe["alt_p"][idx].to(device)
                c = (p.unsqueeze(-1) * z_alt).sum(1)
                sn, an = F.normalize(samples, dim=-1), F.normalize(z_alt, dim=-1)
                cos_alt = torch.einsum("kbd,bmd->kbm", sn, an)
                cos_c = (sn * F.normalize(c, dim=-1).unsqueeze(0)).sum(-1)
                dist = _rms(samples.unsqueeze(2) - z_alt.unsqueeze(0))                    # [K, B, M]
                spread = _pair_spread(z_alt)
                nearest = dist.argmin(-1)                                                 # [K, B]
                rows["centroid_gap"].append((cos_c - cos_alt.max(-1).values).mean(0).cpu())
                rows["offmanifold"].append((dist.min(-1).values.mean(0) / spread).cpu())
                rows["pred_norm"].append((_rms(samples.mean(0)) / _rms(z_true)).cpu())
                rows["sample_norm"].append((_rms(samples).mean(0) / _rms(z_true)).cpu())
                rows["n_modes"].append((F.one_hot(nearest, M).sum(0) > 0).sum(-1).float().cpu())
                rows["pred_cos"].append(F.cosine_similarity(samples.mean(0), z_true, dim=-1).cpu())
                rows["tgt_alt_spread"].append(spread.cpu())
                rows["_tgt_true"].append(z_true.cpu())
    model.train(was_training)

    units = {k: torch.cat(v).numpy() for k, v in rows.items() if not k.startswith("_")}
    units["bb_alt_spread_rel"] = units.pop("bb_alt_spread") / _ref_spread(torch.cat(rows["_bb_true"]))
    if has_pred:
        units["tgt_alt_spread_rel"] = units.pop("tgt_alt_spread") / _ref_spread(torch.cat(rows["_tgt_true"]))
    ent = probe["entropy"].numpy()
    hi = ent >= np.median(ent)
    stats = {}
    for k, v in units.items():
        stats[f"cd/{k}"], stats[f"cd/{k}_hi"], stats[f"cd/{k}_lo"] = float(v.mean()), float(v[hi].mean()), float(v[~hi].mean())
    if return_units:
        return stats, dict(units, entropy=ent)
    return stats


def main():
    p = argparse.ArgumentParser()
    sub = p.add_subparsers(dest="cmd", required=True)
    b = sub.add_parser("build", help="build and cache the probe set (needs the oracle MLM)")
    b.add_argument("--data_dir", required=True)
    b.add_argument("--n", type=int, default=1024)
    b.add_argument("--alternatives", type=int, default=8)
    b.add_argument("--oracle", default="bert-base-uncased")
    b.add_argument("--tokenizer", default="bert-base-uncased")
    args = p.parse_args()
    tok = BertTokenizerFast.from_pretrained(args.tokenizer)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    probe = load_probe(args.data_dir, tok, args.n, args.alternatives, args.oracle, device)
    ent = probe["entropy"]
    print(f"probe set: {len(probe['ids'])} positions × {probe['alt_ids'].shape[1]} completions | oracle entropy "
          f"median {ent.median():.2f} nats | true word among the completions: {100 * probe['true_in_alts'].float().mean():.0f}%"
          f"  → {probe_path(args.data_dir, args.n, args.alternatives)}")


if __name__ == "__main__":
    main()
