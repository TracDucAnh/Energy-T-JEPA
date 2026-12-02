# qualitative_neighbors.py
# ─────────────────────────────────────────────────────────────────────────────
# Qualitative predictions (paper/further_analysis.tex, tab:qualitative). For a few sentences with one masked
# word, a frozen masked language model (the oracle of centroid.py) proposes the --candidates most likely
# whole-word completions; each candidate completes the sentence and is encoded by the model's own target
# encoder. Then
#   Energy T-JEPA      every one of --samples predictor samples is assigned to its nearest candidate (cosine);
#                      the table lists the candidates with the largest shares
#   T-JEPA MSE top-k   its single output: the three nearest candidates and its cosine to their centroid
# GPU; reads <run_root>/<arm>/last.pt (as sphere_embeddings.py).
#
#   python src/qualitative_neighbors.py --run_root runs/full_metric_10M --out results/full_metric_10M/qualitative.md
# ─────────────────────────────────────────────────────────────────────────────

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import torch
from transformers import BertForMaskedLM, BertTokenizerFast

from pretrain import build_model
from sphere_embeddings import embed

ARMS = {"mse_topk": "T-JEPA MSE top-k", "energy_topk_K16b15": "Energy T-JEPA, K=16, beta=1.5"}
SENTENCES = [
    "she drank a cup of [MASK], which is hot and smells good.",
    "he plays the [MASK] in a small jazz band.",
    "we took a [MASK] to the airport this morning.",
    "the [MASK] was closed because of the snow.",
    "she opened the [MASK] and let the cat in.",
]


@torch.no_grad()
def candidates(oracle, tok, ids, pos, n, device):
    """The n most likely whole-word completions of the oracle and their renormalized probabilities."""
    vocab = tok.convert_ids_to_tokens(list(range(tok.vocab_size)))
    ok = torch.tensor([i >= 999 and t.isalpha() for i, t in enumerate(vocab)], device=device)
    logits = oracle(input_ids=torch.tensor([ids], device=device)).logits[0, pos]
    p = logits.softmax(-1).masked_fill(~ok, 0)
    top = p.topk(n)
    return top.indices.tolist(), (top.values / top.values.sum()).cpu().numpy()


def unit(x):
    return x / np.linalg.norm(x, axis=-1, keepdims=True)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--run_root", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--candidates", type=int, default=30)
    p.add_argument("--samples", type=int, default=1000)
    p.add_argument("--oracle", default="bert-base-uncased")
    args = p.parse_args()
    device = "cuda" if torch.cuda.is_available() else "cpu"
    tok = BertTokenizerFast.from_pretrained("bert-base-uncased")
    oracle = BertForMaskedLM.from_pretrained(args.oracle).eval().to(device)
    probes = []
    for text in SENTENCES:
        ids = tok(text)["input_ids"]
        pos = ids.index(tok.mask_token_id)
        alt, prob = candidates(oracle, tok, ids, pos, args.candidates, device)
        probes.append(dict(text=text, ids=ids, pos=pos, alt_ids=alt, prob=prob, words=tok.convert_ids_to_tokens(alt)))
    del oracle

    cells = {pr["text"]: {} for pr in probes}
    for arm, label in ARMS.items():
        path = Path(args.run_root) / arm / "last.pt"
        if not path.exists():
            print(f"no {path}, skipped")
            continue
        ckpt = torch.load(path, map_location="cpu", weights_only=False)
        model = build_model(ckpt["cfg"], "ema")
        model.load_state_dict(ckpt["model"])
        model.eval().to(device)
        torch.manual_seed(0)
        for pr in probes:
            z, s = embed(model, pr, tok.mask_token_id, args.samples, device)
            cos = unit(s) @ unit(z).T                                   # [K, M]
            if len(s) == 1:                                             # point predictor
                order = np.argsort(-cos[0])[:3]
                cen = unit((pr["prob"][:, None] * z).sum(0))
                cells[pr["text"]][arm] = (", ".join(f"{pr['words'][i]} ({cos[0, i]:.2f})" for i in order)
                                          + f"; centroid {float(unit(s[0]) @ cen):.2f}")
            else:
                share = np.bincount(cos.argmax(1), minlength=len(z)) / len(s)
                order = np.argsort(-share)[:5]
                cells[pr["text"]][arm] = ", ".join(f"{pr['words'][i]} {100 * share[i]:.0f}%" for i in order if share[i] > 0)
        print(f"{label}: done")
        del model

    L = ["# Qualitative predictions", "",
         f"Candidates: the {args.candidates} most likely whole-word completions of `{args.oracle}`. Energy T-JEPA: "
         f"share of {args.samples} samples nearest to each candidate (top 5). T-JEPA MSE top-k: the three nearest "
         "candidates (cosine) and the cosine of its output to the probability-weighted centroid of the candidates.", "",
         "| context | oracle top 5 | " + " | ".join(ARMS.values()) + " |", "|---|---|" + "---|" * len(ARMS)]
    for pr in probes:
        L.append(f"| {pr['text']} | {', '.join(pr['words'][:5])} | "
                 + " | ".join(cells[pr["text"]].get(a, "–") for a in ARMS) + " |")
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text("\n".join(L) + "\n")
    print(f"saved {out}")


if __name__ == "__main__":
    main()
