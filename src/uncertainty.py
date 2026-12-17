# uncertainty.py
# ─────────────────────────────────────────────────────────────────────────────
# Uncertainty quantification of the predictors (docs/UNCERTAINTY.md) on the centroid probes of centroid.py:
# one whole word masked, the oracle's 8 completions v_1..v_8 with probabilities p_m, and the entropy of the
# position. Each model is scored in its own target space: z_m = its target encoder on the sentence completed
# with v_m, z* = on the sentence as written, ẑ_1..ẑ_K its predictor samples (K = 1 for a point predictor).
#
#   H1  calibration over the 8 completions (every model): q_m = mean_k softmax_m(−d(ẑ_k, z_m)^p / T); BERT:
#       softmax of its MLM logits restricted to the 8, divided by T. T (and p ∈ {1, 2}) fit on one half of the
#       probes and scored on the other (2-fold). NLL of the word as written (probes where it is one of the 8),
#       ECE (10 bins) and accuracy of the top completion.
#   H2  spread–skill (energy): spread = mean_{k≠l} d(ẑ_k, ẑ_l), skill = mean_k d(ẑ_k, z*); equal in expectation
#       when the samples are calibrated (E d(X, X') = E d(X, Z) for X, X', Z i.i.d.), checked per spread decile.
#   H3  mode coverage (ambiguous half, ≥ 2 completions with p_m ≥ 0.1): recall of those completions among the
#       nearest completions of the samples, with offmanifold (centroid.py) against covering by noise.
# H1 and H3 on all probes, the ambiguous half (_hi, oracle entropy ≥ median) and the rest (_lo); energy minus
# each other model with a paired bootstrap over probes (95% CI). d(·,·) is the RMS distance ‖u − v‖ / √D.
#
#   python src/uncertainty.py collect --ckpt energy_topk_K16b15=<.pt> mse_topk=<.pt> d2v=<.pt> bert_mlm=<.pt> \
#       --data_dir data/c4_sentences_1M --n 8192 --out_dir results/uncertainty_1M        # GPU
#   python src/uncertainty.py analyze --out_dir results/uncertainty_1M                    # CPU, one seed
#   python src/uncertainty.py summarize --seed_dirs results/uncertainty_1M results/uncertainty_1M_seed{1,2} \
#       --out_dir results/uncertainty_1M_seeds                                            # CPU, over seeds
#   python src/uncertainty.py compare --dirs 1M=results/uncertainty_1M_heldout 10M=results/uncertainty_10M_heldout \
#       --out_dir results/uncertainty_scales                                              # CPU, over scales
#       (the same probes in every folder, e.g. C4 validation: prepare_data.py --split validation; 10M minus 1M
#       of the same model with a paired bootstrap over probes)
#   → probe.npz, units_<arm>.npz, checks.json (collect); uncertainty.md, metrics.json, fig_uncertainty.{png,pdf}
#     (analyze); uncertainty_seeds.md, fig_uncertainty.{png,pdf} (summarize)
# ─────────────────────────────────────────────────────────────────────────────

from __future__ import annotations

import argparse
import json
from collections import defaultdict
from pathlib import Path

import numpy as np

ENERGY = "energy_topk_K16b15"
NAMES = {ENERGY: "Energy T-JEPA", "mse_topk": "T-JEPA MSE top-k", "d2v": "Data2vec", "bert_mlm": "BERT"}
PLAUSIBLE = 0.1          # H3: a completion with oracle probability ≥ this is plausible
BINS = 10
BOOT = 2000
DIST_KEYS = ("dist_alt", "dist_true", "dist_alt_ctrl")   # [K, N, ...]: probes on axis 1


# ── collect (GPU) ─────────────────────────────────────────────────────────────

def collect_arm(model, probe, device, batch_size=64, mask_token_id=103) -> dict:
    """Per-probe arrays of one model: dist_alt [K, N, M], dist_true [K, N], spread [N], alt_spacing [N]
    (predictor models) or logp_alt [N, M] (BERT)."""
    import torch
    from centroid import _pad, _pair_spread, _rms
    from diagnostics import _autocast, _fixed_rng
    model.eval()
    mlm = not hasattr(model, "predict_samples")
    n, M = len(probe["ids"]), probe["alt_ids"].shape[1]
    rows = defaultdict(list)
    with torch.no_grad(), _fixed_rng(device):
        torch.manual_seed(0)
        for s in range(0, n, batch_size):
            idx = list(range(s, min(s + batch_size, n)))
            ids, attn = _pad([probe["ids"][i] for i in idx])
            ids, attn = ids.to(device), attn.to(device)
            j = probe["pos"][idx].to(device)
            B, ar = len(idx), torch.arange(len(idx), device=device)
            alts = probe["alt_ids"][idx].to(device)
            span = torch.zeros_like(ids, dtype=torch.bool)
            span[ar, j] = True
            masked = ids.masked_fill(span, mask_token_id)
            if mlm:
                with _autocast(device, torch.bfloat16):
                    h = model.mlm.bert(input_ids=masked, attention_mask=attn, return_dict=True).last_hidden_state
                    logp = model.mlm.cls(h[ar, j]).float().log_softmax(-1)
                rows["logp_alt"].append(logp.gather(1, alts).cpu())
                continue
            ids_alt = ids.repeat_interleave(M, 0)
            j_rep, ar_rep = j.repeat_interleave(M), torch.arange(B * M, device=device)
            ids_alt[ar_rep, j_rep] = alts.flatten()
            with _autocast(device, torch.bfloat16):
                z_alt = model.encode_targets(ids_alt, attn.repeat_interleave(M, 0)).float()[ar_rep, j_rep].view(B, M, -1)
                z_true = model.encode_targets(ids, attn).float()[ar, j]
                samples = model.predict_samples(masked, attn, span).float()                     # [K, B, D]
            K, D = samples.shape[0], samples.shape[-1]
            per = samples.transpose(0, 1)                                                         # [B, K, D]
            rows["dist_alt"].append(_rms(samples.unsqueeze(2) - z_alt.unsqueeze(0)).cpu())        # [K, B, M]
            rows["dist_true"].append(_rms(samples - z_true).cpu())                                # [K, B]
            spread = torch.cdist(per, per).sum((1, 2)) / D ** 0.5 / max(K * (K - 1), 1)              # [B]
            rows["spread"].append(spread.cpu())
            rows["alt_spacing"].append(_pair_spread(z_alt).cpu())
            if K > 1:
                # H3 control: isotropic Gaussian samples around the same mean with the same spread (two i.i.d.
                # draws with per-dimension std s are √2·s apart in RMS), from their own generator so the
                # predictor's ε stream is unchanged
                g = torch.Generator(device=device).manual_seed(s)
                noise = torch.randn(samples.shape, generator=g, device=device)
                ctrl = samples.mean(0) + spread.view(1, B, 1) / 2 ** 0.5 * noise
                rows["dist_alt_ctrl"].append(_rms(ctrl.unsqueeze(2) - z_alt.unsqueeze(0)).cpu())
    return {k: torch.cat(v, 1 if k in DIST_KEYS else 0).numpy() for k, v in rows.items()}


def collect(args):
    import torch
    from transformers import BertTokenizerFast
    from centroid import centroid_stats, load_probe
    from pretrain import build_model
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    out = Path(args.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    tok = BertTokenizerFast.from_pretrained("bert-base-uncased")
    probe = load_probe(args.data_dir, tok, args.n, 8, device=device)
    small = load_probe(args.data_dir, tok, 1024, 8, device=device)    # the probe set of the paper's centroid metrics
    true_tok = torch.tensor([int(probe["ids"][i][p]) for i, p in enumerate(probe["pos"].tolist())])
    hit = probe["alt_ids"] == true_tok[:, None]
    true_idx = torch.where(hit.any(1), hit.float().argmax(1), torch.full_like(true_tok, -1))
    np.savez(out / "probe.npz", entropy=probe["entropy"].numpy(), alt_p=probe["alt_p"].numpy(),
             true_idx=true_idx.numpy())
    checks = {f"probe_n{len(p['ids'])}": dict(median_entropy=float(p["entropy"].median()),
                                              true_in_alts=float(p["true_in_alts"].float().mean()))
              for p in (small, probe)}
    for spec in args.ckpt:
        arm, path = spec.split("=", 1)
        c = torch.load(path, map_location="cpu", weights_only=False)
        model = build_model(c["cfg"], "ema")
        model.load_state_dict(c["model"])
        model.to(device)
        print(f"[{arm}] {path}: epoch {c['epoch']}, step {c['step']}", flush=True)
        units = collect_arm(model, probe, device)
        np.savez(out / f"units_{arm}.npz", **units)
        # centroid metrics on the paper's 1,024 probes, to compare with the last logged values of the run
        cd = centroid_stats(model, small, device)
        checks[arm] = dict(epoch=c["epoch"], step=c["step"], K=int(units["dist_alt"].shape[0]) if "dist_alt" in units else None,
                           **{k: v for k, v in cd.items() if not k.endswith(("_hi", "_lo"))})
        print(f"[{arm}] " + json.dumps(checks[arm]), flush=True)
        del model
        torch.cuda.empty_cache()
    (out / "checks.json").write_text(json.dumps(checks, indent=1))


# ── analyze (CPU) ─────────────────────────────────────────────────────────────

def _softmax(x):
    x = x - x.max(-1, keepdims=True)
    e = np.exp(x)
    return e / e.sum(-1, keepdims=True)


def _take(u, idx):
    return {k: (v[:, idx] if k in DIST_KEYS else v[idx]) for k, v in u.items()}


def cand_probs(u, T, p):
    """[N, M] probabilities over the 8 completions."""
    if "logp_alt" in u:
        return _softmax(u["logp_alt"] / T)
    return _softmax(-u["dist_alt"] ** p / T).mean(0)


def _nll(q, t):
    return -np.log(np.clip(q[np.arange(len(t)), t], 1e-12, None))


def fit_temperature(u, t):
    """(p, T) minimizing the mean NLL of the written word: p ∈ {1, 2}, T on a log grid (40 per decade)."""
    best = (np.inf, None, None)
    for p in ((None,) if "logp_alt" in u else (1, 2)):
        for T in np.geomspace(1e-4, 1e3, 281):
            v = _nll(cand_probs(u, T, p), t).mean()
            if v < best[0]:
                best = (v, p, T)
    return best[1], best[2]


def heldout_probs(u, valid, t_all, seed=0):
    """2-fold: T fit on one half of the valid probes, q on the other. Returns q [n_valid, M] and the fits."""
    rng = np.random.default_rng(seed)
    perm = rng.permutation(len(valid))
    folds = [perm[: len(perm) // 2], perm[len(perm) // 2:]]
    q = np.zeros((len(valid), u["logp_alt" if "logp_alt" in u else "dist_alt"].shape[-1]))
    fits = []
    for a, b in (folds, folds[::-1]):
        p, T = fit_temperature(_take(u, valid[a]), t_all[valid[a]])
        q[b] = cand_probs(_take(u, valid[b]), T, p)
        fits.append((p, float(T)))
    return q, fits


def ece(q, t, bins=BINS):
    conf, correct = q.max(1), (q.argmax(1) == t)
    b = np.minimum((conf * bins).astype(int), bins - 1)
    return float(sum(abs(correct[b == i].mean() - conf[b == i].mean()) * (b == i).mean()
                     for i in range(bins) if (b == i).any()))


def reliability(q, t, bins=BINS):
    """Per confidence bin: (bin, mean confidence, accuracy, count)."""
    conf, correct = q.max(1), (q.argmax(1) == t)
    b = np.minimum((conf * bins).astype(int), bins - 1)
    return [(i, float(conf[b == i].mean()), float(correct[b == i].mean()), int((b == i).sum()))
            for i in range(bins) if (b == i).any()]


def bootstrap(stat, n, seed=0, reps=BOOT):
    """stat(idx) on the full sample and its 95% percentile interval over `reps` resamples of the n items."""
    rng = np.random.default_rng(seed)
    vals = np.array([stat(rng.integers(0, n, n)) for _ in range(reps)])
    return stat(np.arange(n)), float(np.percentile(vals, 2.5)), float(np.percentile(vals, 97.5))


def coverage(u, alt_p, sel, key="dist_alt"):
    """H3 per probe in `sel`: recall of the plausible completions, offmanifold."""
    d = u[key][:, sel]                                                    # [K, n, M]
    M = d.shape[-1]
    covered = (d.argmin(-1)[..., None] == np.arange(M)).any(0)            # [n, M]
    plaus = alt_p[sel] >= PLAUSIBLE
    recall = (covered & plaus).sum(1) / plaus.sum(1)
    off = d.min(-1).mean(0) / u["alt_spacing"][sel]
    return recall, off


CTRL = "ctrl"
LABELS = {**NAMES, CTRL: "Isotropic control"}   # H3: Gaussian samples with Energy's mean and spread


def seed_metrics(d: Path, return_probs=False):
    """Every number of the report for one result folder (one pretraining seed); bootstrap CIs as (v, lo, hi).
    return_probs: also the held-out probabilities over the 8 completions and the probe index sets, (m, extra)."""
    pr = dict(np.load(d / "probe.npz"))
    arms = [a for a in NAMES if (d / f"units_{a}.npz").exists()]
    U = {a: dict(np.load(d / f"units_{a}.npz")) for a in arms}
    ent, alt_p, t_all = pr["entropy"], pr["alt_p"], pr["true_idx"]
    hi = ent >= np.median(ent)
    valid = np.flatnonzero(t_all >= 0)
    t = t_all[valid]
    parts = {"all": np.arange(len(valid)), "hi": np.flatnonzero(hi[valid]), "lo": np.flatnonzero(~hi[valid])}
    m = dict(arms=arms, checks=json.loads((d / "checks.json").read_text()), n=len(ent),
             median_entropy=float(np.median(ent)), valid=len(valid) / len(ent),
             fits={}, h1={}, h1_delta={}, reliability={}, h2=None, h3={}, h3_delta={})

    # H1
    Q = {}
    for a in arms:
        Q[a], m["fits"][a] = heldout_probs(U[a], valid, t_all)
        m["h1"][a] = {f"{k}_{part}": v for part, i in parts.items() for k, v in
                      (("nll", float(_nll(Q[a][i], t[i]).mean())), ("ece", ece(Q[a][i], t[i])),
                       ("top1", float((Q[a][i].argmax(1) == t[i]).mean())))}
        m["reliability"][a] = reliability(Q[a][parts["hi"]], t[parts["hi"]])
    for a in arms if ENERGY in arms else []:
        if a == ENERGY:
            continue
        m["h1_delta"][a] = {}
        for part in ("hi", "lo"):
            i = parts[part]
            qe, qo, tt = Q[ENERGY][i], Q[a][i], t[i]
            dn = _nll(qe, tt) - _nll(qo, tt)
            m["h1_delta"][a][f"nll_{part}"] = bootstrap(lambda j: float(dn[j].mean()), len(i))
            m["h1_delta"][a][f"ece_{part}"] = bootstrap(lambda j: ece(qe[j], tt[j]) - ece(qo[j], tt[j]), len(i))

    # H2
    if ENERGY in arms:
        u = U[ENERGY]
        spread, skill = u["spread"], u["dist_true"].mean(0)
        edges = np.quantile(spread, np.linspace(0, 1, BINS + 1))
        b = np.clip(np.searchsorted(edges, spread, side="right") - 1, 0, BINS - 1)
        rank = lambda x: x.argsort().argsort()   # noqa: E731
        m["h2"] = dict(ratio_all=float(spread.mean() / skill.mean()),
                       ratio_hi=float(spread[hi].mean() / skill[hi].mean()),
                       ratio_lo=float(spread[~hi].mean() / skill[~hi].mean()),
                       rho=float(np.corrcoef(rank(spread), rank(skill))[0, 1]),
                       deciles=[(float(spread[b == i].mean()), float(skill[b == i].mean())) for i in range(BINS)])

    # H3
    sel = hi & ((alt_p >= PLAUSIBLE).sum(1) >= 2)
    m["n_h3"] = int(sel.sum())
    cov = {a: coverage(U[a], alt_p, sel) for a in arms if "dist_alt" in U[a]}
    if ENERGY in cov and "dist_alt_ctrl" in U[ENERGY]:
        cov[CTRL] = coverage(U[ENERGY], alt_p, sel, "dist_alt_ctrl")
    m["h3"] = {a: dict(recall=float(r.mean()), off=float(o.mean())) for a, (r, o) in cov.items()}
    for a in cov if ENERGY in cov else []:
        if a == ENERGY:
            continue
        dr, do = cov[ENERGY][0] - cov[a][0], cov[ENERGY][1] - cov[a][1]
        m["h3_delta"][a] = dict(recall=bootstrap(lambda j: float(dr[j].mean()), len(dr)),
                                off=bootstrap(lambda j: float(do[j].mean()), len(do)))
    if return_probs:
        return m, dict(Q=Q, t=t, parts=parts, cov=cov, ent=ent)
    return m


def _fmt_ci(v, lo, hi, digits=3):
    return f"{v:+.{digits}f} [{lo:+.{digits}f}, {hi:+.{digits}f}]"


H1_HEAD = "| model | NLL | NLL_hi | NLL_lo | ECE | ECE_hi | ECE_lo | top-1 | top-1_hi | top-1_lo |"
H1_KEYS = [f"{k}_{p}" for k in ("nll", "ece", "top1") for p in ("all", "hi", "lo")]
H2_TEXT = ("spread = mean d(ẑ_k, ẑ_l) over sample pairs; skill = mean d(ẑ_k, z*). Calibrated: ratio ≈ 1 in every "
           "spread decile; < 1 overconfident, > 1 underconfident.")
H3_TEXT = ("ambiguous probes with ≥ 2 completions of oracle probability ≥ {p}. Recall: share of those completions "
           "that are the nearest completion of at least one sample (a point predictor covers at most one). "
           "Offmanifold: distance from a sample to its nearest completion, in units of the spacing between "
           "completions. Isotropic control: Gaussian samples around Energy's sample mean with Energy's spread; Energy "
           "above it = the directions of its samples point to completions, not only their spread.")


def report_seed(m, label="1M, epoch 50") -> list[str]:
    """uncertainty.md of one seed."""
    L = [f"# Uncertainty quantification of the predictors ({label})", "",
         f"{m['n']:,} probes (one whole word masked), oracle `bert-base-uncased`, 8 completions; median oracle "
         f"entropy {m['median_entropy']:.2f} nats; the written word is among the 8 at {100 * m['valid']:.0f}% of the "
         "probes (H1 uses those). `_hi`: oracle entropy ≥ median. See docs/UNCERTAINTY.md.", "",
         "## Checks", "", "```", json.dumps(m["checks"], indent=1), "```", "",
         "## H1: calibration over the 8 completions", "",
         "Held-out (2-fold) temperature; p = power of the distance in the kernel (fit with T). Lower is better for "
         "NLL and ECE; top-1 in %.", "", H1_HEAD.replace("| model |", "| model | p, T (fold 1; fold 2) |"),
         "|---|---|" + "---:|" * 9]
    for a in m["arms"]:
        fit = "; ".join(f"{'–' if p is None else p}, {T:.3g}" for p, T in m["fits"][a])
        cells = [f"{100 * m['h1'][a][k]:.1f}" if k.startswith("top1") else f"{m['h1'][a][k]:.3f}" for k in H1_KEYS]
        L.append(f"| {NAMES[a]} | {fit} | " + " | ".join(cells) + " |")
    if m["h1_delta"]:
        L += ["", "Energy T-JEPA minus the other model, paired bootstrap over probes (95% CI; negative favours Energy):",
              "", "| vs | ΔNLL_hi | ΔNLL_lo | ΔECE_hi | ΔECE_lo |", "|---|---|---|---|---|"]
        L += [f"| {NAMES[a]} | " + " | ".join(_fmt_ci(*r[k]) for k in ("nll_hi", "nll_lo", "ece_hi", "ece_lo")) + " |"
              for a, r in m["h1_delta"].items()]
    if m["h2"]:
        h = m["h2"]
        L += ["", "## H2: spread–skill of Energy T-JEPA", "", H2_TEXT, "",
              f"Overall spread / skill: {h['ratio_all']:.3f} (all), {h['ratio_hi']:.3f} (_hi), {h['ratio_lo']:.3f} "
              f"(_lo); Spearman(spread, skill) = {h['rho']:.3f}.", "",
              "| spread decile | mean spread | mean skill | ratio |", "|---:|---:|---:|---:|"]
        L += [f"| {i + 1} | {s:.4f} | {k:.4f} | {s / k:.3f} |" for i, (s, k) in enumerate(h["deciles"])]
    if m["h3"]:
        L += ["", "## H3: coverage of the plausible completions", "", f"{m['n_h3']:,} " + H3_TEXT.format(p=PLAUSIBLE), "",
              "| model | recall | offmanifold |", "|---|---:|---:|"]
        L += [f"| {LABELS[a]} | {r['recall']:.3f} | {r['off']:.3f} |" for a, r in m["h3"].items()]
        if m["h3_delta"]:
            L += ["", "| Energy minus | Δrecall | Δoffmanifold |", "|---|---|---|"]
            L += [f"| {LABELS[a]} | {_fmt_ci(*r['recall'])} | {_fmt_ci(*r['off'])} |" for a, r in m["h3_delta"].items()]
    return L


def _ms(vals, scale=1.0, digits=3):
    v = np.asarray(vals, float) * scale
    return f"{v.mean():.{digits}f}" + (f" ± {v.std(ddof=1):.{digits}f}" if len(v) > 1 else "")


def _delta(cis, higher_better=False):
    """Mean ± sd of the per-seed differences, and in how many seeds the 95% CI favours / disfavours Energy."""
    good = sum((lo > 0) if higher_better else (hi < 0) for _, lo, hi in cis)
    bad = sum((hi < 0) if higher_better else (lo > 0) for _, lo, hi in cis)
    sign = "+" if np.mean([v for v, _, _ in cis]) >= 0 else ""
    return f"{sign}{_ms([v for v, _, _ in cis])} ({good}↑ {bad}↓ /{len(cis)})"


def report_seeds(ms) -> list[str]:
    """uncertainty_seeds.md: mean ± sd over pretraining seeds; ↑/↓: seeds whose bootstrap CI favours / disfavours
    Energy."""
    S = len(ms)
    per = lambda key, a: [m[key][a] for m in ms if a in m[key]]   # noqa: E731
    arms = [a for a in NAMES if any(a in m["arms"] for m in ms)]
    L = ["# Uncertainty quantification over pretraining seeds (1M, epoch 50)", "",
         f"{S} pretraining seeds; per model: " + ", ".join(f"{NAMES[a]} {len(per('h1', a))}" for a in arms) + ". "
         f"{ms[0]['n']:,} probes, the same in every seed. Mean ± sd over seeds; differences: Energy T-JEPA minus the "
         "other model of the same seed, with (k↑ j↓ /n): seeds whose paired-bootstrap 95% CI favours / disfavours "
         "Energy. See docs/UNCERTAINTY.md.", "",
         "## H1: calibration over the 8 completions", "", "Lower is better for NLL and ECE; top-1 in %.", "",
         H1_HEAD, "|---|" + "---:|" * 9]
    for a in arms:
        rs = per("h1", a)
        L.append(f"| {NAMES[a]} | " + " | ".join(
            _ms([r[k] for r in rs], 100, 1) if k.startswith("top1") else _ms([r[k] for r in rs]) for k in H1_KEYS) + " |")
    L += ["", "| Energy minus | ΔNLL_hi | ΔNLL_lo | ΔECE_hi | ΔECE_lo |", "|---|---|---|---|---|"]
    for a in arms:
        rs = per("h1_delta", a)
        if rs:
            L.append(f"| {NAMES[a]} | " + " | ".join(_delta([r[k] for r in rs])
                                                     for k in ("nll_hi", "nll_lo", "ece_hi", "ece_lo")) + " |")
    h2 = [m["h2"] for m in ms if m["h2"]]
    if h2:
        dec = np.array([[s / k for s, k in h["deciles"]] for h in h2])
        L += ["", "## H2: spread–skill of Energy T-JEPA", "", H2_TEXT, "",
              "| | all | _hi | _lo | Spearman(spread, skill) | decile ratios, min – max |", "|---|---:|---:|---:|---:|---:|",
              f"| spread / skill | {_ms([h['ratio_all'] for h in h2])} | {_ms([h['ratio_hi'] for h in h2])} | "
              f"{_ms([h['ratio_lo'] for h in h2])} | {_ms([h['rho'] for h in h2])} | {dec.min():.3f} – {dec.max():.3f} |"]
    h3_arms = [a for a in [*arms, CTRL] if per("h3", a)]
    if h3_arms:
        L += ["", "## H3: coverage of the plausible completions", "",
              f"{_ms([m['n_h3'] for m in ms], digits=0)} " + H3_TEXT.format(p=PLAUSIBLE), "",
              "| model | recall | offmanifold |", "|---|---:|---:|"]
        L += [f"| {LABELS[a]} | {_ms([r['recall'] for r in per('h3', a)])} | {_ms([r['off'] for r in per('h3', a)])} |"
              for a in h3_arms]
        L += ["", "| Energy minus | Δrecall | Δoffmanifold |", "|---|---|---|"]
        L += [f"| {LABELS[a]} | {_delta([r['recall'] for r in per('h3_delta', a)], higher_better=True)} | "
              f"{_delta([r['off'] for r in per('h3_delta', a)])} |" for a in h3_arms if per("h3_delta", a)]
    return L


def plot(ms, out):
    """One ICML column: (a) reliability on the ambiguous half, every model (mean over seeds, bars: sd);
    (b) spread–skill deciles of Energy T-JEPA, one line per seed."""
    import matplotlib.pyplot as plt
    from analyze_run import C1, C2, C3, COL_W, LW, MS, MUTED, finish, paper_grid, style
    colors = {ENERGY: C1, "mse_topk": C2, "d2v": C3, "bert_mlm": MUTED}
    markers = {ENERGY: "o", "mse_topk": "s", "d2v": "D", "bert_mlm": "^"}
    big = {"font.size": 10, "axes.titlesize": 10.5, "axes.labelsize": 10, "xtick.labelsize": 9.5,
           "ytick.labelsize": 9.5, "legend.fontsize": 9.5}
    with plt.rc_context(big):
        fig, axes = paper_grid(2, 2, width=COL_W, aspect=1.0, extra=0.6)
        ax = axes[0]
        ax.plot([0, 1], [0, 1], ls=":", color=MUTED, lw=LW)
        for a in [a for a in NAMES if any(a in m["reliability"] for m in ms)]:
            runs = [{i: (c, acc, n) for i, c, acc, n in m["reliability"][a]} for m in ms if a in m["reliability"]]
            bins = [i for i in range(BINS) if all(i in r and r[i][2] >= 20 for r in runs)]
            x = [np.mean([r[i][0] for r in runs]) for i in bins]
            y = [np.mean([r[i][1] for r in runs]) for i in bins]
            err = [np.std([r[i][1] for r in runs], ddof=1) for i in bins] if len(runs) > 1 else None
            ax.errorbar(x, y, yerr=err, fmt="-", marker=markers[a], color=colors[a], lw=LW, ms=MS + 1, elinewidth=0.8,
                        label=NAMES[a])
        ax.set_xlim(0, 1)
        ax.set_ylim(0, 1)
        ax.set_xticks([0, 0.5, 1])
        ax.set_yticks([0, 0.5, 1])
        style(ax, "(a) Reliability", xlabel="confidence", ylabel="accuracy")
        ax = axes[1]
        dec = [m["h2"]["deciles"] for m in ms if m["h2"]]
        if dec:
            lo = 0.95 * min(min(min(p) for p in d) for d in dec)
            hi = 1.05 * max(max(max(p) for p in d) for d in dec)
            ax.plot([lo, hi], [lo, hi], ls=":", color=MUTED, lw=LW)
            for d, mk in zip(dec, "o^sDv"):
                s, k = zip(*d)
                ax.plot(s, k, "-", marker=mk, color=C1, lw=LW, ms=MS, alpha=0.85)
            ax.set_xlim(lo, hi)
            ax.set_ylim(lo, hi)
            ticks = np.arange(np.ceil(lo * 5) / 5, hi, 0.2).round(1)     # the same ticks on both axes
            ax.set_xticks(ticks)
            ax.set_yticks(ticks)
        style(ax, "(b) Spread–skill", xlabel="sample spread", ylabel="error")
        fig.align_xlabels(axes)
        finish(fig, out / "fig_uncertainty.png", legend_from=axes[0], ncol=2)
        plt.close(fig)


def analyze(args):
    out = Path(args.out_dir)
    m = seed_metrics(out)
    (out / "metrics.json").write_text(json.dumps(m, indent=1))
    L = report_seed(m, args.label)
    (out / "uncertainty.md").write_text("\n".join(L) + "\n")
    print("\n".join(L))
    plot([m], out)


def summarize(args):
    out = Path(args.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    ms = [seed_metrics(Path(d)) for d in args.seed_dirs]
    L = report_seeds(ms)
    (out / "uncertainty_seeds.md").write_text("\n".join(L) + "\n")
    print("\n".join(L))
    plot(ms, out)


def _overconf(q, t):
    """Mean confidence of the top completion minus its accuracy (points)."""
    return 100 * float(q.max(1).mean() - (q.argmax(1) == t).mean())


def compare(args):
    """uncertainty_scales.md and fig_uncertainty_scales: the same probes scored at several scales. Per scale, the
    numbers of analyze; per model, the later scale minus the first with a paired bootstrap over probes."""
    out = Path(args.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    scales = [kv.split("=", 1) for kv in args.dirs]
    R = {name: seed_metrics(Path(d), return_probs=True) for name, d in scales}
    names = [n for n, _ in scales]
    first = names[0]
    ref = dict(np.load(Path(scales[0][1]) / "probe.npz"))
    for name, d in scales[1:]:                           # paired comparisons need the very same probes
        pr = dict(np.load(Path(d) / "probe.npz"))
        assert all(np.array_equal(ref[k], pr[k]) for k in ("entropy", "true_idx")), f"{name}: other probes"
    m0 = R[first][0]
    arms = [a for a in NAMES if all(a in R[n][0]["arms"] for n in names)]
    L = [f"# Uncertainty quantification across scales ({', '.join(names)})", "",
         f"{m0['n']:,} probes, the same at every scale; median oracle entropy {m0['median_entropy']:.2f} nats; the "
         f"written word is among the 8 completions at {100 * m0['valid']:.0f}% of them. `_hi`: ambiguous half (oracle "
         "entropy ≥ median), `_lo`: the other half. One pretraining seed per scale. See docs/UNCERTAINTY.md.", "",
         "## H1: calibration over the 8 completions", "", "Lower is better for NLL and ECE; top-1 in %; overconf.: mean "
         "confidence minus accuracy (points).", "",
         "| model | scale | NLL_hi | NLL_lo | ECE_hi | ECE_lo | ECE | top-1_hi | top-1_lo | overconf._hi | overconf._lo |",
         "|---|---|" + "---:|" * 9]
    for a in arms:
        for n in names:
            m, x = R[n]
            h = m["h1"][a]
            oc = [_overconf(x["Q"][a][x["parts"][p]], x["t"][x["parts"][p]]) for p in ("hi", "lo")]
            L.append(f"| {NAMES[a]} | {n} | {h['nll_hi']:.3f} | {h['nll_lo']:.3f} | {h['ece_hi']:.3f} | "
                     f"{h['ece_lo']:.3f} | {h['ece_all']:.3f} | {100 * h['top1_hi']:.1f} | {100 * h['top1_lo']:.1f} | "
                     f"{oc[0]:+.1f} | {oc[1]:+.1f} |")
    L += ["", "Energy T-JEPA minus the other model at each scale, paired bootstrap over probes (95% CI; negative "
          "favours Energy):", "", "| vs | scale | ΔECE_hi | ΔECE_lo | ΔNLL_hi | ΔNLL_lo |", "|---|---|---|---|---|---|"]
    for a in arms:
        for n in names:
            r = R[n][0]["h1_delta"].get(a)
            if r:
                L.append(f"| {NAMES[a]} | {n} | " + " | ".join(_fmt_ci(*r[k]) for k in
                                                              ("ece_hi", "ece_lo", "nll_hi", "nll_lo")) + " |")
    for n in names[1:]:
        L += ["", f"{n} minus {first}, the same model, paired bootstrap over probes (95% CI):", "",
              "| model | ΔECE_hi | ΔECE_lo | ΔNLL_hi | ΔNLL_lo | Δtop-1_hi (pts) |", "|---|---|---|---|---|---|"]
        x0, x1 = R[first][1], R[n][1]
        for a in arms:
            cells = []
            for k, p in (("ece", "hi"), ("ece", "lo"), ("nll", "hi"), ("nll", "lo"), ("top1", "hi")):
                i = x0["parts"][p]
                q0, q1, tt = x0["Q"][a][i], x1["Q"][a][i], x0["t"][i]
                if k == "ece":
                    f = lambda j: ece(q1[j], tt[j]) - ece(q0[j], tt[j])                  # noqa: E731
                elif k == "nll":
                    dn = _nll(q1, tt) - _nll(q0, tt)
                    f = lambda j, dn=dn: float(dn[j].mean())                              # noqa: E731
                else:
                    dc = 100 * ((q1.argmax(1) == tt).astype(float) - (q0.argmax(1) == tt))
                    f = lambda j, dc=dc: float(dc[j].mean())                              # noqa: E731
                cells.append(_fmt_ci(*bootstrap(f, len(i)), digits=1 if k == "top1" else 3))
            L.append(f"| {NAMES[a]} | " + " | ".join(cells) + " |")
    L += ["", "## H2: spread–skill of Energy T-JEPA", "", H2_TEXT, "",
          "| scale | all | _hi | _lo | Spearman | decile ratios, min – max |", "|---|---:|---:|---:|---:|---:|"]
    for n in names:
        h = R[n][0]["h2"]
        if h:
            dec = [s / k for s, k in h["deciles"]]
            L.append(f"| {n} | {h['ratio_all']:.3f} | {h['ratio_hi']:.3f} | {h['ratio_lo']:.3f} | {h['rho']:.3f} | "
                     f"{min(dec):.3f} – {max(dec):.3f} |")
    L += ["", "## H3: coverage of the plausible completions", "",
          "Ambiguous probes with ≥ 2 completions of oracle probability ≥ {p}: ".format(p=PLAUSIBLE)
          + ", ".join(f"{R[n][0]['n_h3']:,} ({n})" for n in names) + ". " + H3_TEXT.split(". ", 1)[1], "",
          "| model | " + " | ".join(f"recall {n} | offmanifold {n}" for n in names) + " |",
          "|---|" + "---:|---:|" * len(names)]
    for a in [*arms, CTRL]:
        if all(a in R[n][0]["h3"] for n in names):
            L.append(f"| {LABELS[a]} | " + " | ".join(f"{R[n][0]['h3'][a]['recall']:.3f} | {R[n][0]['h3'][a]['off']:.3f}"
                                                      for n in names) + " |")
    L += ["", "| Energy minus | " + " | ".join(f"Δrecall {n}" for n in names) + " |", "|---|" + "---|" * len(names)]
    for a in [*arms, CTRL]:
        if all(a in R[n][0]["h3_delta"] for n in names):
            L.append(f"| {LABELS[a]} | " + " | ".join(_fmt_ci(*R[n][0]["h3_delta"][a]["recall"]) for n in names) + " |")
    (out / "uncertainty_scales.md").write_text("\n".join(L) + "\n")
    print("\n".join(L))
    summary = {n: {k: R[n][0][k] for k in ("h1", "h1_delta", "h2", "h3", "h3_delta", "n_h3", "reliability")}
               for n in names}
    (out / "metrics_scales.json").write_text(json.dumps(summary, indent=1))
    plot_scales({n: R[n][0] for n in names}, arms, out)


def plot_scales(ms, arms, out):
    """One ICML column, 2 × 2: (a) ECE on the ambiguous half per model and scale; (b) spread–skill deciles of
    Energy T-JEPA, one line per scale; (c) recall of the plausible completions per model and scale; the fourth
    cell holds the legend."""
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D
    from analyze_run import C1, C2, C3, COL_W, INK, LW, MS, MUTED, paper_grid, style
    colors = {ENERGY: C1, "mse_topk": C2, "d2v": C3, "bert_mlm": MUTED, CTRL: "#A9A79E"}
    markers = {ENERGY: "o", "mse_topk": "s", "d2v": "D", "bert_mlm": "^", CTRL: "x"}
    names = list(ms)
    x = np.arange(len(names))
    big = {"font.size": 9.5, "axes.titlesize": 10, "axes.labelsize": 9.5, "xtick.labelsize": 9,
           "ytick.labelsize": 9, "legend.fontsize": 9}
    with plt.rc_context(big):
        fig, axes = plt.subplots(2, 2, figsize=(COL_W, COL_W * 0.95))
        axes = axes.ravel()
        ax = axes[0]
        for a in arms:
            ax.plot(x, [ms[n]["h1"][a]["ece_hi"] for n in names], "-", marker=markers[a], color=colors[a], lw=LW,
                    ms=MS + 1)
        ax.set_xticks(x, names)
        ax.set_xlim(-0.3, len(names) - 0.7)
        top = max(ms[n]["h1"][a]["ece_hi"] for n in names for a in arms)
        ax.set_ylim(0, 1.15 * top)
        ax.set_yticks(np.arange(0, 1.15 * top, 0.02).round(2))
        style(ax, "(a) ECE, ambiguous", xlabel="sentences", ylabel=None)
        ax = axes[1]
        dec = {n: ms[n]["h2"]["deciles"] for n in names if ms[n]["h2"]}
        lo = 0.95 * min(min(min(p) for p in d) for d in dec.values())
        hi = 1.05 * max(max(max(p) for p in d) for d in dec.values())
        ax.plot([lo, hi], [lo, hi], ls=":", color=MUTED, lw=LW)
        scale_marks = [("o", 0.45), ("^", 1.0), ("s", 1.0)]
        for (n, d), (mk, al) in zip(dec.items(), scale_marks):
            s, k = zip(*d)
            ax.plot(s, k, "-", marker=mk, color=C1, lw=LW, ms=MS, alpha=al, label=n)
        ax.set_xlim(lo, hi)
        ax.set_ylim(lo, hi)
        ticks = np.arange(np.ceil(lo * 4) / 4, hi, 0.25).round(2)     # the same ticks on both axes
        ax.set_xticks(ticks)
        ax.set_yticks(ticks)
        ax.legend(frameon=False, loc="upper left", handlelength=1.2, borderaxespad=0.1, labelcolor=INK)
        style(ax, "(b) Spread–skill", xlabel="spread", ylabel="error")
        ax = axes[2]
        for a in [*arms, CTRL]:
            if all(a in ms[n]["h3"] for n in names):
                ax.plot(x, [ms[n]["h3"][a]["recall"] for n in names], ":" if a == CTRL else "-", marker=markers[a],
                        color=colors[a], lw=LW, ms=MS + 1)
        ax.set_xticks(x, names)
        ax.set_xlim(-0.3, len(names) - 0.7)
        ax.set_ylim(0, 1)
        style(ax, "(c) Recall", xlabel="sentences", ylabel=None)
        ax = axes[3]
        ax.axis("off")
        handles = [Line2D([], [], color=colors[a], marker=markers[a], ls=":" if a == CTRL else "-", lw=LW, ms=MS + 1)
                   for a in [*arms, CTRL]]
        ax.legend(handles, [LABELS[a] for a in [*arms, CTRL]], loc="center", frameon=False, labelcolor=INK,
                  handlelength=1.6, fontsize=8.5, borderaxespad=0)
        fig.tight_layout(pad=0.4, h_pad=0.8, w_pad=0.8)
        fig.savefig(out / "fig_uncertainty_scales.png", dpi=300, facecolor="white")
        fig.savefig(out / "fig_uncertainty_scales.pdf", facecolor="white")
        plt.close(fig)


def main():
    p = argparse.ArgumentParser()
    sub = p.add_subparsers(dest="cmd", required=True)
    c = sub.add_parser("collect")
    c.add_argument("--ckpt", nargs="+", required=True, help="<arm>=<checkpoint .pt>")
    c.add_argument("--data_dir", required=True)
    c.add_argument("--n", type=int, default=8192)
    c.add_argument("--out_dir", required=True)
    a = sub.add_parser("analyze", help="report and figure of one result folder (one pretraining seed)")
    a.add_argument("--out_dir", required=True)
    a.add_argument("--label", default="1M, epoch 50", help="scale and epoch, for the report title")
    s = sub.add_parser("summarize", help="mean ± sd over the result folders of several pretraining seeds")
    s.add_argument("--seed_dirs", nargs="+", required=True)
    s.add_argument("--out_dir", required=True)
    k = sub.add_parser("compare", help="the same probes at several scales: <scale>=<result folder>, first = reference")
    k.add_argument("--dirs", nargs="+", required=True)
    k.add_argument("--out_dir", required=True)
    args = p.parse_args()
    {"collect": collect, "analyze": analyze, "summarize": summarize, "compare": compare}[args.cmd](args)


if __name__ == "__main__":
    main()
