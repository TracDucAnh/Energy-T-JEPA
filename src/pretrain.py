# pretrain.py
# ─────────────────────────────────────────────────────────────────────────────
# Stage 1: pretrain Energy T-JEPA (or a baseline: model.family = bert_mlm | spanbert | electra | bootbert |
# vicreg | barlow_twins, settings in BASELINES.md), with
# collapse and centroid-degeneracy diagnostics over time and a frozen-backbone downstream
# evaluation (stage 2) every `eval.every_epochs`. optim.batch_size is the EFFECTIVE batch;
# optim.grad_accum (an integer, or "auto" = the smallest that fits in memory) splits it into
# micro-batches.
#
#   python src/pretrain.py --setting ema
#   python src/pretrain.py --setting ema --probe_memory         # find the batch size
#   python src/pretrain.py --setting ema --resume                # continue runs/ema
#
# Output in runs/<setting>/:
#   config.yaml, last.pt, backbone_epXXX.pt (+ centroid_epXXX.pt): every evaluated epoch, the last
#   logging.keep_backbones epochs and the pre-divergence one (all of them while a divergence is pending), divergence.json
#   (divergence.py: onset and the pre-divergence epoch, which is then evaluated with prediverge: true),
#   logs/train.jsonl  logs/diag.jsonl  logs/val.jsonl  logs/downstream.jsonl
# ─────────────────────────────────────────────────────────────────────────────

from __future__ import annotations

import argparse
import json
import math
import time
from collections import defaultdict
from pathlib import Path

import torch
import yaml
from transformers import BertTokenizerFast

import numpy as np

from baselines import ELECTRA, BarlowTwins, BertMLM, BootBERT, SpanBERT, VICReg
from centroid import centroid_stats, load_probe
from data import SentenceDataset, SpanMaskCollator, fixed_batches, make_loader
from diagnostics import evaluate_val_loss, run_diagnostics
from divergence import FILE as DIVERGENCE_FILE, RULE, DivergenceMonitor, read_jsonl, replay, verdict
from lamb import Lamb
from downstream import evaluate_backbone
from tjepa import EnergyTJEPA, build_encoder


# ── config ────────────────────────────────────────────────────────────────────

def load_config(path: str, setting: str, overrides: list[str]) -> dict:
    cfg = yaml.safe_load(open(path))
    cfg["setting"] = setting
    for ov in overrides:
        key, value = ov.split("=", 1)
        node = cfg
        *parents, leaf = key.split(".")
        for k in parents:
            node = node[k]
        node[leaf] = yaml.safe_load(value)
    return cfg


class JsonlLogger:
    def __init__(self, log_dir: Path):
        self.log_dir = log_dir
        log_dir.mkdir(parents=True, exist_ok=True)

    def write(self, kind: str, record: dict):
        with open(self.log_dir / f"{kind}.jsonl", "a") as f:
            f.write(json.dumps(record) + "\n")


# ── schedules ─────────────────────────────────────────────────────────────────

def warmup_steps(total: int, o: dict) -> int:
    """optim.warmup_frac (a fraction of the run, BootBERT's recipe) if set, else optim.warmup_steps capped at 10%."""
    if o.get("warmup_frac") is not None:
        return max(int(total * o["warmup_frac"]), 1)
    return min(o["warmup_steps"], max(total // 10, 1))


def lr_at(step: int, total: int, o: dict) -> float:
    warmup = warmup_steps(total, o)
    if step < warmup:
        return o["lr"] * (step + 1) / warmup
    progress = (step - warmup) / max(total - warmup, 1)
    return o["min_lr"] + (o["lr"] - o["min_lr"]) * 0.5 * (1 + math.cos(math.pi * progress))


def tau_at(step: int, total: int, e: dict) -> float:
    """Linear τ ramp over the first `ramp_frac` of training (1.0 = the whole run), then constant."""
    ramp = max(int(e.get("ramp_frac", 1.0) * total), 1)
    return e["start"] + (e["end"] - e["start"]) * min(step / ramp, 1.0)


def wd_at(step: int, total: int, o: dict) -> float:
    """optim.weight_decay, or a cosine from it to optim.weight_decay_end over the run when that is set
    (boot-bert utils.CosineWDSchedule)."""
    end = o.get("weight_decay_end")
    if end is None:
        return o["weight_decay"]
    wd = end + (o["weight_decay"] - end) * 0.5 * (1 + math.cos(math.pi * min(step / max(total, 1), 1.0)))
    return max(end, wd) if end <= o["weight_decay"] else min(end, wd)


# ── training pieces ───────────────────────────────────────────────────────────

def build_optimizer(model, o: dict, device):
    """optim.name = adamw (every arm) | lamb (BootBERT's original recipe, lamb.py). No weight decay on
    biases and norms (ndim < 2), nor on embeddings when optim.no_decay_embeddings (boot-bert)."""
    decay, no_decay = [], []
    for name, p in model.named_parameters():
        if p.requires_grad:
            skip = p.ndim < 2 or (o.get("no_decay_embeddings", False) and "embedding" in name)
            (no_decay if skip else decay).append(p)
    groups = [dict(params=decay, weight_decay=o["weight_decay"]),
              dict(params=no_decay, weight_decay=0.0)]
    name = o.get("name", "adamw")
    if name == "adamw":
        opt = torch.optim.AdamW(groups, lr=o["lr"], betas=(0.9, 0.98), eps=o.get("eps", 1e-8),
                                fused=torch.device(device).type == "cuda")
    elif name == "lamb":
        opt = Lamb(groups, lr=o["lr"], betas=(0.9, 0.98), eps=o.get("eps", 1e-6))
    else:
        raise ValueError(f"optim.name must be 'adamw' or 'lamb', got {name!r}")
    return opt, decay + no_decay


BASELINES = {"bert_mlm": BertMLM, "spanbert": SpanBERT, "electra": ELECTRA, "bootbert": BootBERT, "vicreg": VICReg,
             "barlow_twins": BarlowTwins}


def build_model(cfg: dict, setting: str):
    m, l = dict(cfg["model"]), dict(cfg["loss"])
    family = m.pop("family", "tjepa")
    if family in BASELINES:      # baseline-specific settings live in cfg["baselines"][family]
        return BASELINES[family](max_length=m["max_length"], **cfg.get("baselines", {}).get(family, {}))
    if family != "tjepa":
        raise ValueError(f"model.family must be tjepa or one of {sorted(BASELINES)}, got {family!r}")
    return EnergyTJEPA(anti_collapse=setting, **m, **l)


def collate_kwargs(cfg: dict, tokenizer) -> dict:
    """SpanMaskCollator settings shared by the loaders, the diagnostics and the memory probes."""
    d = cfg["data"]
    kw = dict(mask_token_id=tokenizer.mask_token_id, pad_token_id=tokenizer.pad_token_id,
              mask_ratio=d["mask_ratio"], max_span_length=d["max_span_length"],
              masking=d.get("masking", "span"), vocab_size=tokenizer.vocab_size,
              mask_ratio_max=d.get("mask_ratio_max"))
    if kw["masking"] == "spanbert":   # whole-word spans need the WordPiece continuation table
        vocab = tokenizer.convert_ids_to_tokens(list(range(tokenizer.vocab_size)))
        kw["continuation"] = np.array([t.startswith("##") for t in vocab])
    return kw


def forward_backward(model, batch, scale, amp_dtype, device):
    """One micro-batch: forward, backward of loss·scale (scale = 1 / grad_accum)."""
    with torch.autocast(device_type=torch.device(device).type, dtype=amp_dtype,
                        enabled=amp_dtype is not None):
        out = model(batch)
    (out["loss"] * scale).backward()
    return out


def train_step(model, opt, params, batch, grad_clip, amp_dtype, device):
    """A full optimizer step on one batch (no accumulation): used by the memory probe and the benchmark."""
    opt.zero_grad(set_to_none=True)
    out = forward_backward(model, batch, 1.0, amp_dtype, device)
    out["grad_norm"] = torch.nn.utils.clip_grad_norm_(params, grad_clip)
    opt.step()
    return out


def worst_case_length(cfg) -> int:
    """The longest a batch can be: the longest training sentence (at most max_length)."""
    return min(cfg["model"]["max_length"], int(SentenceDataset(cfg["data"]["data_dir"], "train").lengths.max()))


def _worst_case_batch(cfg, tokenizer, n, device):
    """n sentences of worst_case_length, masked like the training data."""
    L = worst_case_length(cfg)
    collator = SpanMaskCollator(seed=0, **collate_kwargs(cfg, tokenizer))
    seqs = [torch.cat([torch.tensor([tokenizer.cls_token_id]), torch.randint(1000, 30000, (L - 2,)),
                       torch.tensor([tokenizer.sep_token_id])]) for _ in range(n)]
    return {k: v.to(device) for k, v in collator(seqs).items()}


def find_grad_accum(model, params, cfg, tokenizer, device, amp_dtype) -> int:
    """Smallest accumulation factor whose worst-case micro-batch (every sentence as long as the longest)
    fits in optim.memory_headroom of the GPU memory; the effective batch stays optim.batch_size. The rest
    covers what the probe does not allocate: CUDA context, optimizer state, downstream evaluation."""
    if torch.device(device).type != "cuda":
        return 1
    bs, headroom = cfg["optim"]["batch_size"], cfg["optim"].get("memory_headroom", 0.85)
    total = torch.cuda.get_device_properties(device).total_memory
    for accum in (1, 2, 4, 8, 16, 32):
        if bs % accum:
            continue
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()
        try:
            batch = _worst_case_batch(cfg, tokenizer, bs // accum, device)
            for _ in range(2):
                forward_backward(model, batch, 1.0, amp_dtype, device)
            torch.cuda.synchronize()
            peak = torch.cuda.max_memory_allocated()
            fits = peak < headroom * total
        except torch.OutOfMemoryError:
            peak, fits = float("nan"), False
        finally:
            batch = None
            for p_ in params:
                p_.grad = None
            torch.cuda.empty_cache()
        print(f"  grad_accum={accum:2d}  micro-batch={bs // accum:5d}  peak {peak / 2**30:5.1f} GB of "
              f"{headroom * total / 2**30:.1f} GB ({headroom:.0%} of {total / 2**30:.0f} GB)  "
              f"{'fits' if fits else 'does not fit'}", flush=True)
        if fits:
            return accum
    raise RuntimeError(f"even batch_size/32 does not fit; lower optim.batch_size")


def save_backbone(model, cfg, epoch, path: Path):
    enc = model.backbone(cfg["eval"]["encoder"])
    torch.save(dict(encoder=enc.state_dict(), max_length=cfg["model"]["max_length"],
                    epoch=epoch, setting=cfg["setting"]), path)


def load_backbone(path: Path, device):
    ckpt = torch.load(path, map_location="cpu")
    enc = build_encoder(ckpt["max_length"])
    enc.load_state_dict(ckpt["encoder"])
    return enc.requires_grad_(False).to(device)


def prune_backbones(out_dir: Path, cfg: dict, keep: int, protect=()):
    """Delete per-epoch checkpoints (backbone + centroid units) except the evaluated epochs, the last
    `keep` and the protected ones."""
    every, last = cfg["eval"]["every_epochs"], cfg["optim"]["epochs"]
    eps = sorted(int(p.stem[-3:]) for p in out_dir.glob("backbone_ep[0-9][0-9][0-9].pt"))
    for e in eps[:-keep] if keep else eps:
        if e % every and e != last and e not in protect:
            for name in (f"backbone_ep{e:03d}.pt", f"centroid_ep{e:03d}.pt"):
                (out_dir / name).unlink(missing_ok=True)


def downstream(encoder, tokenizer, cfg, device, epoch, step, logger, **extra):
    print(f"  ── downstream eval @ epoch {epoch} ──", flush=True)
    t0 = time.time()
    results = evaluate_backbone(encoder, tokenizer, cfg["eval"], device)
    flat = {f"{task}/{k}": v for task, r in results.items() for k, v in r.items()}
    logger.write("downstream", dict(epoch=epoch, step=step, **extra, **flat))
    print(f"  ── downstream done in {time.time() - t0:.0f}s ──", flush=True)
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


COLLAPSE_KEYS = ("target_tok/norm_rank", "target_tok/std", "backbone_sent/norm_rank", "backbone_sent/std")


def check_collapse(stats: dict, ref: dict, frac: float = 0.25) -> bool:
    """Heuristic flag: a rank/spread metric fell below `frac` of its step-0 value.
    (Random-init BERT is already anisotropic, so absolute thresholds mislead.)
    The full curves in logs/diag.jsonl are what matters."""
    return any(stats[k] < frac * ref[k] for k in COLLAPSE_KEYS if k in stats and k in ref)


def probe_memory(model, opt, params, cfg, tokenizer, device, amp_dtype):
    """Run full train steps on worst-case batches (every sentence as long as the longest) with growing batch size."""
    L = worst_case_length(cfg)
    collator = SpanMaskCollator(seed=0, **collate_kwargs(cfg, tokenizer))
    total = torch.cuda.get_device_properties(device).total_memory / 2**30
    print(f"GPU memory: {total:.1f} GiB  |  setting={cfg['setting']}  L={L}  K={cfg['loss']['num_samples']}")
    for bs in (128, 256, 384, 512, 640, 768, 896, 1024):
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()
        seqs = [torch.cat([torch.tensor([tokenizer.cls_token_id]),
                           torch.randint(1000, 30000, (L - 2,)),
                           torch.tensor([tokenizer.sep_token_id])]) for _ in range(bs)]
        batch = {k: v.to(device) for k, v in collator(seqs).items()}
        try:
            for _ in range(2):
                train_step(model, opt, params, batch, 1.0, amp_dtype, device)
            torch.cuda.synchronize()
            peak = torch.cuda.max_memory_allocated() / 2**30
            print(f"  batch_size={bs:5d}  peak={peak:6.1f} GiB  ({100 * peak / total:.0f}%)")
        except torch.OutOfMemoryError:
            print(f"  batch_size={bs:5d}  OOM")
            break
        finally:
            del batch
            opt.zero_grad(set_to_none=True)
    print("Choose the largest batch size that stays below ~90% (leave headroom for downstream eval).")


def benchmark(model, opt, params, loader, cfg, device, amp_dtype, num_steps, warmup=20):
    """Time real training steps and project the duration of the full run."""
    o = cfg["optim"]
    torch.cuda.reset_peak_memory_stats()
    it = iter(loader)
    n_tok, t0 = 0, None
    for i in range(warmup + num_steps):
        if i == warmup:
            torch.cuda.synchronize()
            t0 = time.time()
        batch = {k: v.to(device, non_blocking=True) for k, v in next(it).items()}
        out = train_step(model, opt, params, batch, o["grad_clip"], amp_dtype, device)
        if model.use_ema:
            model.update_target_encoder(cfg["ema"]["start"])
        if i >= warmup:
            n_tok += int(batch["attention_mask"].sum())
    torch.cuda.synchronize()
    sec_per_step = (time.time() - t0) / num_steps
    hours = sec_per_step * len(loader) * o["epochs"] / 3600   # one step per micro-batch of the loader
    print(f"BENCH setting={cfg['setting']} batch_size={o['batch_size']} "
          f"sec/step={sec_per_step:.3f} tok/s={n_tok / (sec_per_step * num_steps):.0f} "
          f"steps/epoch={len(loader)} train_hours={hours:.2f} "
          f"peak_mem_gib={torch.cuda.max_memory_allocated() / 2**30:.1f} loss={float(out['loss']):.4f}")


# ── main ──────────────────────────────────────────────────────────────────────

def main():
    p = argparse.ArgumentParser()
    p.add_argument("--setting", choices=["ema"], default="ema", help="anti-collapse: EMA teacher + stop-grad")
    p.add_argument("--config", default="configs/default.yaml")
    p.add_argument("--out_dir", default=None, help="default: runs/<setting>")
    p.add_argument("--resume", action="store_true", help="resume from <out_dir>/last.pt")
    p.add_argument("--probe_memory", action="store_true")
    p.add_argument("--bench_steps", type=int, default=0,
                   help="time this many real training steps, print the projected run time, exit")
    p.add_argument("--set", nargs="*", default=[], metavar="KEY=VALUE")
    args = p.parse_args()

    cfg = load_config(args.config, args.setting, args.set)
    out_dir = Path(args.out_dir or f"runs/{args.setting}")
    out_dir.mkdir(parents=True, exist_ok=True)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    amp_dtype = torch.bfloat16 if cfg["optim"]["bf16"] else None
    torch.manual_seed(cfg["seed"])
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True

    tokenizer = BertTokenizerFast.from_pretrained(cfg["data"]["tokenizer"])
    model = build_model(cfg, args.setting).to(device)
    opt, params = build_optimizer(model, cfg["optim"], device)
    n_train = sum(p.numel() for p in params) / 1e6
    print(f"{type(model).__name__} [{cfg['model'].get('family', 'tjepa')}]  trainable {n_train:.1f}M  device={device}")

    if args.probe_memory:
        probe_memory(model, opt, params, cfg, tokenizer, device, amp_dtype)
        return

    d, o, lg = cfg["data"], cfg["optim"], cfg["logging"]
    accum = o.get("grad_accum", 1)
    if accum == "auto":
        print(f"choosing grad_accum for effective batch {o['batch_size']}:")
        accum = find_grad_accum(model, params, cfg, tokenizer, device, amp_dtype)
    accum = int(accum)
    if o["batch_size"] % accum:
        raise ValueError(f"batch_size {o['batch_size']} is not divisible by grad_accum {accum}")
    micro = o["batch_size"] // accum
    mask_kw = collate_kwargs(cfg, tokenizer)
    train_loader = make_loader(d["data_dir"], "train", micro, num_workers=d["num_workers"],
                               seed=cfg["seed"], train=True, **mask_kw)
    val_loader = make_loader(d["data_dir"], "val", micro, num_workers=2,
                             seed=cfg["seed"], train=False, **mask_kw)
    diag_batches = fixed_batches(d["data_dir"], "val", lg["diag_num_sentences"],
                                 lg["diag_batch_size"], seed=cfg["seed"], **mask_kw)
    steps_per_epoch = len(train_loader) // accum              # optimizer steps
    total_steps = o["epochs"] * steps_per_epoch
    print(f"{len(train_loader.dataset):,} sentences  |  {steps_per_epoch:,} steps/epoch  "
          f"|  {total_steps:,} steps total  |  batch_size={o['batch_size']} = {accum} × {micro}")
    probe = None
    if lg.get("centroid_probes", 0):
        probe = load_probe(d["data_dir"], tokenizer, lg["centroid_probes"], lg["centroid_alternatives"],
                           lg.get("centroid_oracle", "bert-base-uncased"), device)
    cd_kw = dict(eval_encoder=cfg["eval"]["encoder"], mask_token_id=tokenizer.mask_token_id)
    if args.bench_steps:
        benchmark(model, opt, params, train_loader, cfg, device, amp_dtype, args.bench_steps)
        return

    logger = JsonlLogger(out_dir / "logs")
    start_epoch, step = 0, 0
    ckpt_path = out_dir / "last.pt"
    if args.resume and ckpt_path.exists():
        ckpt = torch.load(ckpt_path, map_location=device)
        model.load_state_dict(ckpt["model"])
        opt.load_state_dict(ckpt["opt"])
        start_epoch, step = ckpt["epoch"], ckpt["step"]
        print(f"Resumed from {ckpt_path} at epoch {start_epoch}, step {step}")
        with open(out_dir / "logs" / "diag.jsonl") as f:
            ref_stats = json.loads(f.readline())
    else:
        yaml.safe_dump(cfg, open(out_dir / "config.yaml", "w"), sort_keys=False)
        ref_stats = run_diagnostics(model, diag_batches, device, amp_dtype, cfg["eval"]["encoder"])
        if probe is not None:
            cd, units = centroid_stats(model, probe, device, amp_dtype, return_units=True, **cd_kw)
            ref_stats.update(cd)
            torch.save(dict(units=units, epoch=0, step=0), out_dir / "centroid_ep000.pt")
        logger.write("diag", dict(step=0, epoch=0, **ref_stats))
        if cfg["eval"]["at_start"]:
            downstream(model.backbone(cfg["eval"]["encoder"]), tokenizer, cfg, device, 0, 0, logger)

    # divergence rule (divergence.py): a run that diverges after a healthy phase is reported at its
    # last end-of-epoch checkpoint before the onset, evaluated here and logged with prediverge: true
    div_path = out_dir / DIVERGENCE_FILE
    diverged = json.loads(div_path.read_text()) if div_path.exists() else None
    monitor = DivergenceMonitor(**RULE)
    if args.resume and diverged is None:
        monitor = replay(read_jsonl(out_dir / "logs" / "train.jsonl"), read_jsonl(out_dir / "logs" / "diag.jsonl"))

    def on_divergence() -> dict:
        v = verdict(monitor, steps_per_epoch, RULE)
        ep = v["report_epoch"]
        print(f"  ⚠ DIVERGENCE: onset at step {v['onset_step']:,} ({v['reason']}); "
              + (f"reported at epoch {ep}" if ep else "no healthy epoch before it, reported at its final epoch"),
              flush=True)
        path = out_dir / f"backbone_ep{ep:03d}.pt" if ep else None
        if path is not None and not path.exists():
            v["missing_checkpoint"] = True
            print(f"  ⚠ {path.name} is missing: the pre-divergence epoch cannot be evaluated", flush=True)
        elif path is not None and not any(r["epoch"] == ep for r in read_jsonl(out_dir / "logs" / "downstream.jsonl")):
            enc = load_backbone(path, device)
            downstream(enc, tokenizer, cfg, device, ep, ep * steps_per_epoch, logger, prediverge=True)
            del enc
        v["stopped"] = bool(lg.get("stop_on_divergence", False))
        div_path.write_text(json.dumps(v, indent=2) + "\n")
        return v

    if lg.get("divergence", True) and diverged is None and monitor.onset is not None:
        diverged = on_divergence()        # confirmed in the logs, but the run stopped before handling it
    if diverged and diverged.get("stopped"):
        print(f"Stopped at the divergence recorded in {div_path}; nothing to train.")
        return
    check_divergence = lg.get("divergence", True) and diverged is None
    # logging.stop_after_epoch: end the run after that epoch's evaluation, the schedules still spanning
    # optim.epochs (an arm reported at an earlier epoch, e.g. a collapsed one: run_seeds_10M.sh)
    stop_after = lg.get("stop_after_epoch")
    if stop_after and start_epoch >= stop_after:
        print(f"Stopped after epoch {stop_after} (logging.stop_after_epoch); nothing to train.")
        return

    model.train()
    stop = False
    for epoch in range(start_epoch, o["epochs"]):
        train_loader.batch_sampler.set_epoch(epoch)
        acc, n_acc, n_tok, t0 = defaultdict(float), 0, 0, time.time()

        for i, batch in enumerate(train_loader):
            if i >= steps_per_epoch * accum:                  # drop an incomplete last accumulation group
                break
            if i % accum == 0:
                lr, wd = lr_at(step, total_steps, o), wd_at(step, total_steps, o)
                for g in opt.param_groups:
                    g["lr"] = lr
                    if g["weight_decay"] != 0.0:
                        g["weight_decay"] = wd
                opt.zero_grad(set_to_none=True)
            batch = {k: v.to(device, non_blocking=True) for k, v in batch.items()}
            out = forward_backward(model, batch, 1.0 / accum, amp_dtype, device)
            for k, v in out.items():
                acc[k] = acc[k] + v.detach().float()
            n_acc += 1
            n_tok += batch["attention_mask"].sum()
            if (i + 1) % accum:
                continue

            acc["grad_norm"] = acc["grad_norm"] + torch.nn.utils.clip_grad_norm_(params, o["grad_clip"]).float() * accum
            opt.step()
            tau = None
            if model.use_ema:
                tau = tau_at(step, total_steps, cfg["ema"])
                model.update_target_encoder(tau)
            step += 1

            if step % lg["log_every"] == 0:
                dt = time.time() - t0
                rec = {k: float(v) / n_acc for k, v in acc.items()}
                if "pair" in rec:
                    rec["disp_ratio"] = rec["pair"] / max(rec["attraction"], 1e-12)
                rec.update(step=step, epoch=step / steps_per_epoch,
                           lr=lr, wd=wd, tau=tau, tok_per_s=float(n_tok) / dt,
                           seq_per_s=n_acc * micro / dt)
                if not math.isfinite(rec["loss"]):
                    raise FloatingPointError(f"non-finite loss at step {step}: {rec}")
                logger.write("train", rec)
                if check_divergence:
                    monitor.grad(step, rec["grad_norm"])
                extra = "".join(f"  {k} {rec[k]:.4f}" for k in ("energy_score", "disp_ratio", "mlm_acc", "sbo_acc", "disc_acc",
                                                                  "latent_loss", "inv_loss", "on_diag")
                                if k in rec)
                print(f"ep {epoch + 1:2d} step {step:7d}  loss {rec['loss']:.4f}{extra}  "
                      f"gn {rec['grad_norm']:.2f}  lr {lr:.2e}  {rec['tok_per_s'] / 1e3:.0f}k tok/s",
                      flush=True)
                acc, n_acc, n_tok, t0 = defaultdict(float), 0, 0, time.time()

            if step % lg["diag_every"] == 0:
                stats = run_diagnostics(model, diag_batches, device, amp_dtype, cfg["eval"]["encoder"])
                if probe is not None:
                    stats.update(centroid_stats(model, probe, device, amp_dtype, **cd_kw))
                stats["collapse_flag"] = check_collapse(stats, ref_stats)
                logger.write("diag", dict(step=step, epoch=step / steps_per_epoch, **stats))
                parts = [f"{k.split('/')[-1]} {stats[k]:.3f}" for k in
                         ("diag/energy_score", "diag/disp_ratio", "target_tok/norm_rank", "backbone_sent/norm_rank",
                          "backbone_sent/cos", "cd/centroid_gap_hi", "cd/bb_alt_spread_rel") if k in stats]
                print("  [diag] " + "  ".join(parts) + ("  ⚠ POSSIBLE COLLAPSE" if stats["collapse_flag"] else ""),
                      flush=True)
                if check_divergence and monitor.diag(step, stats.get("backbone_sent/cos"),
                                                     stats.get("backbone_sent/eff_rank")):
                    diverged, check_divergence = on_divergence(), False
                    model.train()
                    if diverged["stopped"]:
                        stop = True
                        break

        if stop:
            break

        # ── end of epoch ──
        ep = epoch + 1
        val = evaluate_val_loss(model, val_loader, device, amp_dtype)
        logger.write("val", dict(step=step, epoch=ep, **val))
        print(f"== epoch {ep} done  " + "  ".join(f"{k[4:]} {v:.4f}" for k, v in val.items()
                                                  if k in ("val/loss", "val/energy_score", "val/disp_ratio")), flush=True)
        tmp = ckpt_path.with_suffix(".tmp")     # write-then-rename: never leave a half-written last.pt
        torch.save(dict(model=model.state_dict(), opt=opt.state_dict(), epoch=ep, step=step, cfg=cfg), tmp)
        tmp.replace(ckpt_path)
        evaluated = ep % cfg["eval"]["every_epochs"] == 0 or ep == o["epochs"]
        if evaluated or lg.get("backbone_every_epoch", True):   # every epoch: a pre-divergence checkpoint exists
            save_backbone(model, cfg, ep, out_dir / f"backbone_ep{ep:03d}.pt")
            if probe is not None:     # per-probe centroid metrics, for paired comparisons across models
                _, units = centroid_stats(model, probe, device, amp_dtype, return_units=True, **cd_kw)
                torch.save(dict(units=units, epoch=ep, step=step), out_dir / f"centroid_ep{ep:03d}.pt")
            if monitor.pending is None:     # keep everything while a divergence may be underway
                prune_backbones(out_dir, cfg, lg.get("keep_backbones", 2),
                                protect={diverged["report_epoch"]} if diverged else ())
        if evaluated:
            downstream(model.backbone(cfg["eval"]["encoder"]), tokenizer, cfg, device, ep, step, logger)
        model.train()
        if stop_after and ep >= stop_after:
            print(f"Stopped after epoch {ep} (logging.stop_after_epoch)", flush=True)
            break

    if stop:
        print(f"Stopped after the divergence (logging.stop_on_divergence); see {div_path}")
    print(f"Finished. Logs in {out_dir / 'logs'}  —  plot with: python src/plot_diagnostics.py {out_dir}")


if __name__ == "__main__":
    main()
