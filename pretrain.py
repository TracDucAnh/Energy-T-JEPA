# pretrain.py
# ─────────────────────────────────────────────────────────────────────────────
# Stage 1: pretrain Energy T-JEPA, with collapse diagnostics over time and a
# frozen-backbone downstream evaluation (stage 2) every `eval.every_epochs`.
#
#   python pretrain.py --setting ema
#   python pretrain.py --setting sigreg
#   python pretrain.py --setting sigreg --probe_memory      # find the batch size
#   python pretrain.py --setting ema --resume                # continue runs/ema
#
# Output in runs/<setting>/:
#   config.yaml, last.pt, backbone_epXXX.pt,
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

from data import SpanMaskCollator, fixed_batches, make_loader
from diagnostics import evaluate_val_loss, run_diagnostics
from downstream import evaluate_backbone
from tjepa import EnergyTJEPA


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

def lr_at(step: int, total: int, o: dict) -> float:
    warmup = min(o["warmup_steps"], max(total // 10, 1))
    if step < warmup:
        return o["lr"] * (step + 1) / warmup
    progress = (step - warmup) / max(total - warmup, 1)
    return o["min_lr"] + (o["lr"] - o["min_lr"]) * 0.5 * (1 + math.cos(math.pi * progress))


def tau_at(step: int, total: int, e: dict) -> float:
    """Linear τ ramp over the first `ramp_frac` of training (1.0 = the whole run), then constant."""
    ramp = max(int(e.get("ramp_frac", 1.0) * total), 1)
    return e["start"] + (e["end"] - e["start"]) * min(step / ramp, 1.0)


# ── training pieces ───────────────────────────────────────────────────────────

def build_optimizer(model, o: dict, device):
    decay, no_decay = [], []
    for name, p in model.named_parameters():
        if p.requires_grad:
            (no_decay if p.ndim < 2 else decay).append(p)
    groups = [dict(params=decay, weight_decay=o["weight_decay"]),
              dict(params=no_decay, weight_decay=0.0)]
    opt = torch.optim.AdamW(groups, lr=o["lr"], betas=(0.9, 0.98),
                            fused=torch.device(device).type == "cuda")
    return opt, decay + no_decay


def train_step(model, opt, params, batch, grad_clip, amp_dtype, device, grad_accum: int = 1):
    """One optimizer step. With grad_accum > 1 the batch is split into that many contiguous
    micro-batches whose loss/grad_accum gradients are summed before clipping and the step, so
    the effective batch (and the step count / schedules) stays that of the full batch. Only
    batch-level statistics (SIGReg) differ slightly from a true large batch."""
    opt.zero_grad(set_to_none=True)
    if grad_accum == 1:
        micro = [batch]
    else:
        micro = [dict(zip(batch, vs)) for vs in zip(*(v.chunk(grad_accum) for v in batch.values()))]
    out = {}
    for mb in micro:
        with torch.autocast(device_type=torch.device(device).type, dtype=amp_dtype,
                            enabled=amp_dtype is not None):
            o = model(mb)
        (o["loss"] / len(micro)).backward()
        for k, v in o.items():
            out[k] = out.get(k, 0.0) + v.detach().float() / len(micro)
    out["grad_norm"] = torch.nn.utils.clip_grad_norm_(params, grad_clip)
    opt.step()
    return out


def save_backbone(model, cfg, epoch, path: Path):
    enc = model.backbone(cfg["eval"]["encoder"])
    torch.save(dict(encoder=enc.state_dict(), max_length=cfg["model"]["max_length"],
                    epoch=epoch, setting=cfg["setting"]), path)


def downstream(model, tokenizer, cfg, device, epoch, step, logger):
    print(f"  ── downstream eval @ epoch {epoch} ──", flush=True)
    t0 = time.time()
    results = evaluate_backbone(model.backbone(cfg["eval"]["encoder"]), tokenizer, cfg["eval"], device)
    flat = {f"{task}/{k}": v for task, r in results.items() for k, v in r.items()}
    logger.write("downstream", dict(epoch=epoch, step=step, **flat))
    print(f"  ── downstream done in {time.time() - t0:.0f}s ──", flush=True)
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


COLLAPSE_KEYS = ("target_tok/norm_rank", "target_tok/std", "backbone_sent/norm_rank", "backbone_sent/std")


def check_collapse(stats: dict, ref: dict, frac: float = 0.25) -> bool:
    """Heuristic flag: a rank/spread metric fell below `frac` of its step-0 value.
    (Random-init BERT is already anisotropic, so absolute thresholds mislead.)
    The full curves in logs/diag.jsonl are what matters."""
    return any(stats[k] < frac * ref[k] for k in COLLAPSE_KEYS)


def probe_memory(model, opt, params, cfg, tokenizer, device, amp_dtype):
    """Run full train steps on worst-case (max_length) batches with growing batch size."""
    L = cfg["model"]["max_length"]
    collator = SpanMaskCollator(tokenizer.mask_token_id, tokenizer.pad_token_id,
                                cfg["data"]["mask_ratio"], cfg["data"]["max_span_length"], seed=0)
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
                train_step(model, opt, params, batch, 1.0, amp_dtype, device,
                           cfg["optim"].get("grad_accum", 1))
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
        out = train_step(model, opt, params, batch, o["grad_clip"], amp_dtype, device, o.get("grad_accum", 1))
        if model.use_ema:
            model.update_target_encoder(cfg["ema"]["start"])
        if i >= warmup:
            n_tok += int(batch["attention_mask"].sum())
    torch.cuda.synchronize()
    sec_per_step = (time.time() - t0) / num_steps
    hours = sec_per_step * len(loader) * o["epochs"] / 3600
    print(f"BENCH setting={cfg['setting']} batch_size={o['batch_size']} "
          f"sec/step={sec_per_step:.3f} tok/s={n_tok / (sec_per_step * num_steps):.0f} "
          f"steps/epoch={len(loader)} train_hours={hours:.2f} "
          f"peak_mem_gib={torch.cuda.max_memory_allocated() / 2**30:.1f} loss={float(out['loss']):.4f}")


# ── main ──────────────────────────────────────────────────────────────────────

def main():
    p = argparse.ArgumentParser()
    p.add_argument("--setting", choices=["ema", "sigreg"], required=True)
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
    model = EnergyTJEPA(anti_collapse=args.setting, **cfg["model"], **cfg["loss"]).to(device)
    opt, params = build_optimizer(model, cfg["optim"], device)
    n_enc = sum(p.numel() for p in model.context_encoder.parameters()) / 1e6
    n_pred = sum(p.numel() for p in model.predictor.parameters()) / 1e6
    print(f"Energy T-JEPA [{args.setting}]  encoder {n_enc:.1f}M  predictor {n_pred:.1f}M  device={device}")

    if args.probe_memory:
        probe_memory(model, opt, params, cfg, tokenizer, device, amp_dtype)
        return

    d, o, lg = cfg["data"], cfg["optim"], cfg["logging"]
    if o["batch_size"] % o.get("grad_accum", 1):
        raise ValueError(f"optim.batch_size={o['batch_size']} must be divisible by optim.grad_accum={o.get('grad_accum', 1)}")
    mask_kw = dict(mask_token_id=tokenizer.mask_token_id, pad_token_id=tokenizer.pad_token_id,
                   mask_ratio=d["mask_ratio"], max_span_length=d["max_span_length"],
                   masking=d.get("masking", "span"), vocab_size=tokenizer.vocab_size)
    train_loader = make_loader(d["data_dir"], "train", o["batch_size"], num_workers=d["num_workers"],
                               seed=cfg["seed"], train=True, **mask_kw)
    val_loader = make_loader(d["data_dir"], "val", o["batch_size"], num_workers=2,
                             seed=cfg["seed"], train=False, **mask_kw)
    diag_batches = fixed_batches(d["data_dir"], "val", lg["diag_num_sentences"],
                                 lg["diag_batch_size"], seed=cfg["seed"], **mask_kw)
    steps_per_epoch = len(train_loader)
    total_steps = o["epochs"] * steps_per_epoch
    print(f"{len(train_loader.dataset):,} sentences  |  {steps_per_epoch:,} steps/epoch  "
          f"|  {total_steps:,} steps total  |  batch_size={o['batch_size']}"
          + (f" = {o['grad_accum']} × {o['batch_size'] // o['grad_accum']} (grad accumulation)" if o.get("grad_accum", 1) > 1 else ""))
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
        logger.write("diag", dict(step=0, epoch=0, **ref_stats))
        if cfg["eval"]["at_start"]:
            downstream(model, tokenizer, cfg, device, 0, 0, logger)

    model.train()
    for epoch in range(start_epoch, o["epochs"]):
        train_loader.batch_sampler.set_epoch(epoch)
        acc, n_acc, n_tok, t0 = defaultdict(float), 0, 0, time.time()

        for batch in train_loader:
            lr = lr_at(step, total_steps, o)
            for g in opt.param_groups:
                g["lr"] = lr
            batch = {k: v.to(device, non_blocking=True) for k, v in batch.items()}
            out = train_step(model, opt, params, batch, o["grad_clip"], amp_dtype, device, o.get("grad_accum", 1))
            tau = None
            if model.use_ema:
                tau = tau_at(step, total_steps, cfg["ema"])
                model.update_target_encoder(tau)
            step += 1

            for k, v in out.items():
                acc[k] = acc[k] + v.detach().float()
            n_acc += 1
            n_tok += batch["attention_mask"].sum()

            if step % lg["log_every"] == 0:
                dt = time.time() - t0
                rec = {k: float(v) / n_acc for k, v in acc.items()}
                rec["disp_ratio"] = rec["pair"] / max(rec["attraction"], 1e-12)
                rec.update(step=step, epoch=step / steps_per_epoch,
                           lr=lr, tau=tau, tok_per_s=float(n_tok) / dt,
                           seq_per_s=n_acc * o["batch_size"] / dt)
                if not math.isfinite(rec["loss"]):
                    raise FloatingPointError(f"non-finite loss at step {step}: {rec}")
                logger.write("train", rec)
                sig = f"  sigreg {rec['sigreg']:.3f}" if "sigreg" in rec else ""
                print(f"ep {epoch + 1:2d} step {step:7d}  loss {rec['loss']:.4f}  "
                      f"ES {rec['energy_score']:.4f}  disp {rec['disp_ratio']:.3f}{sig}  "
                      f"gn {rec['grad_norm']:.2f}  lr {lr:.2e}  {rec['tok_per_s'] / 1e3:.0f}k tok/s",
                      flush=True)
                acc, n_acc, n_tok, t0 = defaultdict(float), 0, 0, time.time()

            if step % lg["diag_every"] == 0:
                stats = run_diagnostics(model, diag_batches, device, amp_dtype, cfg["eval"]["encoder"])
                stats["collapse_flag"] = check_collapse(stats, ref_stats)
                logger.write("diag", dict(step=step, epoch=step / steps_per_epoch, **stats))
                print(f"  [diag] ES {stats['diag/energy_score']:.4f}  disp {stats['diag/disp_ratio']:.3f}  "
                      f"rank tgt {stats['target_tok/norm_rank']:.3f} / sent {stats['backbone_sent/norm_rank']:.3f}  "
                      f"std {stats['backbone_sent/std']:.3f}  cos {stats['backbone_sent/cos']:.3f}"
                      + ("  ⚠ POSSIBLE COLLAPSE" if stats["collapse_flag"] else ""), flush=True)

        # ── end of epoch ──
        ep = epoch + 1
        val = evaluate_val_loss(model, val_loader, device, amp_dtype)
        logger.write("val", dict(step=step, epoch=ep, **val))
        print(f"== epoch {ep} done  val ES {val['val/energy_score']:.4f}  "
              f"disp {val['val/disp_ratio']:.3f}", flush=True)
        tmp = ckpt_path.with_suffix(".tmp")     # write-then-rename: never leave a half-written last.pt
        torch.save(dict(model=model.state_dict(), opt=opt.state_dict(), epoch=ep, step=step, cfg=cfg), tmp)
        tmp.replace(ckpt_path)
        if ep % cfg["eval"]["every_epochs"] == 0 or ep == o["epochs"]:
            save_backbone(model, cfg, ep, out_dir / f"backbone_ep{ep:03d}.pt")
            downstream(model, tokenizer, cfg, device, ep, step, logger)
            model.train()

    print(f"Finished. Logs in {out_dir / 'logs'}  —  plot with: python plot_diagnostics.py {out_dir}")


if __name__ == "__main__":
    main()
