# probe.py — [Energy T-JEPA] frozen evaluation of an image run (docs/IMAGE_EXPERIMENT.md, section 4)
# ─────────────────────────────────────────────────────────────────────────────
# Features: the target encoder, average-pooled last-layer patch tokens (as in I-JEPA's linear evaluation),
# deterministic Resize 256 → CenterCrop 224, extracted once to <run_dir>/features_{train,val}.pt.
#   linear  linear head on all training images, standardized features, fixed recipe, no early stopping
#   low1    the same head on 1% of the labels (seeded random subset per class; --subset_file for a fixed list)
#   knn     k = 20, cosine, temperature-weighted votes (T = 0.07)
# Per evaluation and head seed: one JSON line in --out and a boolean vector of per-image correctness on the
# 50k validation images (<run_dir>/correct_<eval>_s<seed>.npy) for paired McNemar tests.
#
#   python probe.py --run_dir ../../runs/image_in1k/img_mse --out ../../results/image_in1k/probe.jsonl
# ─────────────────────────────────────────────────────────────────────────────

import argparse
import json
import math
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
import yaml
from torchvision import transforms as tv
from torchvision.datasets import ImageFolder

from src.helper import init_model

NORM = ((0.485, 0.456, 0.406), (0.229, 0.224, 0.225))


@torch.no_grad()
def extract(encoder, folder, device, batch_size=512, workers=16):
    tf = tv.Compose([tv.Resize(256), tv.CenterCrop(224), tv.ToTensor(), tv.Normalize(*NORM)])
    ds = ImageFolder(folder, transform=tf)
    dl = torch.utils.data.DataLoader(ds, batch_size=batch_size, num_workers=workers, pin_memory=True)
    feats, labels = [], []
    for x, y in dl:
        with torch.autocast("cuda", dtype=torch.bfloat16):
            h = encoder(x.to(device, non_blocking=True))          # [B, N, D], final norm included
        feats.append(h.float().mean(1).half().cpu())
        labels.append(y)
    return torch.cat(feats), torch.cat(labels)


def load_target_encoder(run_dir, device):
    args = yaml.safe_load((run_dir / "params-ijepa.yaml").read_text())
    meta, mask, data = args["meta"], args["mask"], args["data"]
    enc = init_model(device, mask["patch_size"], meta["model_name"], data["crop_size"], meta["pred_depth"],
                     meta["pred_emb_dim"])[0]
    ck = torch.load(run_dir / f"{args['logging']['write_tag']}-latest.pth.tar", map_location="cpu")
    enc.load_state_dict({k.removeprefix("module."): v for k, v in ck["target_encoder"].items()})
    return enc.eval(), data, ck.get("epoch")


def train_linear(xtr, ytr, xva, n_cls, seed, epochs, lr=1e-3, wd=1e-4, batch=1024):
    """Linear head on standardized features (train statistics), AdamW + cosine, fixed epochs."""
    g = torch.Generator(device="cpu").manual_seed(seed)
    torch.manual_seed(seed)
    mu, sd = xtr.mean(0), xtr.std(0) + 1e-6
    xtr, xva = (xtr - mu) / sd, (xva - mu) / sd
    head = torch.nn.Linear(xtr.size(1), n_cls).to(xtr.device)
    opt = torch.optim.AdamW(head.parameters(), lr=lr, weight_decay=wd)
    steps = epochs * math.ceil(len(xtr) / batch)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=steps)
    for _ in range(epochs):
        perm = torch.randperm(len(xtr), generator=g).to(xtr.device)
        for i in range(0, len(xtr), batch):
            idx = perm[i:i + batch]
            loss = F.cross_entropy(head(xtr[idx]), ytr[idx])
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
            sched.step()
    with torch.no_grad():
        return torch.cat([head(xva[i:i + 4096]).argmax(1) for i in range(0, len(xva), 4096)])


@torch.no_grad()
def knn(xtr, ytr, xva, n_cls, k=20, T=0.07):
    xtr, xva = F.normalize(xtr, dim=1), F.normalize(xva, dim=1)
    preds = []
    for i in range(0, len(xva), 1024):
        sim, idx = (xva[i:i + 1024] @ xtr.T).topk(k, dim=1)
        votes = torch.zeros(len(idx), n_cls, device=xva.device)
        votes.scatter_add_(1, ytr[idx], (sim / T).exp())
        preds.append(votes.argmax(1))
    return torch.cat(preds)


def one_percent(ytr, n_cls, seed, subset_file=None, files=None):
    if subset_file:                       # a fixed list of file names (e.g. the standard 1% split)
        keep = set(Path(subset_file).read_text().split())
        return torch.tensor([i for i, f in enumerate(files) if Path(f).name in keep])
    g = torch.Generator().manual_seed(seed)
    idx = []
    for c in range(n_cls):
        members = (ytr == c).nonzero().squeeze(1)
        n = max(1, round(0.01 * len(members)))
        idx.append(members[torch.randperm(len(members), generator=g)[:n]])
    return torch.cat(idx)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--run_dir", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--evals", nargs="+", default=["linear", "low1", "knn"])
    p.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2], help="head seeds (linear, low1)")
    p.add_argument("--epochs", type=int, default=20, help="linear head epochs (low1: 5x, on 1% of the data)")
    p.add_argument("--subset_file", default=None)
    args = p.parse_args()
    device = torch.device("cuda")
    run_dir = Path(args.run_dir)

    cache = run_dir / "features.pt"
    if cache.exists():
        f = torch.load(cache)
    else:
        enc, data, epoch = load_target_encoder(run_dir, device)
        root = Path(data["root_path"]) / data["image_folder"]
        xtr, ytr = extract(enc, root / "train", device)
        xva, yva = extract(enc, root / "val", device)
        f = dict(xtr=xtr, ytr=ytr, xva=xva, yva=yva, epoch=epoch,
                 train_files=[s for s, _ in ImageFolder(str(root / "train")).samples])
        torch.save(f, cache)
    xtr, ytr = f["xtr"].float().to(device), f["ytr"].to(device)
    xva, yva = f["xva"].float().to(device), f["yva"].to(device)
    n_cls = int(ytr.max()) + 1

    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    for ev in args.evals:
        for seed in (args.seeds if ev != "knn" else [0]):
            if ev == "linear":
                pred = train_linear(xtr, ytr, xva, n_cls, seed, args.epochs)
            elif ev == "low1":
                idx = one_percent(f["ytr"], n_cls, seed, args.subset_file, f["train_files"]).to(device)
                pred = train_linear(xtr[idx], ytr[idx], xva, n_cls, seed, 5 * args.epochs, batch=256)
            else:
                pred = knn(xtr, ytr, xva, n_cls)
            correct = (pred == yva).cpu().numpy()
            np.save(run_dir / f"correct_{ev}_s{seed}.npy", correct)
            row = dict(arm=run_dir.name, eval=ev, seed=seed, top1=100 * float(correct.mean()), epoch=f["epoch"])
            with open(args.out, "a") as fh:
                fh.write(json.dumps(row) + "\n")
            print(row)


if __name__ == "__main__":
    main()
