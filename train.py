"""Train one variant.

    python train.py --variant full
    python train.py --variant baseline --epochs 100 --encoder resnet34
"""
import argparse
import json
import os
import random
import time

import numpy as np
import torch
from torch.utils.data import DataLoader

from src.config import VARIANTS
from src.dataset import CrackDataset, train_val_indices, _pair_files
from src.losses import SegLoss
from src.metrics import MetricAccumulator
from src.models import FuzzEviUNet, to_probs_uncertainty, count_params


def get_args():
    ap = argparse.ArgumentParser()
    ap.add_argument("--variant", default="full", choices=list(VARIANTS))
    ap.add_argument("--data", default="data/DeepCrack")
    ap.add_argument("--encoder", default="resnet18", choices=["resnet18", "resnet34"])
    ap.add_argument("--no-pretrained", action="store_true")
    ap.add_argument("--epochs", type=int, default=100)
    ap.add_argument("--batch", type=int, default=8)
    ap.add_argument("--crop", type=int, default=384)
    ap.add_argument("--lr", type=float, default=5e-4)
    ap.add_argument("--wd", type=float, default=1e-4)
    ap.add_argument("--tau", type=float, default=1.0, help="fuzzy label temperature (px)")
    ap.add_argument("--fec-weight", type=float, default=0.5)
    ap.add_argument("--kl-weight", type=float, default=0.2, help="EDL KL regulariser weight")
    ap.add_argument("--pos-weight", type=float, default=1.0,
                    help="crack-pixel weight in CE/NLL (>1 biases probabilities -> worse calibration)")
    ap.add_argument("--val-every", type=int, default=5)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--max-iters", type=int, default=0, help="debug: stop epoch after N iters")
    ap.add_argument("--out", default="checkpoints")
    ap.add_argument("--tag", default="", help="suffix for run name (e.g. _s1)")
    return ap.parse_args()


def seed_all(s):
    random.seed(s); np.random.seed(s); torch.manual_seed(s); torch.cuda.manual_seed_all(s)


@torch.no_grad()
def validate(model, loader, head, device):
    model.eval()
    acc = MetricAccumulator()
    for b in loader:
        x = b["image"].to(device)
        with torch.autocast(device_type=device.type, dtype=torch.float16, enabled=device.type == "cuda"):
            out = model(x)
        p, u, _ = to_probs_uncertainty(out.float(), head)
        for i in range(x.shape[0]):
            h, w = b["hw"][i].tolist()
            acc.update(p[i, :h, :w], u[i, :h, :w], b["mask"][i, :h, :w])
    return acc.compute()


def main():
    a = get_args()
    seed_all(a.seed)
    cfg = VARIANTS[a.variant]
    run = a.variant + a.tag
    os.makedirs(a.out, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"[{run}] device={device} cfg={cfg}")

    n = len(_pair_files(a.data, "train"))
    tr_idx, va_idx = train_val_indices(n, 0.1, seed=0)
    tr = CrackDataset(a.data, "train", "train", a.crop, a.tau, indices=tr_idx)
    va = CrackDataset(a.data, "train", "eval", tau=a.tau, indices=va_idx)
    tl = DataLoader(tr, a.batch, shuffle=True, num_workers=a.workers, drop_last=True,
                    pin_memory=True, persistent_workers=a.workers > 0)
    vl = DataLoader(va, 1, shuffle=False, num_workers=min(2, a.workers))

    model = FuzzEviUNet(a.encoder, not a.no_pretrained, cfg["fuzzy_gate"], cfg["head"]).to(device)
    print(f"params: {count_params(model):.2f} M | train {len(tr)} | val {len(va)}")
    enc = [p for n_, p in model.named_parameters() if n_.startswith(("stem", "l1", "l2", "l3", "l4"))]
    dec = [p for n_, p in model.named_parameters() if not n_.startswith(("stem", "l1", "l2", "l3", "l4"))]
    opt = torch.optim.AdamW([{"params": enc, "lr": a.lr * 0.5}, {"params": dec, "lr": a.lr}],
                            weight_decay=a.wd)
    steps = a.epochs * (a.max_iters or len(tl))
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=[a.lr * 0.5, a.lr], total_steps=steps,
                                                pct_start=0.05)
    scaler = torch.amp.GradScaler("cuda", enabled=device.type == "cuda")
    crit = SegLoss(cfg["head"], cfg["fuzzy_labels"], cfg["fec"], a.fec_weight, pos_weight=a.pos_weight,
                   kl_weight=a.kl_weight)

    history, best, t0 = [], -1, time.time()
    for ep in range(1, a.epochs + 1):
        model.train()
        agg, nb = {}, 0
        for it, b in enumerate(tl):
            if a.max_iters and it >= a.max_iters:
                break
            b = {k: (v.to(device, non_blocking=True) if torch.is_tensor(v) else v) for k, v in b.items()}
            with torch.autocast(device_type=device.type, dtype=torch.float16, enabled=device.type == "cuda"):
                out = model(b["image"])
            loss, logs = crit(out, b, ep)
            opt.zero_grad(set_to_none=True)
            scaler.scale(loss).backward()
            scaler.unscale_(opt)
            torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
            scaler.step(opt); scaler.update(); sched.step()
            nb += 1
            for k, v in logs.items():
                agg[k] = agg.get(k, 0) + v
        nb = max(nb, 1)
        rec = {"epoch": ep, **{k: v / nb for k, v in agg.items()}}
        if ep % a.val_every == 0 or ep == a.epochs:
            m = validate(model, vl, cfg["head"], device)
            rec.update({"val_" + k: v for k, v in m.items()})
            if m["ODS"] > best:
                best = m["ODS"]
                torch.save({"state_dict": {k: v.half() if v.is_floating_point() else v
                                           for k, v in model.state_dict().items()},
                            "variant": a.variant, "cfg": cfg, "encoder": a.encoder, "epoch": ep,
                            "val": m}, os.path.join(a.out, f"{run}.pt"))
            print(f"ep {ep:3d} | loss {rec['loss']:.4f} | val ODS {m['ODS']:.4f} F1 {m['F1@0.5']:.4f} "
                  f"ECE {m['ECE']:.4f} AUROC {m['Unc_AUROC_err']:.3f} | best {best:.4f} | "
                  f"{(time.time() - t0) / 60:.1f} min", flush=True)
        history.append(rec)
    os.makedirs("results/logs", exist_ok=True)
    with open(f"results/logs/{run}_history.json", "w") as f:
        json.dump(history, f, indent=1)
    print(f"done [{run}] best val ODS {best:.4f} in {(time.time() - t0) / 60:.1f} min")


if __name__ == "__main__":
    main()
