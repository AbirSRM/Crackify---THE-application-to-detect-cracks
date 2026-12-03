"""Evaluate trained checkpoints on the test split: clean + corrupted (robustness),
calibration, uncertainty quality, efficiency. Writes results/<run>/metrics.json.

    python evaluate.py --runs baseline lfmg edl lfmg_edl full
    python evaluate.py --runs full --no-corruptions
"""
import argparse
import json
import os
import time

import numpy as np
import torch
from torch.utils.data import DataLoader

from src.dataset import CrackDataset, CORRUPTIONS
from src.metrics import MetricAccumulator
from src.models import FuzzEviUNet, to_probs_uncertainty, count_params


def load_model(path, device):
    ck = torch.load(path, map_location="cpu", weights_only=False)
    cfg = ck["cfg"]
    m = FuzzEviUNet(ck.get("encoder", "resnet18"), False, cfg["fuzzy_gate"], cfg["head"])
    m.load_state_dict({k: v.float() if v.is_floating_point() else v for k, v in ck["state_dict"].items()})
    return m.to(device).eval(), cfg, ck


@torch.no_grad()
def run_eval(model, head, loader, device, save_dir=None, n_save=0):
    acc = MetricAccumulator()
    saved = 0
    for b in loader:
        x = b["image"].to(device)
        with torch.autocast(device_type=device.type, dtype=torch.float16, enabled=device.type == "cuda"):
            out = model(x)
        p, u, _ = to_probs_uncertainty(out.float(), head)
        ent = model.fuzzy_entropy_map(x.shape[-2:])
        for i in range(x.shape[0]):
            h, w = b["hw"][i].tolist()
            acc.update(p[i, :h, :w], u[i, :h, :w], b["mask"][i, :h, :w])
            if save_dir and saved < n_save:
                np.savez_compressed(
                    os.path.join(save_dir, f"{b['name'][i]}.npz"),
                    p=p[i, :h, :w].cpu().numpy().astype(np.float16),
                    u=u[i, :h, :w].cpu().numpy().astype(np.float16),
                    fe=(ent[i, 0, :h, :w].cpu().numpy().astype(np.float16) if ent is not None else np.zeros(1)))
                saved += 1
    return acc


@torch.no_grad()
def speed(model, device, size=(384, 544), n=50):
    x = torch.randn(1, 3, *size, device=device)
    for _ in range(10):
        model(x)
    if device.type == "cuda":
        torch.cuda.synchronize()
    t = time.time()
    for _ in range(n):
        model(x)
    if device.type == "cuda":
        torch.cuda.synchronize()
    return n / (time.time() - t)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", nargs="+", default=["baseline", "lfmg", "edl", "lfmg_edl", "full"])
    ap.add_argument("--data", default="data/DeepCrack")
    ap.add_argument("--ckpt-dir", default="checkpoints")
    ap.add_argument("--split", default="test")
    ap.add_argument("--no-corruptions", action="store_true")
    ap.add_argument("--severities", nargs="+", type=int, default=[1, 2, 3])
    ap.add_argument("--n-save", type=int, default=12, help="#test predictions saved for figures")
    ap.add_argument("--workers", type=int, default=2)
    ap.add_argument("--limit", type=int, default=0, help="debug: evaluate first N test images only")
    a = ap.parse_args()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    for run in a.runs:
        path = os.path.join(a.ckpt_dir, f"{run}.pt")
        if not os.path.exists(path):
            print(f"skip {run}: {path} not found"); continue
        model, cfg, ck = load_model(path, device)
        out_dir = os.path.join("results", run); pred_dir = os.path.join(out_dir, "preds")
        os.makedirs(pred_dir, exist_ok=True)
        print(f"== {run}  (best epoch {ck.get('epoch')})")

        idx = list(range(a.limit)) if a.limit else None
        ds = CrackDataset(a.data, a.split, "eval", indices=idx)
        acc = run_eval(model, cfg["head"], DataLoader(ds, 1, num_workers=a.workers), device, pred_dir, a.n_save)
        res = {"run": run, "cfg": cfg, "params_M": count_params(model),
               "fps": speed(model, device), "clean": acc.compute(), "reliability": acc.reliability(),
               "corrupted": {}}
        print("  clean:", {k: round(v, 4) for k, v in res["clean"].items()})

        if not a.no_corruptions:
            for c in CORRUPTIONS:
                for s in a.severities:
                    dsc = CrackDataset(a.data, a.split, "eval", indices=idx, corruption=c, severity=s)
                    m = run_eval(model, cfg["head"], DataLoader(dsc, 1, num_workers=a.workers), device).compute()
                    res["corrupted"][f"{c}_s{s}"] = m
                    print(f"  {c:15s} s{s}: ODS {m['ODS']:.4f} F1 {m['F1@0.5']:.4f} ECE {m['ECE']:.4f} "
                          f"AUROC {m['Unc_AUROC_err']:.3f}")
            keys = ["F1@0.5", "ODS", "IoU@0.5", "ECE", "Unc_AUROC_err"]
            res["corrupted_mean"] = {k: float(np.mean([v[k] for v in res["corrupted"].values()])) for k in keys}
            print("  corrupted mean:", {k: round(v, 4) for k, v in res["corrupted_mean"].items()})
        with open(os.path.join(out_dir, "metrics.json"), "w") as f:
            json.dump(res, f, indent=1)


if __name__ == "__main__":
    main()
