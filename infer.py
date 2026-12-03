"""Run a trained model on any image(s) and save overlay + uncertainty visualisations.

    python infer.py --ckpt checkpoints/full.pt --input path/to/img_or_folder --out results/infer
"""
import argparse
import glob
import os

import cv2
import numpy as np
import torch

from src.dataset import to_tensor, pad_to_multiple, read_rgb
from src.models import to_probs_uncertainty
from evaluate import load_model


@torch.no_grad()
def predict(model, head, img, device, max_side=1024):
    """img: uint8 RGB. Returns p_crack, uncertainty, fuzzy-entropy map (HxW float32)."""
    h0, w0 = img.shape[:2]
    s = min(1.0, max_side / max(h0, w0))
    if s < 1:
        img = cv2.resize(img, (int(w0 * s), int(h0 * s)), interpolation=cv2.INTER_AREA)
    padded, (h, w) = pad_to_multiple(img, 32, value=None)
    x = to_tensor(padded).unsqueeze(0).to(device)
    out = model(x)
    p, u, _ = to_probs_uncertainty(out.float(), head)
    fe = model.fuzzy_entropy_map(x.shape[-2:])
    p, u = p[0, :h, :w].cpu().numpy(), u[0, :h, :w].cpu().numpy()
    fe = fe[0, 0, :h, :w].cpu().numpy() if fe is not None else np.zeros_like(p)
    if s < 1:
        p, u, fe = [cv2.resize(a, (w0, h0)) for a in (p, u, fe)]
    return p.astype(np.float32), u.astype(np.float32), fe.astype(np.float32)


def crack_report(p, u, thr=0.5, review_unc=0.35):
    """Uncertainty-aware decision support: crack stats + 'needs human review' flag."""
    mask = (p >= thr).astype(np.uint8)
    area = float(mask.mean() * 100)
    width = 0.0
    if mask.any():
        dist = cv2.distanceTransform(mask, cv2.DIST_L2, 3)
        width = float(2 * dist.max())
    mean_u = float(u[mask > 0].mean()) if mask.any() else float(u.mean())
    flagged = bool(mean_u > review_unc or (area > 0 and (u >= 0.5).mean() > 0.02))
    return {"crack_area_pct": round(area, 3), "max_width_px": round(width, 1),
            "mean_uncertainty_on_crack": round(mean_u, 4),
            "high_uncertainty_area_pct": round(float((u >= 0.5).mean() * 100), 3),
            "needs_human_review": flagged}


def colorize(a, cmap=cv2.COLORMAP_MAGMA):
    return cv2.applyColorMap((np.clip(a, 0, 1) * 255).astype(np.uint8), cmap)[..., ::-1]


def overlay(img, p, thr=0.5):
    o = img.copy()
    m = p >= thr
    o[m] = (0.4 * o[m] + 0.6 * np.array([255, 40, 40])).astype(np.uint8)
    return o


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", default="checkpoints/full.pt")
    ap.add_argument("--input", required=True)
    ap.add_argument("--out", default="results/infer")
    a = ap.parse_args()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model, cfg, _ = load_model(a.ckpt, device)
    files = sorted(glob.glob(os.path.join(a.input, "*"))) if os.path.isdir(a.input) else [a.input]
    os.makedirs(a.out, exist_ok=True)
    for f in files:
        img = read_rgb(f)
        p, u, fe = predict(model, cfg["head"], img, device)
        row = np.concatenate([overlay(img, p), colorize(p, cv2.COLORMAP_BONE), colorize(u)], 1)
        name = os.path.splitext(os.path.basename(f))[0]
        cv2.imwrite(os.path.join(a.out, f"{name}_viz.png"), row[..., ::-1])
        print(name, crack_report(p, u))


if __name__ == "__main__":
    main()
