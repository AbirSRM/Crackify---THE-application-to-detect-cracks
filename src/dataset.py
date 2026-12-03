"""Crack segmentation dataset + fuzzy boundary soft labels + image corruptions.

Expected layout (DeepCrack style, created by scripts/download_deepcrack.py):
    data/DeepCrack/train_img/*.jpg   data/DeepCrack/train_lab/*.png
    data/DeepCrack/test_img/*.jpg    data/DeepCrack/test_lab/*.png
Any dataset with the same <split>_img / <split>_lab layout works (e.g. CRACK500, CFD).
"""
import os
import glob
import random

import cv2
import numpy as np
import torch
from torch.utils.data import Dataset

IMG_EXTS = (".jpg", ".jpeg", ".png", ".bmp", ".tif")
MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)
STD = np.array([0.229, 0.224, 0.225], dtype=np.float32)


# --------------------------------------------------------------------------------------
# Fuzzy boundary soft labels (contribution 3)
# --------------------------------------------------------------------------------------
def fuzzy_membership(mask: np.ndarray, tau: float = 1.0) -> np.ndarray:
    """Convert a crisp binary mask into a fuzzy crack-membership map.

    mu(x) = sigmoid( s(x) / tau ),  s(x) = signed distance to the crack boundary
    (positive inside crack, negative outside, +-0.5 px offset so boundary pixels sit
    near 0.62 / 0.38). Far-away pixels are crisp (mu -> 0 or 1); boundary pixels of thin
    cracks, where annotators disagree, get intermediate memberships.
    """
    m = (mask > 0).astype(np.uint8)
    if m.max() == 0:
        return np.zeros_like(m, dtype=np.float32)
    if m.min() == 1:
        return np.ones_like(m, dtype=np.float32)
    d_in = cv2.distanceTransform(m, cv2.DIST_L2, 3)          # inside: dist to background
    d_out = cv2.distanceTransform(1 - m, cv2.DIST_L2, 3)     # outside: dist to crack
    signed = np.where(m > 0, d_in - 0.5, -(d_out - 0.5)).astype(np.float32)
    return (1.0 / (1.0 + np.exp(np.clip(-signed / tau, -50, 50)))).astype(np.float32)


def label_ambiguity(mu: np.ndarray) -> np.ndarray:
    """Fuzzy ambiguity A = 1 - |2mu - 1|  (1 = maximally ambiguous, 0 = crisp)."""
    return 1.0 - np.abs(2.0 * mu - 1.0)


# --------------------------------------------------------------------------------------
# Corruptions for robustness evaluation (domain-shift proxy)
# --------------------------------------------------------------------------------------
CORRUPTIONS = ["gaussian_noise", "gaussian_blur", "low_light", "jpeg", "motion_blur"]


def corrupt(img: np.ndarray, kind: str, severity: int = 2, seed: int = 0) -> np.ndarray:
    """img: uint8 RGB HxWx3. severity in {1,2,3}."""
    rng = np.random.RandomState(seed)
    s = severity - 1
    if kind == "gaussian_noise":
        sigma = [0.04, 0.08, 0.12][s] * 255
        out = img.astype(np.float32) + rng.randn(*img.shape) * sigma
    elif kind == "gaussian_blur":
        k = [3, 5, 9][s]
        out = cv2.GaussianBlur(img, (k, k), 0)
    elif kind == "low_light":
        gamma, gain = [(1.5, 0.8), (2.0, 0.6), (2.5, 0.45)][s]
        out = 255.0 * gain * (img.astype(np.float32) / 255.0) ** gamma
    elif kind == "jpeg":
        q = [30, 15, 8][s]
        ok, enc = cv2.imencode(".jpg", img[..., ::-1], [cv2.IMWRITE_JPEG_QUALITY, q])
        out = cv2.imdecode(enc, cv2.IMREAD_COLOR)[..., ::-1]
    elif kind == "motion_blur":
        k = [5, 9, 15][s]
        kernel = np.zeros((k, k), np.float32)
        kernel[k // 2, :] = 1.0 / k
        out = cv2.filter2D(img, -1, kernel)
    else:
        raise ValueError(kind)
    return np.clip(out, 0, 255).astype(np.uint8)


# --------------------------------------------------------------------------------------
def _pair_files(root, split):
    img_dir, lab_dir = os.path.join(root, f"{split}_img"), os.path.join(root, f"{split}_lab")
    imgs = sorted(p for p in glob.glob(os.path.join(img_dir, "*")) if p.lower().endswith(IMG_EXTS))
    labs = {os.path.splitext(os.path.basename(p))[0]: p for p in glob.glob(os.path.join(lab_dir, "*"))}
    pairs = []
    for p in imgs:
        stem = os.path.splitext(os.path.basename(p))[0]
        if stem in labs:
            pairs.append((p, labs[stem]))
    if not pairs:
        raise FileNotFoundError(f"No image/label pairs in {img_dir} / {lab_dir}. "
                                f"Run: python scripts/download_deepcrack.py")
    return pairs


def read_rgb(path):
    img = cv2.imread(path, cv2.IMREAD_COLOR)
    return cv2.cvtColor(img, cv2.COLOR_BGR2RGB)


def read_mask(path):
    m = cv2.imread(path, cv2.IMREAD_GRAYSCALE)
    return (m > 127).astype(np.uint8)


def to_tensor(img):
    x = (img.astype(np.float32) / 255.0 - MEAN) / STD
    return torch.from_numpy(x.transpose(2, 0, 1).copy())


def pad_to_multiple(img, mult=32, value=0):
    h, w = img.shape[:2]
    ph, pw = (mult - h % mult) % mult, (mult - w % mult) % mult
    if ph == 0 and pw == 0:
        return img, (h, w)
    pad = ((0, ph), (0, pw)) + (((0, 0),) if img.ndim == 3 else ())
    return np.pad(img, pad, mode="reflect" if value is None else "constant"), (h, w)


class CrackDataset(Dataset):
    """
    mode='train': random crop + flips/rot90 + photometric jitter
    mode='eval' : full image, padded to multiple of 32; optional corruption
    Returns dict(image, mask, mu, amb, name, hw)
    """

    def __init__(self, root, split="train", mode="train", crop=384, tau=1.0,
                 indices=None, corruption=None, severity=2):
        self.pairs = _pair_files(root, split)
        if indices is not None:
            self.pairs = [self.pairs[i] for i in indices]
        self.mode, self.crop, self.tau = mode, crop, tau
        self.corruption, self.severity = corruption, severity

    def __len__(self):
        return len(self.pairs)

    def _augment(self, img, m):
        h, w = m.shape
        c = self.crop
        if h < c or w < c:  # upscale small images
            s = c / min(h, w)
            img = cv2.resize(img, (int(w * s + 1), int(h * s + 1)), interpolation=cv2.INTER_LINEAR)
            m = cv2.resize(m, (img.shape[1], img.shape[0]), interpolation=cv2.INTER_NEAREST)
            h, w = m.shape
        # random scale
        if random.random() < 0.5:
            s = random.uniform(0.8, 1.25)
            nh, nw = max(c, int(h * s)), max(c, int(w * s))
            img = cv2.resize(img, (nw, nh), interpolation=cv2.INTER_LINEAR)
            m = cv2.resize(m, (nw, nh), interpolation=cv2.INTER_NEAREST)
            h, w = m.shape
        y, x = random.randint(0, h - c), random.randint(0, w - c)
        img, m = img[y:y + c, x:x + c], m[y:y + c, x:x + c]
        if random.random() < 0.5:
            img, m = img[:, ::-1], m[:, ::-1]
        if random.random() < 0.5:
            img, m = img[::-1], m[::-1]
        k = random.randint(0, 3)
        img, m = np.rot90(img, k), np.rot90(m, k)
        # photometric jitter
        img = img.astype(np.float32)
        img = img * random.uniform(0.75, 1.25) + random.uniform(-25, 25)
        if random.random() < 0.2:
            img = img + np.random.randn(*img.shape) * random.uniform(0, 8)
        img = np.clip(img, 0, 255).astype(np.uint8)
        return np.ascontiguousarray(img), np.ascontiguousarray(m)

    def __getitem__(self, i):
        ip, lp = self.pairs[i]
        img, m = read_rgb(ip), read_mask(lp)
        if m.shape != img.shape[:2]:
            m = cv2.resize(m, (img.shape[1], img.shape[0]), interpolation=cv2.INTER_NEAREST)
        hw = m.shape
        if self.mode == "train":
            img, m = self._augment(img, m)
        else:
            if self.corruption:
                img = corrupt(img, self.corruption, self.severity, seed=i)
            img, _ = pad_to_multiple(img, 32, value=None)
            m, _ = pad_to_multiple(m, 32, value=0)
        mu = fuzzy_membership(m, self.tau)
        return {
            "image": to_tensor(img),
            "mask": torch.from_numpy(m.astype(np.int64)),
            "mu": torch.from_numpy(mu),
            "amb": torch.from_numpy(label_ambiguity(mu).astype(np.float32)),
            "name": os.path.splitext(os.path.basename(ip))[0],
            "hw": torch.tensor(hw),
        }


def train_val_indices(n, val_frac=0.1, seed=0):
    idx = list(range(n))
    random.Random(seed).shuffle(idx)
    nv = max(1, int(round(n * val_frac)))
    return sorted(idx[nv:]), sorted(idx[:nv])
