"""Export a trained checkpoint to a small, self-contained ONNX model for the web app.

    python export_onnx.py                          # uses checkpoints/full.pt
    python export_onnx.py --ckpt checkpoints/lfmg_edl.pt

Writes:
    webapp/model/fuzzevi.onnx      (fp32, ~57 MB, runs with onnxruntime, no PyTorch needed)
    webapp/model/meta.json         (variant, training metrics)
    webapp/static/samples/*.jpg    (a few test images to try in the UI)
"""
import argparse
import glob
import json
import os
import shutil

import torch
import torch.nn as nn

from evaluate import load_model
from src.models import to_probs_uncertainty


class ExportWrapper(nn.Module):
    """Image (1,3,H,W) normalised -> crack probability, uncertainty, fuzzy entropy (1,H,W) each."""

    def __init__(self, model, head):
        super().__init__()
        self.model, self.head = model, head

    def forward(self, x):
        out = self.model(x)
        p, u, _ = to_probs_uncertainty(out.float(), self.head)
        fe = self.model.fuzzy_entropy_map(x.shape[-2:])
        fe = fe[:, 0] if fe is not None else torch.zeros_like(p)
        return p, u, fe


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", default="checkpoints/full.pt")
    ap.add_argument("--out", default="webapp/model")
    ap.add_argument("--data", default="data/DeepCrack")
    a = ap.parse_args()

    model, cfg, ck = load_model(a.ckpt, torch.device("cpu"))
    wrap = ExportWrapper(model, cfg["head"]).eval()
    os.makedirs(a.out, exist_ok=True)
    path = os.path.join(a.out, "fuzzevi.onnx")
    x = torch.randn(1, 3, 384, 544)
    kwargs = dict(input_names=["image"], output_names=["prob", "uncertainty", "fuzzy_entropy"],
                  dynamic_axes={"image": {2: "h", 3: "w"}, "prob": {1: "h", 2: "w"},
                                "uncertainty": {1: "h", 2: "w"}, "fuzzy_entropy": {1: "h", 2: "w"}},
                  opset_version=17)
    with torch.no_grad():
        try:
            torch.onnx.export(wrap, (x,), path, dynamo=False, **kwargs)
        except TypeError:  # older torch without the `dynamo` argument
            torch.onnx.export(wrap, (x,), path, **kwargs)

    # sanity check against PyTorch
    try:
        import numpy as np
        import onnxruntime as ort
        sess = ort.InferenceSession(path, providers=["CPUExecutionProvider"])
        xt = torch.randn(1, 3, 320, 480)
        with torch.no_grad():
            ref = [t.numpy() for t in wrap(xt)]
        got = sess.run(None, {"image": xt.numpy()})
        print("max |onnx - torch|:", [float(np.abs(r - g).max()) for r, g in zip(ref, got)])
    except ImportError:
        print("(install onnxruntime to verify the export)")

    meta = {"variant": ck.get("variant"), "cfg": cfg, "encoder": ck.get("encoder"),
            "epoch": ck.get("epoch"),
            "val": {k: round(v, 4) for k, v in ck.get("val", {}).items()}}
    mp = os.path.join("results", ck.get("variant", ""), "metrics.json")
    if os.path.exists(mp):
        meta["test"] = {k: round(v, 4) for k, v in json.load(open(mp))["clean"].items()}
    json.dump(meta, open(os.path.join(a.out, "meta.json"), "w"), indent=1)

    sdir = os.path.join(os.path.dirname(a.out), "static", "samples")
    os.makedirs(sdir, exist_ok=True)
    for p in sorted(glob.glob(os.path.join(a.data, "test_img", "*")))[:6:1]:
        shutil.copy(p, sdir)
    print(f"exported {path} ({os.path.getsize(path) / 1e6:.1f} MB) + meta.json + samples")


if __name__ == "__main__":
    main()
