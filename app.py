"""Interactive demo (Gradio): upload a crack image -> segmentation, evidential uncertainty,
fuzzy feature-entropy map and an uncertainty-aware inspection report.

    python app.py                      # opens http://127.0.0.1:7860
    python app.py --ckpt checkpoints/baseline.pt
"""
import argparse
import glob
import os

import gradio as gr
import numpy as np
import torch

from evaluate import load_model
from infer import predict, crack_report, colorize, overlay

ap = argparse.ArgumentParser()
ap.add_argument("--ckpt", default="checkpoints/full.pt")
ap.add_argument("--share", action="store_true")
args = ap.parse_args()

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
model, cfg, ck = load_model(args.ckpt, device)
print(f"loaded {args.ckpt} ({ck.get('variant')}) on {device}")


def run(img, thr, review_unc):
    if img is None:
        return None, None, None, None, {}
    p, u, fe = predict(model, cfg["head"], img, device)
    rep = crack_report(p, u, thr, review_unc)
    rep["model"] = ck.get("variant")
    rep["decision"] = ("Refer to human inspector (model is uncertain)" if rep["needs_human_review"]
                       else ("Crack detected - auto-accept" if rep["crack_area_pct"] > 0 else "No crack"))
    fe_vis = colorize(fe / (fe.max() + 1e-6), 2) if fe.any() else None
    return overlay(img, p, thr), colorize(p, 1), colorize(u), fe_vis, rep


examples = sorted(glob.glob("data/DeepCrack/test_img/*"))[:6]
with gr.Blocks(title="FuzzEvi-Crack") as demo:
    gr.Markdown("## FuzzEvi-Crack: Fuzzy-Evidential, uncertainty-calibrated crack segmentation\n"
                "Upload a concrete/pavement image. The model returns the crack mask, a per-pixel "
                "**evidential uncertainty** (Dirichlet vacuity) and the **fuzzy feature-entropy** "
                "from the learnable fuzzy membership gates.")
    with gr.Row():
        inp = gr.Image(type="numpy", label="Input image")
        with gr.Column():
            thr = gr.Slider(0.05, 0.95, 0.5, step=0.05, label="Crack threshold")
            rv = gr.Slider(0.05, 0.9, 0.35, step=0.05, label="Review threshold (mean uncertainty)")
            btn = gr.Button("Segment", variant="primary")
            rep = gr.JSON(label="Inspection report")
    with gr.Row():
        o1 = gr.Image(label="Overlay")
        o2 = gr.Image(label="Crack probability")
        o3 = gr.Image(label="Evidential uncertainty")
        o4 = gr.Image(label="Fuzzy feature entropy (LFMG)")
    btn.click(run, [inp, thr, rv], [o1, o2, o3, o4, rep])
    if examples:
        gr.Examples(examples, inp)

if __name__ == "__main__":
    demo.launch(share=args.share)
