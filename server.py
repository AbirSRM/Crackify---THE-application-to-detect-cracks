"""Crackify web app (FuzzEvi-UNet crack segmentation). Needs only: flask, onnxruntime, numpy, pillow (no PyTorch).

    python server.py            -> http://127.0.0.1:5000  (and http://<your-PC-IP>:5000 on phone/tablet, same Wi-Fi)
"""
import base64
import io
import json
import os
import socket

import numpy as np
import onnxruntime as ort
from flask import Flask, jsonify, request, send_from_directory
from PIL import Image, ImageOps

HERE = os.path.dirname(os.path.abspath(__file__))
MODEL = os.path.join(HERE, "model", "fuzzevi.onnx")
META = os.path.join(HERE, "model", "meta.json")
MEAN = np.array([0.485, 0.456, 0.406], np.float32)
STD = np.array([0.229, 0.224, 0.225], np.float32)
MAX_SIDE = 1024

providers = [p for p in ("CUDAExecutionProvider", "CPUExecutionProvider") if p in ort.get_available_providers()]
sess = ort.InferenceSession(MODEL, providers=providers)
meta = json.load(open(META)) if os.path.exists(META) else {}
app = Flask(__name__, static_folder="static", static_url_path="/static")
app.config["MAX_CONTENT_LENGTH"] = 25 * 1024 * 1024


def predict(img: Image.Image):
    img = ImageOps.exif_transpose(img).convert("RGB")
    s = min(1.0, MAX_SIDE / max(img.size))
    if s < 1:
        img = img.resize((round(img.width * s), round(img.height * s)), Image.BILINEAR)
    a = np.asarray(img, dtype=np.float32) / 255.0
    h, w = a.shape[:2]
    ph, pw = (32 - h % 32) % 32, (32 - w % 32) % 32
    a = np.pad(a, ((0, ph), (0, pw), (0, 0)), mode="reflect")
    x = ((a - MEAN) / STD).transpose(2, 0, 1)[None].astype(np.float32)
    p, u, fe = (o[0, :h, :w] for o in sess.run(None, {"image": x}))
    return img, p, u, fe


def png_b64(arr01=None, img=None):
    if img is None:
        img = Image.fromarray((np.clip(arr01, 0, 1) * 255).astype(np.uint8), "L")
    buf = io.BytesIO()
    img.save(buf, "PNG" if arr01 is not None else "JPEG", quality=90)
    mime = "png" if arr01 is not None else "jpeg"
    return f"data:image/{mime};base64," + base64.b64encode(buf.getvalue()).decode()


@app.get("/")
def index():
    return send_from_directory(os.path.join(HERE, "static"), "index.html")


@app.get("/api/info")
def info():
    samples = sorted(os.listdir(os.path.join(HERE, "static", "samples"))) \
        if os.path.isdir(os.path.join(HERE, "static", "samples")) else []
    return jsonify(meta=meta, samples=[f"/static/samples/{s}" for s in samples], providers=providers)


@app.post("/api/predict")
def api_predict():
    f = request.files.get("image")
    if f is None:
        return jsonify(error="No image received. Choose a JPG or PNG file."), 400
    try:
        img = Image.open(f.stream)
    except Exception:
        return jsonify(error="That file isn't an image this app can read. Use JPG or PNG."), 400
    img, p, u, fe = predict(img)
    fe = fe / (fe.max() + 1e-6) if fe.max() > 0 else fe
    return jsonify(width=img.width, height=img.height, image=png_b64(img=img),
                   prob=png_b64(p), uncertainty=png_b64(u), entropy=png_b64(fe),
                   has_entropy=bool(fe.max() > 0))


def lan_ip():
    try:
        s = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        s.connect(("8.8.8.8", 80))
        ip = s.getsockname()[0]
        s.close()
        return ip
    except OSError:
        return "127.0.0.1"


if __name__ == "__main__":
    port = int(os.environ.get("PORT", 5000))
    print("Crackify is running")
    print(f"model: {meta.get('variant', '?')} | providers: {providers}")
    print(f"open on this PC:            http://127.0.0.1:{port}")
    print(f"open on phone/tablet (Wi-Fi): http://{lan_ip()}:{port}")
    app.run(host="0.0.0.0", port=port, threaded=True)
