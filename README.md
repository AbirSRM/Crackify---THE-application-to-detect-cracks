# Crackify — web app for FuzzEvi-Crack

A small app that runs on its own. It needs only the exported ONNX model, with no PyTorch, no dataset and no training code.

## 1. Export the trained model (run once, from the main project folder, after training)
```
python export_onnx.py                 # uses checkpoints/full.pt
```
This fills `webapp/model/` (fuzzevi.onnx, about 58 MB, plus meta.json) and `webapp/static/samples/`.

## 2. Run the app (any machine with Python; a fresh, small environment is fine)
```
cd webapp
python -m venv .venv && .venv\Scripts\activate      # Linux/Mac: source .venv/bin/activate
pip install -r requirements.txt
python server.py
```
- On this PC: http://127.0.0.1:5000
- On a phone or tablet on the same Wi-Fi: the http://<PC-IP>:5000 address that server.py prints. If it won't load, allow Python through Windows Firewall when Windows asks.

The `webapp` folder is about 60 MB without `.venv`. That's everything you need to share or upload.
