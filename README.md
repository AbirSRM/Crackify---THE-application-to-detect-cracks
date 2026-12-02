# Crackify: detect cracks and know when to trust the result

Crackify finds cracks in photos of concrete, pavement and masonry, highlights every crack pixel, and reports **how sure it is** about each one. When it isn't sure, it says so and recommends a human inspector instead of guessing confidently.

It runs on **FuzzEvi-UNet**, a deep segmentation network that combines fuzzy logic with evidential deep learning. It was built as a Deep Learning course project at SRM University AP.

![Crackify web app](assets/screenshot.png)

---

## What it does
- **Segments cracks** pixel by pixel in any photo.
- **Gives an uncertainty map**: a per-pixel uncertainty from a single forward pass, with no ensembles and no Monte-Carlo dropout.
- **Makes a decision**: *Crack confirmed*, *Send to an inspector* or *No crack found*.
- **Rates severity** (Hairline, Moderate, Wide, Severe) from the measured crack width and length, with plain-language advice. If you enter the photo's real width, sizes are shown in mm and cm.
- **Runs anywhere**: a responsive web app for PC, tablet and phone, using a 58 MB ONNX model and no PyTorch.

## Why it's different
Earlier fuzzy deep-learning detectors and segmenters use fuzzy logic only *inside* the network, and still output over-confident hard predictions. FuzzEvi-UNet carries fuzziness through to the output:

| Component | What it does |
|---|---|
| **LFMG**, the learnable fuzzy membership gate | Gaussian membership functions with learnable parameters plus fuzzy entropy re-weight each skip connection and suppress ambiguous features. They add only about 1% more parameters. |
| **Evidential (Dirichlet) head** | Outputs evidence per class. Crack probability is α/S and uncertainty is K/S. |
| **Fuzzy boundary labels** | Crisp masks are softened at crack edges, using distance to the edge, to model annotator disagreement. |
| **FEC loss**, fuzzy-evidential consistency | Trains the uncertainty to be high where labels are fuzzy or predictions are wrong. |

## Results (DeepCrack test set)
<!-- Paste your numbers from results/paper/table_ablation.csv -->
| Model | ODS ↑ | F1 ↑ | IoU ↑ | ECE ↓ | Uncertainty AUROC ↑ |
|---|---|---|---|---|---|
| U-Net baseline | | | | | |
| + LFMG | | | | | |
| Evidential head | | | | | |
| LFMG + Evidential | | | | | |
| **FuzzEvi-UNet (full)** | | | | | |

Robustness is evaluated under noise, blur, low light, JPEG compression and motion blur, at 3 severity levels each. Figures are in `results/paper/`.

---

## Quick start: run the app
```bash
cd webapp
pip install -r requirements.txt
python server.py
```
Open http://127.0.0.1:5000, or use the network address it prints to open it on your phone over the same Wi-Fi.

### With Docker
```bash
cd webapp
docker build -t crackify .
docker run -d -p 5000:5000 --name crackify crackify
```

## Reproduce the research
Requires Python 3.10+ and an NVIDIA GPU. It was trained on an RTX 5060 Ti; all 5 models take about 30 minutes.
```bash
python -m venv .venv
.venv\Scripts\activate            # Linux/Mac: source .venv/bin/activate
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu128
pip install -r requirements.txt

python scripts/download_deepcrack.py    # dataset (~65 MB)
run_all.bat                             # Linux/Mac: bash run_all.sh  (trains 5 ablation models, evaluates, makes figures)
python export_onnx.py                   # exports the model for the web app
```

## Project structure
```
src/            model (LFMG, FuzzEvi-UNet), losses (EDL, FEC), dataset + fuzzy labels, metrics
train.py        train one variant          evaluate.py   test + robustness + calibration
make_figures.py paper tables & figures     export_onnx.py  model -> webapp/model/fuzzevi.onnx
webapp/         Crackify app (Flask + ONNX Runtime + responsive UI + Dockerfile)
checkpoints/    trained models             results/      metrics, logs, figures
docs/           research notes
```

## Dataset
[DeepCrack](https://github.com/yhlleo/DeepCrack) (Liu et al., *Neurocomputing*, 2019) has 300 training and 237 test images with pixel-level crack labels.

## Limitations
- It was trained on one dataset, DeepCrack; performance on very different surfaces may vary.
- Severity is an estimate from a single photo. It is **not** a structural assessment, so consult an engineer for safety decisions.
- Real-world sizes require the user to enter the photo's width.

## Author
Abir, SRM University AP.
