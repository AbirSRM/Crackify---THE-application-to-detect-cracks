# Research Notes for the Paper (literature → gap → method → experiments)

Working title: **FuzzEvi-Crack: Fuzzy-Evidential Deep Learning for Uncertainty-Calibrated Crack Segmentation**

## 1. Literature review of the 13 reference papers

| # | Paper (venue, year) | Task / domain | Fuzzy + DL mechanism | Limitations (stated by the authors or observed) |
|---|---|---|---|---|
| 1 | F-YOLO (IEEE, 2026) | Traffic detection (VisDrone, BDD100K, UA-DETRAC) | Fuzzification + lightweight fuzzy inference in the neck/head, fuzzy attention, GPBlock on YOLOv6 | Gives no uncertainty for its outputs; cross-domain generalisation is left as future work |
| 2 | YOLO-FA (ESWA, 2024) | Vehicle detection (UA-DETRAC) | Type-1 fuzzy attention (T1FA) using fuzzy entropy | Fuzziness only re-weights features; the gains are largest in rain and at night, but calibration is never measured |
| 3 | F2CAU-Net (ASOC, 2025) | Medical segmentation (COVID-19, brain tumour, skin) | Fuzzy convolution + fuzzy attention, cascade | Fuzzy ops at every pixel add compute (stated); efficiency is future work |
| 4 | Fuzzy-YOLO rail (IET-IP, 2025) | Rail anomaly detection | Fuzzy multi-scale feature extraction + fuzzy adaptive-IoU NMS on YOLOv11 | Single frame only; synthetic interference tested; no confidence calibration |
| 5 | DFU-FuzzyLiteUNet (BSPC, 2025) | Diabetic foot ulcer segmentation | Fuzzy sigmoid activation + lite transformer | Fuzziness is only an activation shape; needs more representative data (stated) |
| 6 | IncSOD-Net (ASOC, 2026) | Class-incremental small-object detection (DIOR, DOTA) | Fuzzy monotone gate for the preservation weight | Horizontal boxes only; restricted protocols (stated) |
| 7 | CPIFCM (EAAI, 2026) | Infrared segmentation | Intuitionistic fuzzy C-means with a core-region prior | Not deep learning; hand-crafted, iterative clustering applied per image |
| 8 | Fuzzy adaptive loss, DISE airway (IJFS, 2026)* | Airway segmentation in endoscopy | Choquet fuzzy rules on image quality and area ratio → per-image loss weight | Weight is per image and built from hand-made rules; quality model needs improvement (stated) |
| 9 | FwTransCNN (InfSci, 2026) | Medical segmentation (Chest X-ray, CT lung, Kvasir-SEG, kidney, BraTS) | CNN–Transformer fusion + fuzzy membership guidance + wavelets | Heavy compute (stated); calls for uncertainty estimation and interpretability (stated) |
| 10 | GAN-SegFormer-YOLOv9 (Sci. Rep., 2026) | Pothole detection + severity | Mamdani fuzzy rules on measured diameter/depth | Fuzzy logic is a separate post-processing stage, not trained end to end; heavy pipeline |
| 11 | MFG-YOLO (ESWA, 2027) | Detection (BDD100K, VisDrone, DOTA, KITTI) | Multi-scale fuzzy graph with Student-t kernel, cross-scale graph attention | Future work asks for an **evidential/probabilistic output head**; graph overhead; domain shift (stated) |
| 12 | Edge-Cloud UAV (IEEE TCC, 2024) | UAV detection with task offloading | Fuzzy neural network decides edge vs cloud | Fuzzy logic sits outside the vision model; no per-pixel confidence |
| 13 | BFI (2025) | Clustering / unsupervised segmentation | Belief (evidence-theory) fuzzy and imprecise clustering, meta-clusters | Not deep; shows that **evidence theory** captures imprecision better than fuzzy memberships alone |

\*The uploaded file is named "8-2026-IJFS-DFU-FuzzyLiteUNet", but its content is the DISE airway fuzzy adaptive-loss paper. Check the citation before submitting.

## 2. Gap analysis → research opportunity
1. **G1. Fuzziness stops at the features.** Papers 1–5, 9 and 11 use fuzzy sets to *re-weight features*, but the outputs are still softmax/sigmoid scores, which are known to be over-confident (Guo et al., 2017). None of them reports calibration (ECE). MFG-YOLO names an evidential head as future work, and paper 13 shows evidence theory models imprecision well, but outside deep learning.
2. **G2. Labels are treated as crisp.** Only paper 8 models label ambiguity, and only as one weight per image from hand-made rules. Nobody models **pixel-level annotation fuzziness**, which matters most for *thin structures* where annotators disagree by 1–2 px.
3. **G3. Cost.** Papers 3, 9 and 11 list the compute cost of fuzzy operations as a limitation.
4. **G4. Robustness.** Papers 1 and 11 leave domain shift as future work; paper 4 tests only synthetic interference, and only for accuracy.
5. **G5. Uncertainty is not used for decisions.** Papers 10 and 12 make decisions with fuzzy rules *outside* the network. None of the 13 uses model uncertainty to refer hard cases to a human.

**Opportunity:** connect fuzzy feature learning to **evidential deep learning** so that fuzzy uncertainty reaches the output as a calibrated per-pixel uncertainty. Supervise that uncertainty with **fuzzy labels**, keep the fuzzy module light, and test it under corruptions. Crack segmentation fits this well: cracks are thin, boundaries are ambiguous, labels are noisy, and it matters for safety. None of the 13 papers covers it.

## 3. Method (equations for Section III)
**Backbone:** U-Net with an ImageNet ResNet-18 encoder (14.3 M params) and a 5-stage decoder.

**C1. LFMG (learnable fuzzy membership gate)** on each skip feature X ∈ R^{C×H×W}:
- z = (X − mean_HW)/std_HW
- μ_{c,k}(z) = exp(−(z − c_{c,k})² / 2σ²_{c,k}), k = 1..K (K = 3), with c and σ learnable
- m_k = μ_k / Σ_j μ_j
- r = Σ_k m_k w_{c,k} (Takagi-Sugeno consequent)
- H = −Σ_k m_k log m_k / log K (normalised fuzzy entropy)
- g_c = σ(MLP([GAP(r); GAP(H)])), g_s = σ(Conv7×7([mean_c r; mean_c H]))
- X' = X ⊙ (0.5 + g_c) ⊙ (0.5 + g_s)
- Adds about 0.14 M parameters (+1%).

**C2. Evidential head:** e = exp(clamp(f(X), −10, 10)) (exp evidence avoids the under-confidence softplus gives on the dominant background class), α = e + 1, S = Σ_k α_k, p̂_k = α_k/S, u = K/S.
Loss: L_EDL = Σ_k y_k(ψ(S) − ψ(α_k)) + λ_t KL(Dir(α̃) ‖ Dir(1)), where α̃ = y + (1 − y)α and λ_t = 0.2·min(1, t/10) (Sensoy et al., 2018).

**C3. Fuzzy boundary labels:** s(x) = d_in(x) − 0.5 for crack pixels and −(d_out(x) − 0.5) otherwise; μ(x) = sigmoid(s(x)/τ), with τ = 1 px. Ambiguity A(x) = 1 − |2μ(x) − 1|. Soft target y = [1 − μ, μ].

**C4. FEC loss:** L_FEC = ‖u − max(A, |p̂_crack − y_crisp|_sg)‖², where sg means stop-gradient.

**Total loss:** L = L_EDL(y_fuzzy) + L_Dice(p̂, y_crisp) + 0.5·L_FEC. Class imbalance is handled by the Dice term only. A positive-class weight in CE/NLL was dropped because it biases probabilities upward and hurts calibration.

**Inference decision rule:** a prediction goes to human review if the mean u over predicted crack pixels is > 0.35, or if more than 2% of pixels have u ≥ 0.5.

## 4. Experimental protocol (Section IV)
- **Data:** DeepCrack, 300 train / 237 test images at 544×384; 10% of train held out for validation (seed 0).
- **Training:** AdamW (lr 5e-4 decoder, 2.5e-4 encoder, wd 1e-4), OneCycle, 100 epochs, batch 8, random 384² crops, flips/rot90/scale/photometric augmentation, AMP. Best checkpoint chosen by validation ODS. Hardware: RTX 5060 Ti 16 GB, Ryzen 7, 32 GB RAM.
- **Ablation:** Baseline → +LFMG → EDL → LFMG+EDL → Full (adds fuzzy labels and FEC).
- **Metrics:** ODS, OIS, F1/IoU/P/R at 0.5; ECE (15 bins), Brier; uncertainty-error AUROC; pixel accuracy after rejecting the top 5% most uncertain pixels; params, FPS.
- **Robustness:** Gaussian noise, Gaussian blur, low light, JPEG, motion blur, each at 3 severities (in the style of Hendrycks & Dietterich, 2019).
- **Figures produced:** fuzzy-label illustration, corruption examples, reliability diagrams, robustness bars, training curves, qualitative grid (image / GT / baseline / ours / uncertainty / error).

## 5. Six-page IEEE paper outline
1. Abstract (~200 words)
2. I. Introduction: motivation, gaps G1–G5, 4 contributions
3. II. Related work: (a) fuzzy-DL detection and segmentation (the 13 papers); (b) uncertainty and evidential DL; (c) crack segmentation
4. III. Method: Fig. 1 architecture, C1–C4 equations, decision rule
5. IV. Experiments: setup, ablation table, robustness table, calibration figure, qualitative figure, efficiency
6. V. Discussion: when uncertainty flags errors; limitations (single dataset, strict pixel F1, no tolerance-based metric)
7. VI. Conclusion and future work
8. References (13 + about 6 below)

## 6. Extra references to add
- O. Ronneberger et al., "U-Net," MICCAI 2015.
- M. Sensoy, L. Kaplan, M. Kandemir, "Evidential deep learning to quantify classification uncertainty," NeurIPS 2018.
- Y. Liu et al., "DeepCrack: A deep hierarchical feature learning architecture for crack segmentation," Neurocomputing 338, 2019.
- C. Guo et al., "On calibration of modern neural networks," ICML 2017.
- D. Hendrycks, T. Dietterich, "Benchmarking neural network robustness to common corruptions and perturbations," ICLR 2019.
- K. He et al., "Deep residual learning for image recognition," CVPR 2016.
- A. Kendall, Y. Gal, "What uncertainties do we need in Bayesian deep learning for computer vision?" NeurIPS 2017.
