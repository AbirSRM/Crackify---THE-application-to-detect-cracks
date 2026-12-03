"""Paper assets from results/*: ablation tables (CSV + LaTeX) and figures (PNG + PDF).

    python make_figures.py
Outputs go to results/paper/.
"""
import glob
import json
import os

import cv2
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from src.config import VARIANTS, DESCRIPTIONS
from src.dataset import fuzzy_membership, label_ambiguity, read_mask, read_rgb, corrupt, CORRUPTIONS

OUT = "results/paper"
DATA = "data/DeepCrack"
ORDER = list(VARIANTS)
# Fixed categorical order (one hue per variant, never re-assigned)
COLORS = dict(zip(ORDER, ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac"]))
LABELS = {"baseline": "Baseline", "lfmg": "+LFMG", "edl": "EDL", "lfmg_edl": "LFMG+EDL",
          "full": "FuzzEvi (full)"}

plt.rcParams.update({"font.family": "serif", "font.size": 8, "axes.spines.top": False,
                     "axes.spines.right": False, "axes.grid": True, "grid.color": "#e6e6e6",
                     "grid.linewidth": 0.6, "axes.edgecolor": "#888", "savefig.dpi": 300})


def save(fig, name):
    fig.savefig(os.path.join(OUT, name + ".png"), bbox_inches="tight")
    fig.savefig(os.path.join(OUT, name + ".pdf"), bbox_inches="tight")
    plt.close(fig)


def load_results():
    R = {}
    for r in ORDER + [os.path.basename(os.path.dirname(p)) for p in glob.glob("results/*/metrics.json")]:
        p = f"results/{r}/metrics.json"
        if r not in R and os.path.exists(p):
            R[r] = json.load(open(p))
    return R


def tables(R):
    cols = [("ODS", "ODS"), ("OIS", "OIS"), ("F1@0.5", "F1"), ("IoU@0.5", "IoU"),
            ("ECE", "ECE$\\downarrow$"), ("Brier", "Brier$\\downarrow$"), ("Unc_AUROC_err", "U-AUROC")]
    runs = [r for r in ORDER if r in R] + [r for r in R if r not in ORDER]
    with open(os.path.join(OUT, "table_ablation.csv"), "w") as f:
        f.write("run,description,params_M,fps," + ",".join(c for c, _ in cols) +
                ",corr_F1,corr_ODS,corr_ECE,corr_AUROC\n")
        for r in runs:
            c, cm = R[r]["clean"], R[r].get("corrupted_mean", {})
            f.write(f"{r},{DESCRIPTIONS.get(r, r)},{R[r]['params_M']:.2f},{R[r]['fps']:.1f}," +
                    ",".join(f"{c[k]:.4f}" for k, _ in cols) + "," +
                    ",".join(f"{cm.get(k, float('nan')):.4f}" for k in ["F1@0.5", "ODS", "ECE", "Unc_AUROC_err"]) + "\n")

    def best(key, lower=False):
        vals = {r: R[r]["clean"][key] for r in runs}
        return (min if lower else max)(vals, key=vals.get)

    lines = ["\\begin{table}[t]\\centering\\caption{Ablation on DeepCrack test set (clean).}",
             "\\label{tab:ablation}\\resizebox{\\columnwidth}{!}{%",
             "\\begin{tabular}{l" + "c" * (len(cols) + 1) + "}\\toprule",
             "Model & Params(M) & " + " & ".join(n for _, n in cols) + "\\\\\\midrule"]
    bests = {k: best(k, lower=k in ("ECE", "Brier")) for k, _ in cols}
    for r in runs:
        cells = []
        for k, _ in cols:
            v = f"{R[r]['clean'][k]:.4f}"
            cells.append(f"\\textbf{{{v}}}" if bests[k] == r else v)
        lines.append(f"{LABELS.get(r, r)} & {R[r]['params_M']:.2f} & " + " & ".join(cells) + "\\\\")
    lines += ["\\bottomrule\\end{tabular}}\\end{table}"]
    open(os.path.join(OUT, "table_ablation.tex"), "w").write("\n".join(lines))

    # robustness table
    if all("corrupted" in R[r] and R[r]["corrupted"] for r in runs):
        lines = ["\\begin{table}[t]\\centering\\caption{Robustness: F1@0.5 / ECE averaged over severities 1--3.}",
                 "\\label{tab:robust}\\resizebox{\\columnwidth}{!}{%",
                 "\\begin{tabular}{l" + "c" * (len(CORRUPTIONS) + 1) + "}\\toprule",
                 "Model & Clean & " + " & ".join(c.replace("_", " ") for c in CORRUPTIONS) + "\\\\\\midrule"]
        for r in runs:
            cells = [f"{R[r]['clean']['F1@0.5']:.3f}/{R[r]['clean']['ECE']:.3f}"]
            for c in CORRUPTIONS:
                vs = [v for k, v in R[r]["corrupted"].items() if k.startswith(c)]
                cells.append(f"{np.mean([v['F1@0.5'] for v in vs]):.3f}/{np.mean([v['ECE'] for v in vs]):.3f}")
            lines.append(f"{LABELS.get(r, r)} & " + " & ".join(cells) + "\\\\")
        lines += ["\\bottomrule\\end{tabular}}\\end{table}"]
        open(os.path.join(OUT, "table_robustness.tex"), "w").write("\n".join(lines))


def fig_reliability(R):
    runs = [r for r in ORDER if r in R]
    fig, axes = plt.subplots(1, len(runs), figsize=(1.5 * len(runs) + 0.4, 1.9), sharey=True)
    axes = np.atleast_1d(axes)
    for ax, r in zip(axes, runs):
        rel = R[r]["reliability"]
        ax.plot([0.5, 1], [0.5, 1], ls="--", lw=1, color="#999")
        ax.bar(rel["bin_center"], rel["acc"], width=1 / 15 - 0.004, color=COLORS[r], alpha=0.9)
        ax.set_title(f"{LABELS[r]}\nECE={R[r]['clean']['ECE']:.4f}", fontsize=7)
        ax.set_xlim(0.5, 1); ax.set_ylim(0.5, 1); ax.set_xlabel("Confidence")
    axes[0].set_ylabel("Accuracy")
    save(fig, "fig_reliability")


def fig_robustness(R):
    runs = [r for r in ORDER if r in R and R[r].get("corrupted")]
    if not runs:
        return
    fig, axes = plt.subplots(1, 2, figsize=(7.0, 2.2))
    x = np.arange(len(CORRUPTIONS) + 1)
    w = 0.8 / len(runs)
    for metric, ax, ttl in [("F1@0.5", axes[0], "F1 @ 0.5 (higher is better)"),
                            ("ECE", axes[1], "ECE (lower is better)")]:
        for i, r in enumerate(runs):
            vals = [R[r]["clean"][metric]] + [
                np.mean([v[metric] for k, v in R[r]["corrupted"].items() if k.startswith(c)]) for c in CORRUPTIONS]
            ax.bar(x + (i - (len(runs) - 1) / 2) * w, vals, w * 0.9, color=COLORS[r], label=LABELS[r])
        ax.set_xticks(x); ax.set_xticklabels(["clean", "noise", "blur", "low-light", "JPEG", "motion"], fontsize=6.5)
        ax.grid(axis="x", visible=False)
        ax.set_title(ttl, fontsize=8)
    axes[0].legend(fontsize=6, ncol=len(runs), loc="lower left", bbox_to_anchor=(0, 1.12), frameon=False)
    save(fig, "fig_robustness")


def fig_curves():
    hs = {r: json.load(open(f"results/logs/{r}_history.json")) for r in ORDER
          if os.path.exists(f"results/logs/{r}_history.json")}
    if not hs:
        return
    fig, axes = plt.subplots(1, 2, figsize=(7.0, 2.0))
    for r, h in hs.items():
        v = [e for e in h if "val_ODS" in e]
        axes[0].plot([e["epoch"] for e in v], [e["val_ODS"] for e in v], lw=2, color=COLORS[r], label=LABELS[r])
        axes[1].plot([e["epoch"] for e in v], [e["val_ECE"] for e in v], lw=2, color=COLORS[r], label=LABELS[r])
    axes[0].set_title("Validation ODS"); axes[1].set_title("Validation ECE")
    for ax in axes:
        ax.set_xlabel("Epoch")
    axes[0].legend(fontsize=6, frameon=False)
    save(fig, "fig_training_curves")


def fig_qualitative(R, n=4):
    runs = [r for r in ["baseline", "full"] if r in R]
    if not runs:
        return
    names = sorted(os.path.splitext(os.path.basename(p))[0] for p in glob.glob(f"results/{runs[-1]}/preds/*.npz"))[:n]
    cols = ["Image", "Ground truth"] + [f"{LABELS[r]} pred." for r in runs] + \
           [f"{LABELS[runs[-1]]} uncertainty", "Error map"]
    fig, axes = plt.subplots(len(names), len(cols), figsize=(1.25 * len(cols), 1.0 * len(names) + 0.3))
    axes = np.atleast_2d(axes)
    for i, nm in enumerate(names):
        img = read_rgb(glob.glob(f"{DATA}/test_img/{nm}.*")[0]); gt = read_mask(glob.glob(f"{DATA}/test_lab/{nm}.*")[0])
        preds = {r: np.load(f"results/{r}/preds/{nm}.npz") for r in runs if os.path.exists(f"results/{r}/preds/{nm}.npz")}
        last = preds[runs[-1]]
        err = ((last["p"].astype(np.float32) >= 0.5) != gt).astype(np.float32)
        panels = [img, gt] + [preds[r]["p"].astype(np.float32) for r in runs if r in preds] + \
                 [last["u"].astype(np.float32), err]
        cmaps = [None, "gray"] + ["gray"] * len(preds) + ["magma", "Reds"]
        for j, (pn, cm) in enumerate(zip(panels, cmaps)):
            axes[i, j].imshow(pn, cmap=cm, vmin=0 if cm else None, vmax=1 if cm else None)
            axes[i, j].set_xticks([]); axes[i, j].set_yticks([]); axes[i, j].grid(False)
            if i == 0:
                axes[i, j].set_title(cols[j], fontsize=6.5)
    plt.subplots_adjust(wspace=0.03, hspace=0.03)
    save(fig, "fig_qualitative")


def fig_fuzzy_labels():
    paths = sorted(glob.glob(f"{DATA}/test_lab/*"))
    if not paths:
        return
    m = read_mask(paths[3])
    img = read_rgb(glob.glob(f"{DATA}/test_img/{os.path.splitext(os.path.basename(paths[3]))[0]}.*")[0])
    ys, xs = np.nonzero(m)
    cy, cx = int(np.median(ys)), int(np.median(xs))
    sl = (slice(max(cy - 40, 0), cy + 40), slice(max(cx - 40, 0), cx + 40))
    mu = fuzzy_membership(m, 1.0)
    fig, axes = plt.subplots(1, 4, figsize=(7.0, 1.9))
    for ax, (pn, t, cm) in zip(axes, [(img[sl], "Image (zoom)", None), (m[sl], "Crisp label", "gray"),
                                      (mu[sl], r"Fuzzy membership $\mu$", "viridis"),
                                      (label_ambiguity(mu)[sl], r"Ambiguity $A=1-|2\mu-1|$", "magma")]):
        im = ax.imshow(pn, cmap=cm, vmin=0 if cm else None, vmax=1 if cm else None, interpolation="nearest")
        ax.set_title(t, fontsize=7); ax.set_xticks([]); ax.set_yticks([]); ax.grid(False)
    save(fig, "fig_fuzzy_labels")


def fig_corruptions():
    p = sorted(glob.glob(f"{DATA}/test_img/*"))
    if not p:
        return
    img = read_rgb(p[0])
    fig, axes = plt.subplots(1, len(CORRUPTIONS) + 1, figsize=(7.0, 1.2))
    for ax, (t, im) in zip(axes, [("clean", img)] + [(c.replace("_", " "), corrupt(img, c, 2)) for c in CORRUPTIONS]):
        ax.imshow(im); ax.set_title(t, fontsize=7); ax.axis("off")
    save(fig, "fig_corruptions")


def main():
    os.makedirs(OUT, exist_ok=True)
    R = load_results()
    print("runs found:", list(R))
    fig_fuzzy_labels(); fig_corruptions()
    if R:
        tables(R); fig_reliability(R); fig_robustness(R); fig_qualitative(R)
    fig_curves()
    print("wrote", sorted(os.listdir(OUT)))


if __name__ == "__main__":
    main()
