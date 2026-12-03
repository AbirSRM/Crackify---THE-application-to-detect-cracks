"""Streaming metrics: segmentation (F1/IoU/ODS/OIS), calibration (ECE, Brier),
uncertainty quality (error-detection AUROC, uncertainty-aware rejection)."""
import numpy as np
import torch

N_THR = 99
THRS = np.linspace(0.01, 0.99, N_THR)


class MetricAccumulator:
    def __init__(self, n_bins_ece=15, n_bins_unc=1000):
        self.thr_tp = np.zeros(N_THR); self.thr_fp = np.zeros(N_THR); self.thr_fn = np.zeros(N_THR)
        self.ois_f1 = []
        self.per_img_dice = []
        self.n_ece = n_bins_ece
        self.ece_cnt = np.zeros(n_bins_ece); self.ece_conf = np.zeros(n_bins_ece); self.ece_acc = np.zeros(n_bins_ece)
        self.brier_sum = 0.0; self.n_pix = 0
        self.n_unc = n_bins_unc
        self.unc_err = np.zeros(n_bins_unc); self.unc_ok = np.zeros(n_bins_unc)
        self.unc_crack_sum = 0.0; self.unc_crack_n = 0

    @torch.no_grad()
    def update(self, p, u, y):
        """p,u: (H,W) float tensors in [0,1]; y: (H,W) {0,1}. One image at a time."""
        p = np.nan_to_num(p.float().flatten().cpu().numpy(), nan=0.5).clip(0, 1)
        u = np.nan_to_num(u.float().flatten().cpu().numpy(), nan=1.0).clip(0, 1)
        y = y.flatten().cpu().numpy().astype(bool)

        # threshold sweep (ODS / OIS) via sorting
        idx = np.clip((p * 100).astype(int) - 1, -1, N_THR - 1)   # p>=THRS[j] <=> idx>=j
        pos_hist = np.bincount(idx[y] + 1, minlength=N_THR + 1)[1:]
        neg_hist = np.bincount(idx[~y] + 1, minlength=N_THR + 1)[1:]
        tp = np.cumsum(pos_hist[::-1])[::-1]; fp = np.cumsum(neg_hist[::-1])[::-1]
        fn = y.sum() - tp
        self.thr_tp += tp; self.thr_fp += fp; self.thr_fn += fn
        f1 = 2 * tp / np.maximum(2 * tp + fp + fn, 1)
        self.ois_f1.append(f1.max() if y.sum() > 0 else float(fp[49] == 0))

        pred = p >= 0.5
        inter = (pred & y).sum(); s = pred.sum() + y.sum()
        self.per_img_dice.append(1.0 if s == 0 else 2 * inter / s)

        # calibration on the predicted class
        conf = np.where(pred, p, 1 - p)
        correct = (pred == y)
        b = np.minimum((conf * self.n_ece).astype(int), self.n_ece - 1)
        self.ece_cnt += np.bincount(b, minlength=self.n_ece)
        self.ece_conf += np.bincount(b, weights=conf, minlength=self.n_ece)
        self.ece_acc += np.bincount(b, weights=correct, minlength=self.n_ece)
        self.brier_sum += ((p - y) ** 2).sum(); self.n_pix += p.size

        # uncertainty vs error
        ub = np.minimum((u * self.n_unc).astype(int), self.n_unc - 1)
        self.unc_err += np.bincount(ub[~correct], minlength=self.n_unc)
        self.unc_ok += np.bincount(ub[correct], minlength=self.n_unc)
        if pred.any():
            self.unc_crack_sum += u[pred].sum(); self.unc_crack_n += pred.sum()

    def _auroc(self):
        # P(u_err > u_ok): sweep thresholds from high to low uncertainty
        e, o = self.unc_err[::-1], self.unc_ok[::-1]
        tpr = np.concatenate([[0], np.cumsum(e) / max(e.sum(), 1)])
        fpr = np.concatenate([[0], np.cumsum(o) / max(o.sum(), 1)])
        trap = getattr(np, "trapezoid", None) or np.trapz
        return float(trap(tpr, fpr))

    def _rejection_f1(self, frac=0.05):
        """Pixel accuracy after rejecting the `frac` most uncertain pixels (referral)."""
        tot = self.unc_err + self.unc_ok
        keep_n = tot.sum() * (1 - frac)
        cum = np.cumsum(tot)
        cut = np.searchsorted(cum, keep_n)
        err_kept = self.unc_err[:cut + 1].sum(); n_kept = tot[:cut + 1].sum()
        return float(1 - err_kept / max(n_kept, 1))

    def compute(self):
        tp, fp, fn = self.thr_tp, self.thr_fp, self.thr_fn
        prec = tp / np.maximum(tp + fp, 1); rec = tp / np.maximum(tp + fn, 1)
        f1 = 2 * prec * rec / np.maximum(prec + rec, 1e-12)
        j = 49  # threshold 0.5
        iou = tp[j] / max(tp[j] + fp[j] + fn[j], 1)
        nz = self.ece_cnt > 0
        ece = float((self.ece_cnt[nz] / self.ece_cnt.sum() *
                     np.abs(self.ece_acc[nz] / self.ece_cnt[nz] - self.ece_conf[nz] / self.ece_cnt[nz])).sum())
        return {
            "F1@0.5": float(f1[j]), "IoU@0.5": float(iou),
            "Precision@0.5": float(prec[j]), "Recall@0.5": float(rec[j]),
            "ODS": float(f1.max()), "ODS_thr": float(THRS[f1.argmax()]),
            "OIS": float(np.mean(self.ois_f1)), "mDice_img": float(np.mean(self.per_img_dice)),
            "ECE": ece, "Brier": float(self.brier_sum / max(self.n_pix, 1)),
            "Unc_AUROC_err": self._auroc(),
            "PixAcc_reject5": self._rejection_f1(0.05),
            "PixAcc_all": float(self.unc_ok.sum() / max((self.unc_ok + self.unc_err).sum(), 1)),
            "MeanUnc_crack": float(self.unc_crack_sum / max(self.unc_crack_n, 1)),
        }

    def reliability(self):
        nz = self.ece_cnt > 0
        centers = (np.arange(self.n_ece) + 0.5) / self.n_ece
        return {"bin_center": centers[nz].tolist(),
                "acc": (self.ece_acc[nz] / self.ece_cnt[nz]).tolist(),
                "conf": (self.ece_conf[nz] / self.ece_cnt[nz]).tolist(),
                "count": self.ece_cnt[nz].tolist()}