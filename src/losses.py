"""Losses: CE+Dice baseline, Evidential (Dirichlet) loss, Fuzzy-Evidential Consistency (FEC)."""
import torch
import torch.nn.functional as F

from src.models import evidence_fn


def soft_dice_loss(p, y, eps=1.0):
    """p, y: (B,H,W) in [0,1]."""
    inter = (p * y).sum((1, 2))
    denom = p.sum((1, 2)) + y.sum((1, 2))
    return (1 - (2 * inter + eps) / (denom + eps)).mean()


def kl_dirichlet_to_uniform(alpha):
    """KL( Dir(alpha) || Dir(1) ) per pixel. alpha: (B,K,H,W)."""
    k = alpha.shape[1]
    S = alpha.sum(1, keepdim=True)
    ones = torch.ones_like(alpha)
    t1 = torch.lgamma(S) - torch.lgamma(torch.tensor(float(k), device=alpha.device)) \
        - torch.lgamma(alpha).sum(1, keepdim=True)
    t2 = ((alpha - ones) * (torch.digamma(alpha) - torch.digamma(S))).sum(1, keepdim=True)
    return (t1 + t2).squeeze(1)


def evidential_loss(alpha, target, epoch, anneal_epochs=10, kl_weight=0.2, pos_weight=None):
    """Bayes-risk cross-entropy under Dirichlet (Sensoy et al., 2018) + annealed KL on
    misleading evidence. target: (B,K,H,W) one-hot or fuzzy soft label."""
    S = alpha.sum(1, keepdim=True)
    nll = (target * (torch.digamma(S) - torch.digamma(alpha))).sum(1)       # (B,H,W)
    if pos_weight is not None:   # re-weight thin-crack pixels (class imbalance)
        w = 1.0 + (pos_weight - 1.0) * target[:, 1]
        nll = nll * w
    alpha_tilde = target + (1 - target) * alpha    # remove evidence of the (soft) true class
    kl = kl_dirichlet_to_uniform(alpha_tilde)
    lam = kl_weight * min(1.0, epoch / max(1, anneal_epochs))
    return nll.mean() + lam * kl.mean()


def fec_loss(u, amb, p_crack, y_crisp):
    """Contribution 4: Fuzzy-Evidential Consistency loss.

    The evidential uncertainty u should be high exactly where (a) the label itself is fuzzy
    (boundary ambiguity A from the fuzzy membership map) or (b) the prediction is wrong.
        target_u = max(A, |p - y|.detach())
        L_FEC = mean( (u - target_u)^2 )
    This aligns *predicted* epistemic evidence with *annotation* fuzziness, making the
    uncertainty map a usable error detector.
    """
    err = (p_crack - y_crisp.float()).abs().detach()
    target_u = torch.maximum(amb, err)
    return F.mse_loss(u, target_u)


class SegLoss:
    def __init__(self, head="evidential", fuzzy_labels=False, fec=False, fec_weight=0.5,
                 dice_weight=1.0, pos_weight=1.0, kl_weight=0.2, anneal_epochs=10):
        self.head, self.fuzzy_labels, self.fec = head, fuzzy_labels, fec
        self.fec_weight, self.dice_weight = fec_weight, dice_weight
        self.pos_weight, self.kl_weight, self.anneal = pos_weight, kl_weight, anneal_epochs

    def __call__(self, out, batch, epoch):
        y = batch["mask"]                                   # (B,H,W) long
        mu = batch["mu"]                                    # fuzzy membership
        soft = mu if self.fuzzy_labels else y.float()
        target = torch.stack([1 - soft, soft], 1)           # (B,2,H,W)
        logs = {}
        if self.head == "evidential":
            alpha = evidence_fn(out.float()) + 1.0
            S = alpha.sum(1, keepdim=True)
            p = (alpha / S)[:, 1]
            u = (2.0 / S).squeeze(1)
            main = evidential_loss(alpha, target, epoch, self.anneal, self.kl_weight, self.pos_weight)
        else:
            logp = F.log_softmax(out.float(), 1)
            w = 1.0 + (self.pos_weight - 1.0) * target[:, 1]
            main = (-(target * logp).sum(1) * w).mean()
            p = logp.exp()[:, 1]
            u = None
        dice = soft_dice_loss(p, y.float())
        loss = main + self.dice_weight * dice
        logs.update(main=main.item(), dice=dice.item())
        if self.fec and u is not None:
            lf = fec_loss(u, batch["amb"], p, y)
            loss = loss + self.fec_weight * lf
            logs["fec"] = lf.item()
        logs["loss"] = loss.item()
        return loss, logs
