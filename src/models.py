"""FuzzEvi-UNet: U-Net (ResNet encoder) + Learnable Fuzzy Membership Gates + Evidential head."""
import math

import torch
import torch.nn as nn
import torch.nn.functional as F
import torchvision


# --------------------------------------------------------------------------------------
# Contribution 1: Learnable Fuzzy Membership Gate (LFMG)
# --------------------------------------------------------------------------------------
class LFMG(nn.Module):
    """Learnable Fuzzy Membership Gate.

    For every channel c, the instance-normalised activation z is fuzzified by K Gaussian
    membership functions with *learnable* centres/widths (type-1 fuzzy sets):
        mu_k(z) = exp(-(z - c_k)^2 / (2 sigma_k^2)),   m_k = mu_k / sum_j mu_j
    Two fuzzy descriptors are produced per pixel/channel:
        r = sum_k m_k * w_k          (Takagi-Sugeno style rule consequent / defuzzification)
        H = -sum_k m_k log m_k / log K   (normalised fuzzy entropy = feature ambiguity)
    A channel gate (from pooled r, H) and a spatial gate (from channel-mean r, H) re-weight
    the skip feature, suppressing ambiguous responses and keeping crisp crack evidence.
    Cost: O(K*C) parameters + one 7x7 conv on 2 channels -> negligible.
    """

    def __init__(self, channels, k=3, reduction=8):
        super().__init__()
        self.k = k
        init_c = torch.linspace(-1.5, 1.5, k)
        self.centers = nn.Parameter(init_c.repeat(channels, 1))            # (C, K)
        self.log_sigma = nn.Parameter(torch.zeros(channels, k))            # sigma = 1
        self.rule_w = nn.Parameter(torch.linspace(-1, 1, k).repeat(channels, 1))
        hidden = max(8, channels // reduction)
        self.channel_mlp = nn.Sequential(
            nn.Linear(2 * channels, hidden), nn.ReLU(inplace=True), nn.Linear(hidden, channels))
        self.spatial = nn.Conv2d(2, 1, 7, padding=3)
        self.last_entropy = None  # (B,1,H,W) for visualisation

    def forward(self, x):
        # Always run the fuzzy computations in fp32: under fp16 AMP the spatial variance of
        # large feature maps overflows and produces NaNs.
        with torch.autocast(device_type=x.device.type, enabled=False):
            out = self._forward(x.float())
        return out.to(x.dtype)

    def _forward(self, x):
        b, c, h, w = x.shape
        mean = x.mean(dim=(2, 3), keepdim=True)
        var = ((x - mean) ** 2).mean(dim=(2, 3), keepdim=True)
        z = ((x - mean) / torch.sqrt(var + 1e-5)).clamp(-6, 6).unsqueeze(2)   # (B,C,1,H,W)
        cen = self.centers.view(1, c, self.k, 1, 1)
        sig = self.log_sigma.clamp(-3, 3).exp().view(1, c, self.k, 1, 1)
        mu = torch.exp(-0.5 * ((z - cen) / sig) ** 2) + 1e-6                 # (B,C,K,H,W)
        m = mu / mu.sum(dim=2, keepdim=True)
        r = (m * self.rule_w.view(1, c, self.k, 1, 1)).sum(2)                 # (B,C,H,W)
        ent = -(m * m.clamp_min(1e-8).log()).sum(2) / math.log(self.k)        # (B,C,H,W) in [0,1]

        # channel gate
        desc = torch.cat([r.mean((2, 3)), ent.mean((2, 3))], dim=1)          # (B,2C)
        g_c = torch.sigmoid(self.channel_mlp(desc)).view(b, c, 1, 1)
        # spatial gate
        ent_s = ent.mean(1, keepdim=True)
        g_s = torch.sigmoid(self.spatial(torch.cat([r.mean(1, keepdim=True), ent_s], 1)))
        self.last_entropy = ent_s.detach()
        return x * (0.5 + g_c) * (0.5 + g_s)


# --------------------------------------------------------------------------------------
# Decoder blocks
# --------------------------------------------------------------------------------------
class ConvBNReLU(nn.Sequential):
    def __init__(self, cin, cout):
        super().__init__(nn.Conv2d(cin, cout, 3, padding=1, bias=False),
                         nn.BatchNorm2d(cout), nn.ReLU(inplace=True))


class DecoderBlock(nn.Module):
    def __init__(self, cin, cskip, cout):
        super().__init__()
        self.conv = nn.Sequential(ConvBNReLU(cin + cskip, cout), ConvBNReLU(cout, cout))

    def forward(self, x, skip=None):
        x = F.interpolate(x, scale_factor=2, mode="bilinear", align_corners=False)
        if skip is not None:
            x = torch.cat([x, skip], 1)
        return self.conv(x)


# --------------------------------------------------------------------------------------
# Full network
# --------------------------------------------------------------------------------------
class FuzzEviUNet(nn.Module):
    """
    encoder : resnet18 / resnet34 (ImageNet pretrained)
    fuzzy_gate : apply LFMG on every skip connection
    head : 'softmax' (baseline) or 'evidential' (Dirichlet, contribution 2)
    forward() returns raw 2-channel outputs (logits for softmax, evidence-logits for EDL)
    """

    def __init__(self, encoder="resnet18", pretrained=True, fuzzy_gate=True, head="evidential",
                 num_classes=2):
        super().__init__()
        self.head_type = head
        self.num_classes = num_classes
        weights = None
        if pretrained:
            weights = {"resnet18": torchvision.models.ResNet18_Weights.IMAGENET1K_V1,
                       "resnet34": torchvision.models.ResNet34_Weights.IMAGENET1K_V1}[encoder]
        net = getattr(torchvision.models, encoder)(weights=weights)
        self.stem = nn.Sequential(net.conv1, net.bn1, net.relu)            # /2, 64
        self.pool = net.maxpool
        self.l1, self.l2, self.l3, self.l4 = net.layer1, net.layer2, net.layer3, net.layer4
        chs = [64, 64, 128, 256, 512]                                       # stem,l1,l2,l3,l4

        gate = (lambda c: LFMG(c)) if fuzzy_gate else (lambda c: nn.Identity())
        self.gates = nn.ModuleList([gate(c) for c in chs[:4]])
        self.bottleneck_gate = gate(512)

        self.d4 = DecoderBlock(512, 256, 256)   # -> /16
        self.d3 = DecoderBlock(256, 128, 128)   # -> /8
        self.d2 = DecoderBlock(128, 64, 64)     # -> /4
        self.d1 = DecoderBlock(64, 64, 32)      # -> /2
        self.d0 = DecoderBlock(32, 0, 16)       # -> /1
        self.out = nn.Conv2d(16, num_classes, 1)
        self.fuzzy_gate = fuzzy_gate

    def forward(self, x):
        s0 = self.stem(x)                 # /2
        s1 = self.l1(self.pool(s0))       # /4
        s2 = self.l2(s1)                  # /8
        s3 = self.l3(s2)                  # /16
        s4 = self.bottleneck_gate(self.l4(s3))   # /32
        d = self.d4(s4, self.gates[3](s3))
        d = self.d3(d, self.gates[2](s2))
        d = self.d2(d, self.gates[1](s1))
        d = self.d1(d, self.gates[0](s0))
        d = self.d0(d)
        return self.out(d)

    @torch.no_grad()
    def fuzzy_entropy_map(self, size):
        """Mean feature-level fuzzy entropy across gated skips (for visualisation)."""
        if not self.fuzzy_gate:
            return None
        maps = [F.interpolate(g.last_entropy, size=size, mode="bilinear", align_corners=False)
                for g in self.gates if getattr(g, "last_entropy", None) is not None]
        return torch.stack(maps, 0).mean(0) if maps else None


# --------------------------------------------------------------------------------------
# Contribution 2: Evidential (Dirichlet) output
# --------------------------------------------------------------------------------------
def evidence_fn(out):
    """Non-negative evidence. exp() (clamped) grows evidence much faster than softplus,
    avoiding the well-known under-confidence of EDL on dominant/easy (background) pixels."""
    return torch.exp(out.clamp(-10.0, 10.0))


def to_probs_uncertainty(out, head):
    """Return (p_crack, uncertainty, extras) from raw network output.

    evidential: alpha = exp(out) + 1;  p = alpha/S;  u = K/S   (vacuity, in (0,1])
    softmax   : p = softmax(out);  u = normalised predictive entropy (baseline uncertainty)
    """
    k = out.shape[1]
    if head == "evidential":
        evidence = evidence_fn(out)
        alpha = evidence + 1.0
        S = alpha.sum(1, keepdim=True)
        p = alpha / S
        u = (k / S).squeeze(1)
        return p[:, 1], u, {"alpha": alpha, "S": S}
    p = torch.softmax(out, 1)
    ent = -(p * (p + 1e-8).log()).sum(1) / math.log(k)
    return p[:, 1], ent, {}


def count_params(model):
    return sum(p.numel() for p in model.parameters()) / 1e6