"""Ablation presets. Each variant toggles one contribution on top of the previous."""

VARIANTS = {
    # name           LFMG gate   head          fuzzy soft labels  FEC loss
    "baseline":   dict(fuzzy_gate=False, head="softmax",    fuzzy_labels=False, fec=False),
    "lfmg":       dict(fuzzy_gate=True,  head="softmax",    fuzzy_labels=False, fec=False),
    "edl":        dict(fuzzy_gate=False, head="evidential", fuzzy_labels=False, fec=False),
    "lfmg_edl":   dict(fuzzy_gate=True,  head="evidential", fuzzy_labels=False, fec=False),
    "full":       dict(fuzzy_gate=True,  head="evidential", fuzzy_labels=True,  fec=True),
}

DESCRIPTIONS = {
    "baseline": "U-Net (ResNet) + softmax, CE+Dice",
    "lfmg": "+ Learnable Fuzzy Membership Gates",
    "edl": "U-Net + Evidential (Dirichlet) head",
    "lfmg_edl": "LFMG + Evidential head",
    "full": "FuzzEvi-UNet (LFMG + EDL + fuzzy labels + FEC)",
}
