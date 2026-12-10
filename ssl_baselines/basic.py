"""Independent Bernoulli adaptation of FixMatch for multi-label classification.

Each image-class pair is a binary task. A fixed confidence cutoff selects
positive and negative hard pseudo-labels; the middle interval is ignored.
Reference: https://arxiv.org/abs/2001.07685.
This is a multi-label adaptation, not the original single-label benchmark.
"""
import math

import torch
from torch import nn
from torch.nn import functional as F


def _inputs(weak_logits, strong_logits):
    if weak_logits.ndim != 2 or weak_logits.shape != strong_logits.shape or not weak_logits.numel():
        raise ValueError("weak/strong logits must have matching nonempty [U, C] shapes")
    if not torch.isfinite(weak_logits).all() or not torch.isfinite(strong_logits).all():
        raise ValueError("Non-finite pseudo-label logits")
    return weak_logits.detach().float().sigmoid(), strong_logits.float()


def _masked_loss(logits, target, positive, negative, positive_threshold, negative_threshold):
    mask = positive | negative
    elements = F.binary_cross_entropy_with_logits(logits, target.float(), reduction="none")
    # Average over the full unlabeled batch, including ignored entries.
    pos_loss, neg_loss = (elements * positive).mean(), (elements * negative).mean()
    loss = pos_loss + neg_loss
    stats = {
        "util_ratio": float(mask.float().mean()),
        "util_pos_ratio": float(positive.float().mean()),
        "util_neg_ratio": float(negative.float().mean()),
        "util_ignore_ratio": float((~mask).float().mean()),
        "unsup_pos_loss": float(pos_loss.detach()), "unsup_neg_loss": float(neg_loss.detach()),
        "pseudo_pos_threshold_mean": float(torch.as_tensor(positive_threshold).float().mean()),
        "pseudo_neg_threshold_mean": float(torch.as_tensor(negative_threshold).float().mean()),
    }
    return loss, stats


class FixMatchStrategy(nn.Module):
    """Hard binary pseudo-labels and a fixed confidence cutoff per entry."""

    def __init__(self, num_classes, threshold=0.95):
        super().__init__()
        if not math.isfinite(threshold) or not 0.5 < threshold < 1:
            raise ValueError("FixMatch threshold must lie strictly between 0.5 and 1")
        self.num_classes = int(num_classes)
        self.threshold = float(threshold)

    def forward(self, weak_logits, strong_logits, **_context):
        probabilities, logits = _inputs(weak_logits, strong_logits)
        if logits.shape[1] != self.num_classes:
            raise ValueError("Incorrect class count")
        positive = probabilities >= self.threshold
        negative = probabilities <= 1 - self.threshold
        target = (probabilities >= 0.5).float()
        loss, stats = _masked_loss(logits, target, positive, negative,
                                   self.threshold, 1 - self.threshold)
        return loss, logits.sum() * 0, stats
