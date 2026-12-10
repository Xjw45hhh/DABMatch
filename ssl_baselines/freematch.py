"""FreeMatch SAT + SAF applied independently to C Bernoulli classification tasks.

Paper: https://arxiv.org/abs/2205.07246 (ICLR 2023).
Reference implementation: microsoft/Semi-supervised-learning,
semilearn/algorithms/freematch/{utils,freematch}.py (MIT).
Each task has outcomes [absent, present]. SAT tracks C binary confidences and
C x 2 prediction/hard-label frequencies; SAF is evaluated per binary task.
This is an explicit multi-label adaptation, not an official multi-label model.
No CAP pool/queue, distribution prior, tail weighting or manual class cutoff.
"""
import math

import torch
from torch import nn

from .basic import _inputs, _masked_loss


class FreeMatchStrategy(nn.Module):
    def __init__(self, num_classes, momentum=0.999, use_quantile=False,
                 quantile=0.8, clip_threshold=False, threshold_cap=0.95,
                 hard_label=True, temperature=0.5, fairness_weight=0.01):
        super().__init__()
        if num_classes < 1:
            raise ValueError("num_classes must be positive")
        for key, value, valid in (
            ("momentum", momentum, 0 <= momentum < 1),
            ("quantile", quantile, 0 <= quantile <= 1),
            ("threshold_cap", threshold_cap, 0.5 <= threshold_cap <= 1),
            ("temperature", temperature, temperature > 0),
            ("fairness_weight", fairness_weight, fairness_weight >= 0),
        ):
            if not math.isfinite(value) or not valid:
                raise ValueError(f"Invalid {key}")
        self.num_classes, self.momentum = int(num_classes), float(momentum)
        self.use_quantile, self.quantile = bool(use_quantile), float(quantile)
        self.clip_threshold, self.threshold_cap = bool(clip_threshold), float(threshold_cap)
        self.hard_label, self.temperature = bool(hard_label), float(temperature)
        self.regularizer_weight = float(fairness_weight)
        self.register_buffer("time_p", torch.full((self.num_classes,), 0.5))
        self.register_buffer("p_model", torch.full((self.num_classes, 2), 0.5))
        self.register_buffer("label_hist", torch.full((self.num_classes, 2), 0.5))
        self.register_buffer("updates", torch.tensor(0, dtype=torch.long))

    @torch.no_grad()
    def _update(self, outcomes, confidence, hard):
        measured = (torch.quantile(confidence, self.quantile, dim=0)
                    if self.use_quantile else confidence.mean(0))
        self.time_p.lerp_(measured, 1 - self.momentum)
        if self.clip_threshold:
            self.time_p.clamp_(max=self.threshold_cap)
        self.p_model.lerp_(outcomes.mean(0), 1 - self.momentum)
        frequencies = torch.stack(((~hard).float().mean(0), hard.float().mean(0)), -1)
        self.label_hist.lerp_(frequencies, 1 - self.momentum)
        self.updates.add_(1)

    def _fairness(self, logits, mask):
        # Preserve the signed SAF objective used by the reference implementation.
        # Unsupported outcomes have reciprocal frequency zero, rather than inf.
        terms = []
        probabilities = logits.sigmoid()
        for c in range(self.num_classes):
            selected = probabilities[:, c][mask[:, c]]
            if selected.numel() == 0:
                continue
            paired = torch.stack((1 - selected, selected), -1)
            hard = selected.detach() >= 0.5
            histogram = torch.stack(((~hard).float().mean(), hard.float().mean()))
            inv_hist = torch.where(histogram > 0, histogram.clamp_min(1e-12).reciprocal(), 0)
            running = self.label_hist[c].detach()
            inv_running = torch.where(running > 0, running.clamp_min(1e-12).reciprocal(), 0)
            target = self.p_model[c].detach() * inv_running
            target = target / target.sum().clamp_min(1e-12)
            adjusted = paired.mean(0) * inv_hist
            adjusted = adjusted / adjusted.sum().clamp_min(1e-12)
            terms.append((target * adjusted.clamp_min(1e-12).log()).sum())
        return torch.stack(terms).mean() if terms else logits.sum() * 0

    def forward(self, weak_logits, strong_logits, **_context):
        probability, logits = _inputs(weak_logits, strong_logits)
        if logits.shape[1] != self.num_classes:
            raise ValueError("Incorrect class count")
        hard = probability >= 0.5
        confidence = torch.maximum(probability, 1 - probability)
        outcomes = torch.stack((1 - probability, probability), -1)
        self._update(outcomes, confidence, hard)
        thresholds = self.time_p[:, None] * self.p_model / self.p_model.amax(-1, keepdim=True).clamp_min(1e-12)
        selected_cutoffs = thresholds.unsqueeze(0).expand(logits.shape[0], -1, -1).gather(-1, hard.long().unsqueeze(-1)).squeeze(-1)
        mask = confidence >= selected_cutoffs
        positive, negative = mask & hard, mask & ~hard
        target = hard.float() if self.hard_label else (weak_logits.detach().float() / self.temperature).sigmoid()
        loss, stats = _masked_loss(logits, target, positive, negative,
                                   thresholds[:, 1], 1 - thresholds[:, 0])
        stats["sat_confidence_mean"] = self.time_p.mean().detach()
        return loss, self._fairness(logits, mask), stats
