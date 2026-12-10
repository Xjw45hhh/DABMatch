"""Bernoulli Mean Teacher adaptation (Tarvainen & Valpola, NeurIPS 2017).

Reference: https://arxiv.org/abs/1703.01780
Official implementation: https://github.com/CuriousAI/mean-teacher
The shared trainer updates an EMA teacher after successful optimizer steps.
Consistency is sigmoid probability MSE on BOTH labeled and unlabeled views;
there is no confidence selection. Strong/weak augmentations and the shared
ML-GCN classifier are MUSeg transfer choices, not the original benchmark.
"""
import math

import torch
from torch import nn

from .basic import _inputs


class MeanTeacherStrategy(nn.Module):
    requires_labeled_teacher = True
    regularizer_weight = 0.0

    def __init__(self, num_classes, rampup_ratio=0.1, rampup_steps=None):
        super().__init__()
        if num_classes < 1 or not math.isfinite(rampup_ratio) or not 0 <= rampup_ratio <= 1:
            raise ValueError("Invalid class count or Mean Teacher rampup_ratio")
        if rampup_steps is not None and (isinstance(rampup_steps, bool) or int(rampup_steps) != rampup_steps or rampup_steps < 0):
            raise ValueError("rampup_steps must be a nonnegative integer")
        self.num_classes = int(num_classes)
        self.rampup_ratio = float(rampup_ratio)
        self.rampup_steps = rampup_steps

    def forward(self, weak_logits, strong_logits, *, step=1, total_steps=1,
                labeled_logits=None, labeled_teacher_logits=None, **_context):
        target, student = _inputs(weak_logits, strong_logits)
        if student.shape[1] != self.num_classes:
            raise ValueError("Incorrect class count")
        elements = (student.sigmoid() - target).square()
        if labeled_logits is None or labeled_teacher_logits is None:
            raise ValueError("Mean Teacher requires labeled student/teacher predictions")
        labeled_target, labeled_student = _inputs(labeled_teacher_logits, labeled_logits)
        elements = torch.cat((elements, (labeled_student.sigmoid() - labeled_target).square()), 0)
        duration = self.rampup_steps if self.rampup_steps is not None else self.rampup_ratio * total_steps
        progress = 1.0 if duration <= 0 else min(1.0, max(0.0, (step - 1) / duration))
        weight = math.exp(-5.0 * (1.0 - progress) ** 2)
        consistency = elements.mean() * weight
        return consistency, student.sum() * 0, {
            "util_ratio": 1.0, "util_ignore_ratio": 0.0,
            "consistency_rampup": weight, "consistency_mse": elements.mean().detach(),
        }
