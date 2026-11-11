"""Estimate class-wise positive and negative pseudo-label weights from labeled data."""

import math

import torch


class ClasswisePseudoReliability:
    """Shrink noisy per-class estimates toward rates pooled across classes.

    For each rate, mix the class observations with ``prior_strength`` pseudo
    observations at the pooled rate. Positive weight is the shrunk precision.
    Negative weight is the shrunk negative precision times
    ``min(1, tolerance / shrunk missed-positive rate)``. The missed-positive
    rate divides true positives selected as negatives by all true positives.
    An unobserved sign uses its pooled weight, or 1 if the sign was never
    selected. After the first pass, an EMA smooths the bounded weights.
    """

    def __init__(self, num_classes, prior_strength=20.0, min_weight=0.25,
                 max_false_negative_rate=0.10, momentum=0.8, device="cpu"):
        if type(num_classes) is not int or num_classes < 1:
            raise ValueError("num_classes must be a positive integer")
        if not math.isfinite(prior_strength) or prior_strength < 0:
            raise ValueError("prior_strength must be finite and non-negative")
        if not 0 <= min_weight <= 1:
            raise ValueError("min_weight must be in [0, 1]")
        if not 0 <= max_false_negative_rate <= 1:
            raise ValueError("max_false_negative_rate must be in [0, 1]")
        if not 0 <= momentum < 1:
            raise ValueError("momentum must be in [0, 1)")

        self.num_classes = num_classes
        self.prior_strength = float(prior_strength)
        self.min_weight = float(min_weight)
        self.max_false_negative_rate = float(max_false_negative_rate)
        self.momentum = float(momentum)
        self.device = torch.device(device)
        self.reset()

    def reset(self):
        """Restore neutral weights and discard any calibration evidence."""
        self.last_step = -1
        self.pos_weight = torch.ones(self.num_classes, device=self.device, dtype=torch.float32)
        self.neg_weight = torch.ones_like(self.pos_weight)
        self._counts = torch.zeros((5, self.num_classes), device=self.device, dtype=torch.int64)

    def _shrunk_rate(self, matches, trials, default):
        trials = trials.float()
        pooled_trials = trials.sum()
        pooled = torch.where(
            pooled_trials > 0, matches.sum() / pooled_trials.clamp_min(1), default,
        )
        empirical = matches / trials.clamp_min(1)
        share = trials / (trials + self.prior_strength).clamp_min(1)
        return pooled + share * (empirical - pooled), pooled

    def _negative_penalty(self, missed_rate):
        return torch.where(
            missed_rate > self.max_false_negative_rate,
            self.max_false_negative_rate / missed_rate.clamp_min(torch.finfo(torch.float32).tiny),
            1.0,
        )

    @torch.no_grad()
    def update(self, pos_mask, neg_mask, targets, step):
        """Refresh weights from one full labeled calibration pass."""
        if type(step) is not int or step <= self.last_step:
            raise ValueError("calibration step must be a strictly increasing non-negative integer")
        if targets.ndim != 2 or targets.shape[0] == 0 or targets.shape[1] != self.num_classes:
            raise ValueError("calibration targets must have shape [N, num_classes] with N > 0")
        if (pos_mask.shape != targets.shape or neg_mask.shape != targets.shape
                or pos_mask.dtype != torch.bool or neg_mask.dtype != torch.bool):
            raise ValueError("positive and negative masks must be boolean with the target shape")
        pos_mask = pos_mask.to(self.device)
        neg_mask = neg_mask.to(self.device)
        targets = targets.to(self.device)
        if not ((targets == 0) | (targets == 1)).all():
            raise ValueError("calibration targets must be binary")
        if (pos_mask & neg_mask).any():
            raise ValueError("positive and negative masks must be disjoint")

        true_positive = targets.bool()
        positives = true_positive.sum(dim=0)
        selected_pos = pos_mask.sum(dim=0)
        selected_neg = neg_mask.sum(dim=0)
        correct_pos = (pos_mask & true_positive).sum(dim=0)
        missed_pos = (neg_mask & true_positive).sum(dim=0)

        pos_weight, _ = self._shrunk_rate(correct_pos, selected_pos, default=1.0)
        neg_precision, pooled_neg_precision = self._shrunk_rate(
            selected_neg - missed_pos, selected_neg, default=1.0,
        )
        missed_rate, pooled_missed_rate = self._shrunk_rate(missed_pos, positives, default=0.0)
        neg_weight = torch.where(
            selected_neg > 0,
            neg_precision * self._negative_penalty(missed_rate),
            pooled_neg_precision * self._negative_penalty(pooled_missed_rate),
        )
        pos_weight = pos_weight.clamp(self.min_weight, 1.0)
        neg_weight = neg_weight.clamp(self.min_weight, 1.0)
        if self.last_step >= 0:
            pos_weight = self.pos_weight.lerp(pos_weight, 1.0 - self.momentum)
            neg_weight = self.neg_weight.lerp(neg_weight, 1.0 - self.momentum)

        self.pos_weight = pos_weight.clamp(self.min_weight, 1.0)
        self.neg_weight = neg_weight.clamp(self.min_weight, 1.0)
        self._counts = torch.stack((positives, selected_pos, selected_neg, correct_pos, missed_pos))
        self.last_step = step

    def report(self):
        """Return raw evidence and smoothed weights in class order."""
        positives, selected_pos, selected_neg, correct_pos, missed_pos = self._counts.cpu().tolist()

        def rate(numerators, denominators):
            return [n / d if d else None for n, d in zip(numerators, denominators)]

        correct_neg = [total - missed for total, missed in zip(selected_neg, missed_pos)]
        return {
            "true_positive_count": positives,
            "selected_pos_count": selected_pos,
            "selected_neg_count": selected_neg,
            "correct_pos_count": correct_pos,
            "missed_positive_count": missed_pos,
            "pos_precision": rate(correct_pos, selected_pos),
            "pos_coverage": rate(correct_pos, positives),
            "neg_precision": rate(correct_neg, selected_neg),
            "false_negative_rate": rate(missed_pos, positives),
            "pos_weight": self.pos_weight.cpu().tolist(),
            "neg_weight": self.neg_weight.cpu().tolist(),
        }

    def state_dict(self):
        return {
            "version": 1,
            "num_classes": self.num_classes,
            "prior_strength": self.prior_strength,
            "min_weight": self.min_weight,
            "max_false_negative_rate": self.max_false_negative_rate,
            "momentum": self.momentum,
            "last_step": self.last_step,
            "counts": self._counts.cpu().clone(),
            "pos_weight": self.pos_weight.cpu().clone(),
            "neg_weight": self.neg_weight.cpu().clone(),
        }

    def load_state_dict(self, state):
        """Restore the latest calibration evidence and smoothed weights."""
        current = self.state_dict()
        for key in ("version", "num_classes", "prior_strength", "min_weight",
                    "max_false_negative_rate", "momentum"):
            if state.get(key) != current[key]:
                raise ValueError(f"pseudo reliability checkpoint mismatch: {key}")
        step = state.get("last_step")
        if type(step) is not int or step < -1:
            raise ValueError("invalid calibration checkpoint step")
        counts = torch.as_tensor(state["counts"], device=self.device)
        if counts.shape != self._counts.shape or counts.dtype != torch.int64 or (counts < 0).any():
            raise ValueError("invalid calibration checkpoint counts")
        positives, selected_pos, selected_neg, correct_pos, missed_pos = counts.unbind()
        if ((correct_pos + missed_pos > positives) | (correct_pos > selected_pos)
                | (missed_pos > selected_neg)).any():
            raise ValueError("inconsistent calibration checkpoint counts")
        weights = []
        for key in ("pos_weight", "neg_weight"):
            weight = torch.as_tensor(state[key], device=self.device, dtype=torch.float32)
            if weight.shape != (self.num_classes,) or not ((weight >= self.min_weight) & (weight <= 1)).all():
                raise ValueError(f"invalid calibration checkpoint weight: {key}")
            weights.append(weight.detach().clone())
        self.last_step = step
        self._counts = counts.clone()
        self.pos_weight, self.neg_weight = weights
