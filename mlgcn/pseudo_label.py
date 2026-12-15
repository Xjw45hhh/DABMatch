# -*- coding: utf-8 -*-
"""Positive/negative selection for DABMatch semi-supervised multi-label training.

The default SAT mode applies FreeMatch independently to p and 1-p. Each side
maintains an EMA global confidence and an EMA class-probability vector:
    confidence_threshold[c] = time_p * p_model[c] / max(p_model)
The negative confidence threshold is converted back to p-space with 1-threshold.
Both confidence thresholds stay strictly above 0.95, so in p-space the positive
threshold is >0.95 and the negative threshold is <0.05.
Reference: https://github.com/microsoft/Semi-supervised-learning/blob/main/
semilearn/algorithms/freematch/utils.py

The CAP-inspired mode uses labeled class frequencies and score quantiles:
    tau_pos[c] = max(pos_floor[c], Q_c(1 - eta_pos[c] * prior[c]))
    tau_neg[c] = min(neg_ceiling[c], Q_c(eta_neg[c] * (1 - prior[c])))
Reference: Xie et al., Class-Distribution-Aware Pseudo-Labeling for
Semi-Supervised Multi-Label Learning, NeurIPS 2023, Sec. 3.3.
https://arxiv.org/abs/2305.02795

The bounded score queue, confidence bounds and abstention gap are adaptations;
this module does not reproduce CAP's whole-dataset, epoch-wise sorting procedure.
"""
import math
from collections.abc import Mapping
from numbers import Integral, Real

import torch


class DualThresholdSelector:
    """Maintain two thresholds per class without accessing hidden labels.

    SAT uses ``positive_threshold`` / ``negative_threshold`` (including class
    overrides) to initialize its EMA statistics. Output thresholds always obey
    the strict positive >0.95 / negative <0.05 bounds, including before updates.
    Its EMA momentum is ``ema_p``; the global statistic is the batch mean of each side's
    maximum confidence, or its ``thresh_q`` quantile when ``use_quantile`` is set.
    SAT does not use labeled priors, score queues or nonzero fraction magnitudes.
    In CAP, ``positive_prior`` is the fraction of labeled *images* positive for
    each class, not a frequency normalized across classes. ``fixed`` needs no prior.
    ``positive_threshold_by_class`` overrides the positive bound by class ID.
    ``positive_fraction_by_class`` overrides the positive fraction by class ID.
    ``negative_threshold_by_class`` overrides the negative bound by class ID.
    ``negative_fraction_by_class`` overrides the negative fraction by class ID.
    A zero fraction disables that sign for its class in every mode.
    """

    def __init__(self, num_classes, mode="sat", positive_threshold=0.95,
                 negative_threshold=0.05, positive_fraction=0.5,
                 negative_fraction=0.5, positive_prior=None, queue_size=2048,
                 device="cpu", positive_threshold_by_class=None,
                 positive_fraction_by_class=None,
                 negative_threshold_by_class=None,
                 negative_fraction_by_class=None, ema_p=0.999,
                 use_quantile=False, thresh_q=0.8):
        if not isinstance(num_classes, int) or num_classes < 1:
            raise ValueError("num_classes must be a positive integer")
        if mode not in ("sat", "cap", "fixed"):
            raise ValueError("pseudo_threshold_mode must be 'sat', 'cap' or 'fixed'")
        if not math.isfinite(ema_p) or not 0.0 <= ema_p < 1.0:
            raise ValueError("SAT ema_p must be in [0, 1)")
        if not math.isfinite(thresh_q) or not 0.0 <= thresh_q <= 1.0:
            raise ValueError("SAT thresh_q must be in [0, 1]")
        if not (0.0 <= negative_threshold < 0.5 < positive_threshold <= 1.0):
            raise ValueError("thresholds must satisfy 0 <= negative < 0.5 < positive <= 1")
        if not (0.0 <= positive_fraction <= 1.0 and 0.0 <= negative_fraction <= 1.0):
            raise ValueError("pseudo-label fractions must be in [0, 1]")
        if not isinstance(queue_size, int) or queue_size < 1:
            raise ValueError("pseudo_queue_size must be a positive integer")

        self.num_classes = num_classes
        self.mode = mode
        self.ema_p = float(ema_p)
        self.use_quantile = bool(use_quantile)
        self.thresh_q = float(thresh_q)
        self.positive_threshold = float(positive_threshold)
        self.negative_threshold = float(negative_threshold)
        self.positive_fraction = float(positive_fraction)
        self.negative_fraction = float(negative_fraction)
        self.queue_size = queue_size
        self.device = torch.device(device)
        self._positive_threshold_by_class = self._normalize_class_overrides(
            positive_threshold_by_class, "positive_threshold_by_class", self.positive_threshold,
        )
        self._positive_fraction_by_class = self._normalize_class_overrides(
            positive_fraction_by_class, "positive_fraction_by_class", self.positive_fraction,
            fraction=True,
        )
        self._negative_threshold_by_class = self._normalize_class_overrides(
            negative_threshold_by_class, "negative_threshold_by_class", self.negative_threshold,
            negative=True,
        )
        self._negative_fraction_by_class = self._normalize_class_overrides(
            negative_fraction_by_class, "negative_fraction_by_class", self.negative_fraction,
            fraction=True,
        )
        self._positive_bounds = torch.tensor(
            [self._positive_threshold_by_class.get(c, self.positive_threshold)
             for c in range(num_classes)],
            device=self.device, dtype=torch.float32,
        )
        positive_fractions = [
            self._positive_fraction_by_class.get(c, self.positive_fraction)
            for c in range(num_classes)
        ]
        self._positive_fractions = torch.tensor(positive_fractions, device=self.device,
                                                dtype=torch.float32)
        self._positive_enabled = torch.tensor([value > 0 for value in positive_fractions],
                                              device=self.device, dtype=torch.bool)
        self._negative_bounds = torch.tensor(
            [self._negative_threshold_by_class.get(c, self.negative_threshold)
             for c in range(num_classes)],
            device=self.device, dtype=torch.float32,
        )
        negative_fractions = [
            self._negative_fraction_by_class.get(c, self.negative_fraction)
            for c in range(num_classes)
        ]
        self._negative_fractions = torch.tensor(negative_fractions, device=self.device,
                                                dtype=torch.float32)
        self._negative_enabled = torch.tensor([value > 0 for value in negative_fractions],
                                              device=self.device, dtype=torch.bool)
        self.positive_prior = None
        if positive_prior is not None:
            prior = torch.as_tensor(positive_prior, device=self.device, dtype=torch.float32)
            if prior.shape != (num_classes,) or not torch.isfinite(prior).all():
                raise ValueError("positive_prior must contain one finite frequency per class")
            if ((prior < 0) | (prior > 1)).any():
                raise ValueError("positive_prior frequencies must be in [0, 1]")
            self.positive_prior = prior.detach().clone()
        if mode == "cap" and self.positive_prior is None:
            raise ValueError("CAP thresholds require class frequencies from the labeled subset")
        self.probs_queue = torch.empty((0, num_classes), device=self.device, dtype=torch.float32)
        self.reset()

    def _normalize_class_overrides(self, overrides, name, default, *, fraction=False,
                                   negative=False):
        if overrides is None:
            return {}
        if not isinstance(overrides, Mapping):
            raise ValueError(f"{name} must map class IDs to numeric values")
        normalized = {}
        for class_id, value in overrides.items():
            if (isinstance(class_id, bool) or not isinstance(class_id, Integral)
                    or not 0 <= class_id < self.num_classes):
                raise ValueError(f"{name} has invalid class ID: {class_id!r}")
            if fraction:
                interval = "[0, 1]"
            else:
                interval = "[0, 0.5)" if negative else "(0.5, 1]"
            if isinstance(value, bool) or not isinstance(value, Real):
                raise ValueError(f"{name}[{class_id}] must be in {interval}")
            in_range = (0.0 <= value <= 1.0) if fraction else (
                (0.0 <= value < 0.5) if negative else (0.5 < value <= 1.0)
            )
            if not in_range or not math.isfinite(value):
                raise ValueError(f"{name}[{class_id}] must be in {interval}")
            if value != default:
                normalized[int(class_id)] = float(value)
        return normalized

    def reset(self):
        """Discard history and restore the configured initial thresholds."""
        self.probs_queue = self.probs_queue[:0].clone()
        self.num_updates = 0
        if self.mode == "sat":
            self.time_p_pos = self._positive_bounds.max().clone()
            self.time_p_neg = (1.0 - self._negative_bounds).max().clone()
            # Uniform 0.5 by default; class overrides change only initialization.
            self.p_model_pos = 0.5 * self._positive_bounds / self.time_p_pos
            self.p_model_neg = 0.5 * (1.0 - self._negative_bounds) / self.time_p_neg

    def _probabilities(self, probabilities):
        probabilities = probabilities.detach().to(device=self.device, dtype=torch.float32)
        if probabilities.ndim != 2 or probabilities.shape[1] != self.num_classes:
            raise ValueError("teacher probabilities must have shape [U, num_classes]")
        if not torch.isfinite(probabilities).all():
            raise ValueError("teacher probabilities must be finite")
        if ((probabilities < 0) | (probabilities > 1)).any():
            raise ValueError("teacher probabilities must be in [0, 1]")
        return probabilities

    @torch.no_grad()
    def update(self, probabilities):
        """Update each side's SAT statistics, or CAP's bounded score queue."""
        probabilities = self._probabilities(probabilities)
        if probabilities.shape[0] == 0 or self.mode == "fixed":
            return
        if self.mode == "sat":
            for confidence, time_p, p_model in (
                (probabilities, self.time_p_pos, self.p_model_pos),
                (1.0 - probabilities, self.time_p_neg, self.p_model_neg),
            ):
                max_confidence = confidence.max(dim=1).values
                statistic = (torch.quantile(max_confidence, self.thresh_q)
                             if self.use_quantile else max_confidence.mean())
                time_p.lerp_(statistic, 1.0 - self.ema_p)
                p_model.lerp_(confidence.mean(dim=0), 1.0 - self.ema_p)
        else:
            self.probs_queue = torch.cat((self.probs_queue, probabilities), dim=0)[-self.queue_size:].clone()
        self.num_updates += 1

    def _quantile(self, quantiles):
        """Exact empirical quantile per class, matching torch.quantile(linear)."""
        # Do not interpolate across arbitrary histogram-bin edges: saturated
        # scores in .991--.995 must not acquire a nonexistent .999 threshold.
        ordered = self.probs_queue.sort(dim=0).values
        rank = quantiles * (ordered.shape[0] - 1)
        lower, upper = rank.floor().long(), rank.ceil().long()
        columns = torch.arange(self.num_classes, device=self.device)
        fraction = rank - lower.float()
        return ordered[lower, columns] * (1.0 - fraction) + ordered[upper, columns] * fraction

    @torch.no_grad()
    def thresholds(self):
        """Return ``(positive, negative)`` threshold vectors, both [C]."""
        positive = self._positive_bounds.clone()
        negative = self._negative_bounds.clone()
        if self.mode == "sat":
            # Keep strict bounds after float32 rounding, including at initialization.
            min_confidence = 0.95 + torch.finfo(torch.float32).eps
            positive = self.time_p_pos * (
                self.p_model_pos / self.p_model_pos.max().clamp_min(1e-12))
            negative_confidence = self.time_p_neg * (
                self.p_model_neg / self.p_model_neg.max().clamp_min(1e-12))
            positive = positive.clamp(min=min_confidence, max=1.0)
            negative = 1.0 - negative_confidence.clamp(min=min_confidence, max=1.0)
        elif self.mode == "cap" and self.probs_queue.shape[0]:
            positive_q = 1.0 - self._positive_fractions * self.positive_prior
            negative_q = self._negative_fractions * (1.0 - self.positive_prior)
            positive = torch.maximum(positive, self._quantile(positive_q))
            negative = torch.minimum(negative, self._quantile(negative_q))
        return positive, negative

    @torch.no_grad()
    def select(self, probabilities):
        """Select disjoint positive/negative entries; leave the middle unused."""
        probabilities = self._probabilities(probabilities)
        positive, negative = self.thresholds()
        pos_mask = (probabilities >= positive[None, :]) & self._positive_enabled[None, :]
        neg_mask = (probabilities <= negative[None, :]) & self._negative_enabled[None, :]
        if self.mode == "cap":
            pos_mask &= (self.positive_prior > 0)[None, :]
            neg_mask &= (self.positive_prior < 1)[None, :]
        return pos_mask, neg_mask

    def state_dict(self):
        state = {
            "version": 5, "mode": self.mode, "num_classes": self.num_classes,
            "positive_threshold": self.positive_threshold,
            "positive_threshold_by_class": self._positive_threshold_by_class.copy(),
            "negative_threshold": self.negative_threshold,
            "negative_threshold_by_class": self._negative_threshold_by_class.copy(),
            "positive_fraction": self.positive_fraction,
            "positive_fraction_by_class": self._positive_fraction_by_class.copy(),
            "negative_fraction": self.negative_fraction,
            "negative_fraction_by_class": self._negative_fraction_by_class.copy(),
            "queue_size": self.queue_size,
            "positive_prior": (
                self.positive_prior.detach().cpu().clone() if self.positive_prior is not None else None
            ),
            "probs_queue": self.probs_queue.detach().cpu().clone(),
            "num_updates": self.num_updates,
        }
        if self.mode == "sat":
            state["sat"] = {
                "ema_p": self.ema_p, "use_quantile": self.use_quantile,
                "thresh_q": self.thresh_q,
                **{key: getattr(self, key).detach().cpu().clone() for key in
                   ("time_p_pos", "time_p_neg", "p_model_pos", "p_model_neg")},
            }
        return state

    def load_state_dict(self, state):
        """Resume only with matching selection settings and labeled frequencies."""
        current = self.state_dict()
        version = state.get("version")
        if version not in (1, 2, 3, 4, current["version"]):
            raise ValueError("pseudo-label selector checkpoint mismatch: version")
        for key in ("mode", "num_classes", "queue_size"):
            if state.get(key) != current[key]:
                raise ValueError(f"pseudo-label selector checkpoint mismatch: {key}")
        for key in ("positive_threshold", "negative_threshold", "positive_fraction",
                    "negative_fraction"):
            if key not in state or not math.isclose(float(state[key]), current[key], rel_tol=1e-7):
                raise ValueError(f"pseudo-label selector checkpoint mismatch: {key}")
        for key, since, default, fraction, negative in (
            ("positive_threshold_by_class", 2, self.positive_threshold, False, False),
            ("positive_fraction_by_class", 3, self.positive_fraction, True, False),
            ("negative_threshold_by_class", 4, self.negative_threshold, False, True),
            ("negative_fraction_by_class", 4, self.negative_fraction, True, False),
        ):
            if version >= since and key not in state:
                raise ValueError(f"pseudo-label selector checkpoint mismatch: {key}")
            stored_overrides = self._normalize_class_overrides(
                state.get(key), key, default, fraction=fraction, negative=negative,
            )
            current_overrides = current[key]
            if stored_overrides.keys() != current_overrides.keys() or any(
                not math.isclose(value, current_overrides[c], rel_tol=1e-7)
                for c, value in stored_overrides.items()
            ):
                raise ValueError(f"pseudo-label selector checkpoint mismatch: {key}")
        prior = state.get("positive_prior")
        if (prior is None) != (self.positive_prior is None):
            raise ValueError("pseudo-label selector checkpoint mismatch: positive_prior")
        if prior is not None:
            prior = torch.as_tensor(prior, device=self.device, dtype=torch.float32)
            if prior.shape != (self.num_classes,) or not torch.allclose(
                    prior, self.positive_prior, rtol=1e-6, atol=1e-7):
                raise ValueError("pseudo-label selector checkpoint mismatch: positive_prior")
        queue = self._probabilities(state["probs_queue"])
        if queue.shape[0] > self.queue_size:
            raise ValueError("pseudo-label checkpoint queue exceeds configured capacity")
        num_updates = state.get("num_updates", 0)
        if not isinstance(num_updates, int) or num_updates < 0:
            raise ValueError("invalid pseudo-label queue update count")
        sat_statistics = {}
        if self.mode == "sat":
            sat = state.get("sat")
            if version != 5 or not isinstance(sat, Mapping):
                raise ValueError("SAT checkpoint requires positive/negative EMA statistics")
            for key in ("ema_p", "use_quantile", "thresh_q"):
                if key not in sat or sat[key] != getattr(self, key):
                    raise ValueError(f"pseudo-label selector checkpoint mismatch: SAT {key}")
            for key in ("time_p_pos", "time_p_neg", "p_model_pos", "p_model_neg"):
                if key not in sat:
                    raise ValueError(f"SAT checkpoint missing {key}")
                value = torch.as_tensor(sat[key], device=self.device, dtype=torch.float32)
                if (value.shape != getattr(self, key).shape or not torch.isfinite(value).all()
                        or ((value < 0) | (value > 1)).any()):
                    raise ValueError(f"invalid SAT checkpoint statistic: {key}")
                sat_statistics[key] = value.detach().clone()
        for key, value in sat_statistics.items():
            setattr(self, key, value)
        self.probs_queue = queue.clone()
        self.num_updates = num_updates
