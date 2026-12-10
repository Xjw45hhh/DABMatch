"""Class-distribution-aware pseudo-labeling (CAP) for multi-label learning.

This is an independent implementation of the CAT/reliable-interval mechanism in
Xie et al., NeurIPS 2023, https://arxiv.org/abs/2305.02795, Eqs. (8)--(9).
The discrete ranks, inclusive comparisons, frozen per-image pseudo-labels, and
0.998 negative-interval cap were checked against the authors' ``run_CAP.py``:
https://github.com/xiemk/SSMLL-CAP/blob/main/run_CAP.py

The caller must first perform supervised warmup, then scan the *complete*
unlabeled dataset in dataset-index order with its weak-view EMA teacher, and
call ``refresh_pool`` once per epoch. Every training batch must supply those
same dataset indices. A batch or a recent prediction queue is not a valid pool.

Defaults ``unsup_loss='bce', reduction='mean'`` put this controlled MUSeg
comparison on the same loss scale as its other BCE baselines. The official
default is ASL (gamma_neg=4, gamma_pos=0, clip=0.05), with an unnormalized sum;
select ``unsup_loss='asl', reduction='sum'`` for that loss convention. Backbone,
warmup, optimizer reset, augmentations, and EMA are managed by the trainer.
There are no extra confidence bounds, confidence weights, or entropy penalties.
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from typing import Any

import torch
from torch import Tensor, nn
from torch.nn import functional as F


class CAPStrategy(nn.Module):
    """CAP with full-pool quantiles and epoch-frozen hard pseudo-labels.

    ``positive_prior[c]`` must be the positive frequency of class ``c`` in the
    labeled *training* subset. No unlabeled annotation is used. ``refresh_interval``
    is the number of main-stage training steps between complete pool scans.
    ``step`` is an increasing, one-based main-stage step in the supplied trainer.

    For pool size N, CAP's hard-label cutoff is the floor(N*pi_c)-th largest
    score. Its positive mask uses floor(N*eta_pos*pi_c) largest scores; the
    negative mask uses floor(N*eta_neg*(1-pi_c)) smallest scores. As in the
    official implementation, comparisons are inclusive, so tied scores can
    exceed the intended quotas. The union of both reliable intervals selects
    entries; the *hard-label cutoff* determines each selected entry's label.
    A zero quota selects nothing, fixing the official code's accidental [-1]
    indexing for absent/very rare classes or eta=0.
    """

    def __init__(
        self,
        num_classes: int,
        positive_prior: Tensor | Sequence[float],
        refresh_interval: int = 1,
        init_pos_per: float = 1.0,
        init_neg_per: float = 1.0,
        unsup_loss: str = "bce",
        reduction: str = "mean",
        gamma_neg: float = 4.0,
        gamma_pos: float = 0.0,
        clip: float = 0.05,
        eps: float = 1e-8,
    ) -> None:
        super().__init__()
        if isinstance(num_classes, bool) or int(num_classes) != num_classes or num_classes < 1:
            raise ValueError("num_classes must be a positive integer")
        if isinstance(refresh_interval, bool) or int(refresh_interval) != refresh_interval or refresh_interval < 1:
            raise ValueError("refresh_interval must be a positive integer")
        self.num_classes = int(num_classes)
        self.refresh_interval = int(refresh_interval)
        for name, value in (("init_pos_per", init_pos_per), ("init_neg_per", init_neg_per)):
            if not math.isfinite(float(value)) or not 0 <= value <= 1:
                raise ValueError(f"{name} must lie in [0, 1]")
        for name, value in (("gamma_neg", gamma_neg), ("gamma_pos", gamma_pos)):
            if not math.isfinite(float(value)) or value < 0:
                raise ValueError(f"{name} must be finite and nonnegative")
        if unsup_loss not in {"bce", "asl"}:
            raise ValueError("unsup_loss must be 'bce' or 'asl'")
        if reduction not in {"mean", "sum"}:
            raise ValueError("reduction must be 'mean' or 'sum'")
        if not math.isfinite(float(clip)) or not 0 <= clip < 1:
            raise ValueError("clip must lie in [0, 1)")
        if not math.isfinite(float(eps)) or not 0 < eps < 1:
            raise ValueError("eps must lie in (0, 1)")
        self.init_pos_per = float(init_pos_per)
        self.init_neg_per = float(init_neg_per)
        self.positive_fraction = float(init_pos_per)
        # This cap is in official adjust_per(); it is not a probability bound.
        self.negative_fraction = min(float(init_neg_per), 0.998)
        self.unsup_loss = unsup_loss
        self.reduction = reduction
        self.gamma_neg = float(gamma_neg)
        self.gamma_pos = float(gamma_pos)
        self.clip = float(clip)
        self.eps = float(eps)

        prior = torch.as_tensor(positive_prior, dtype=torch.float32).detach().clone()
        if prior.shape != (self.num_classes,):
            raise ValueError("positive_prior must have shape [num_classes]")
        if not torch.isfinite(prior).all() or ((prior < 0) | (prior > 1)).any():
            raise ValueError("positive_prior must contain finite frequencies in [0, 1]")
        self.register_buffer("positive_prior", prior)
        self.register_buffer("label_threshold", torch.full_like(prior, float("inf")))
        self.register_buffer("positive_threshold", torch.full_like(prior, float("inf")))
        self.register_buffer("negative_threshold", torch.full_like(prior, -float("inf")))
        self.register_buffer("pool_pseudo_labels", torch.empty((0, self.num_classes), dtype=torch.bool))
        self.register_buffer("pool_reliable_mask", torch.empty((0, self.num_classes), dtype=torch.bool))
        self.register_buffer("last_refresh_step", torch.tensor(-1, dtype=torch.long))
        self.register_buffer("refresh_count", torch.tensor(0, dtype=torch.long))

    def needs_pool_refresh(self, step: int, total_steps: int) -> bool:
        """Ask for a full scan before the first CAP step and once per interval."""
        del total_steps  # Refresh is an epoch operation, not a progress quantile.
        return self.last_refresh_step.item() < 0 or int(step) - self.last_refresh_step.item() >= self.refresh_interval

    @staticmethod
    def _rank_threshold(sorted_scores: Tensor, fractions: Tensor, *, descending: bool) -> Tensor:
        """Use official floor-count order statistics, with a safe empty quota."""
        size, classes = sorted_scores.shape
        counts = torch.floor(fractions * size).long().clamp(0, size)
        rows = (counts - 1).clamp(min=0)
        thresholds = sorted_scores[rows, torch.arange(classes, device=sorted_scores.device)]
        empty = torch.full_like(thresholds, float("inf") if descending else -float("inf"))
        return torch.where(counts > 0, thresholds, empty)

    @torch.no_grad()
    def refresh_pool(
        self,
        probabilities: Tensor,
        targets: Any = None,
        *,
        step: int,
        total_steps: int,
        **kwargs: Any,
    ) -> None:
        """Freeze pseudo-labels/masks from all U images, in dataset-index order.

        ``probabilities`` is a finite [N_U, C] matrix of independent sigmoid
        probabilities, not softmax probabilities or logits. ``targets`` and
        extra keywords are accepted only for the common strategy protocol and
        are deliberately unused: U annotations must never calibrate CAP.
        Sorting happens on CPU; only boolean label/mask caches and C thresholds
        move to this module's device. Refreshing never updates class priors.
        """
        del targets, total_steps, kwargs
        scores = torch.as_tensor(probabilities).detach().to(device="cpu", dtype=torch.float32)
        if scores.ndim != 2 or scores.shape[1] != self.num_classes or scores.shape[0] == 0:
            raise ValueError("CAP refresh requires a nonempty complete pool [N_U, num_classes]")
        if not torch.isfinite(scores).all() or ((scores < 0) | (scores > 1)).any():
            raise ValueError("CAP pool must contain finite sigmoid probabilities in [0, 1]")
        prior = self.positive_prior.detach().cpu()
        ascending = scores.sort(dim=0).values
        descending = ascending.flip(0)
        label_threshold = self._rank_threshold(descending, prior, descending=True)
        positive_threshold = self._rank_threshold(descending, prior * self.positive_fraction, descending=True)
        negative_threshold = self._rank_threshold(ascending, (1 - prior) * self.negative_fraction, descending=False)
        pseudo_labels = scores >= label_threshold
        reliable_mask = (scores >= positive_threshold) | (scores <= negative_threshold)
        device = self.positive_prior.device
        self.label_threshold.copy_(label_threshold.to(device))
        self.positive_threshold.copy_(positive_threshold.to(device))
        self.negative_threshold.copy_(negative_threshold.to(device))
        self.pool_pseudo_labels = pseudo_labels.to(device)
        self.pool_reliable_mask = reliable_mask.to(device)
        self.last_refresh_step.fill_(int(step))
        self.refresh_count.add_(1)

    def _element_loss(self, logits: Tensor, targets: Tensor) -> Tensor:
        if self.unsup_loss == "bce":
            return F.binary_cross_entropy_with_logits(logits, targets, reduction="none")
        # ASL, independently expressed from its defining equations. Official
        # CAP disables gradients through the asymmetric focal weight.
        positive_prob = logits.sigmoid()
        negative_prob = (1 - positive_prob + self.clip).clamp(max=1)
        positive_term = targets * positive_prob.clamp_min(self.eps).log()
        negative_term = (1 - targets) * negative_prob.clamp_min(self.eps).log()
        with torch.no_grad():
            target_prob = targets * positive_prob + (1 - targets) * negative_prob
            exponent = targets * self.gamma_pos + (1 - targets) * self.gamma_neg
            focal_weight = (1 - target_prob).pow(exponent)
        return -(positive_term + negative_term) * focal_weight

    @staticmethod
    def _finite_threshold_mean(values: Tensor) -> Tensor:
        """Zero-quota sentinels must not make scalar training logs infinite."""
        finite = values[torch.isfinite(values)]
        return finite.mean() if finite.numel() else values.new_zeros(())

    def forward(
        self,
        weak_logits: Tensor,
        strong_logits: Tensor,
        *,
        step: int,
        total_steps: int,
        labeled_logits: Tensor | None = None,
        labeled_targets: Tensor | None = None,
        weak_features: Tensor | None = None,
        strong_features: Tensor | None = None,
        sample_indices: Tensor | Sequence[int] | None = None,
        **kwargs: Any,
    ) -> tuple[Tensor, Tensor, dict[str, Tensor]]:
        """Train against cached CAP labels; the weak batch cannot change them."""
        del step, total_steps, labeled_logits, labeled_targets, weak_features, strong_features, kwargs
        if strong_logits.ndim != 2 or strong_logits.shape[1] != self.num_classes:
            raise ValueError("strong_logits must have shape [B_U, num_classes]")
        if weak_logits.shape != strong_logits.shape:
            raise ValueError("weak_logits and strong_logits must have matching shapes")
        if not strong_logits.is_floating_point() or not torch.isfinite(strong_logits).all():
            raise ValueError("strong_logits must be finite floating-point logits")
        if self.last_refresh_step.item() < 0:
            raise RuntimeError("CAP requires a complete refresh_pool before its first training step")
        if sample_indices is None:
            raise ValueError("CAP requires sample_indices to use epoch-frozen pool pseudo-labels")
        indices = torch.as_tensor(sample_indices, device=self.pool_pseudo_labels.device)
        if indices.ndim != 1 or indices.numel() != strong_logits.shape[0]:
            raise ValueError("sample_indices must contain one pool index per unlabeled image")
        if indices.dtype == torch.bool or indices.is_floating_point() or indices.is_complex():
            raise ValueError("sample_indices must contain integers")
        indices = indices.long()
        if indices.numel() and ((indices < 0).any() or (indices >= self.pool_pseudo_labels.shape[0]).any()):
            raise IndexError("sample_indices falls outside the refreshed unlabeled pool")
        # FP32 loss also avoids fp16 probability/log underflow in ASL under AMP.
        logits = strong_logits.float()
        targets = self.pool_pseudo_labels[indices].to(device=logits.device, dtype=logits.dtype)
        mask = self.pool_reliable_mask[indices].to(device=logits.device)
        positive_mask = mask & targets.bool()
        negative_mask = mask & ~targets.bool()
        element_loss = self._element_loss(logits, targets)
        normalizer = max(element_loss.numel(), 1) if self.reduction == "mean" else 1
        pos_loss = (element_loss * positive_mask).sum() / normalizer
        neg_loss = (element_loss * negative_mask).sum() / normalizer
        unsup_loss = pos_loss + neg_loss
        regularizer = logits.sum() * 0.0
        ratio_denominator = max(mask.numel(), 1)
        stats = {
            "util_ratio": mask.sum().float() / ratio_denominator,
            "util_pos_ratio": positive_mask.sum().float() / ratio_denominator,
            "util_neg_ratio": negative_mask.sum().float() / ratio_denominator,
            "util_ignore_ratio": (~mask).sum().float() / ratio_denominator,
            "unsup_pos_loss": pos_loss.detach(),
            "unsup_neg_loss": neg_loss.detach(),
            "pseudo_pos_threshold_mean": self._finite_threshold_mean(self.positive_threshold),
            "pseudo_neg_threshold_mean": self._finite_threshold_mean(self.negative_threshold),
            "pseudo_label_threshold_mean": self._finite_threshold_mean(self.label_threshold),
            "cap_pool_size": logits.new_tensor(self.pool_pseudo_labels.shape[0]),
            "cap_pool_refreshes": self.refresh_count.detach().to(logits.device),
        }
        return unsup_loss, regularizer, {key: value.detach() for key, value in stats.items()}

    def _load_from_state_dict(
        self,
        state_dict: dict[str, Any],
        prefix: str,
        local_metadata: dict[str, Any],
        strict: bool,
        missing_keys: list[str],
        unexpected_keys: list[str],
        error_msgs: list[str],
    ) -> None:
        # Pool size is data-dependent. Resize registered buffers before PyTorch's
        # strict copy, so checkpoints retain the exact frozen labels and masks.
        for name in ("pool_pseudo_labels", "pool_reliable_mask"):
            incoming = state_dict.get(prefix + name)
            if isinstance(incoming, Tensor) and incoming.ndim == 2 and incoming.shape[1] == self.num_classes:
                self._buffers[name] = torch.empty(incoming.shape, dtype=torch.bool, device=self.positive_prior.device)
        super()._load_from_state_dict(state_dict, prefix, local_metadata, strict, missing_keys, unexpected_keys, error_msgs)
