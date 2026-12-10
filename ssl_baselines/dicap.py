"""DiCaP's calibration, abstention and class-wise contrastive objectives.

Reference: Han et al., *DiCaP: Distribution-Calibrated Pseudo-labeling for
Semi-Supervised Multi-Label Learning*, AAAI 2026 / arXiv:2511.20225v2.
Paper: https://arxiv.org/html/2511.20225v2 (Sections 4.1--4.4).
Official implementation (the default branch is ``main1``):
https://github.com/hb-studying/DiCaP/tree/main1
  main.py: update_weight, dynamic_threshold_generate, train
  warm_up.py: train; fine_tune.py: main_worker, train
  lib/utils/helper_DiCaP.py; lib/ML_decoder/loss_UCL.py

This module is an independent MUSeg/ML-GCN adaptation, not a reproduction of
the paper's ResNet-50 + ML-Decoder + ASL benchmark. The shared runner supplies
the supervised BCE loss. The 20-bin global posterior, negative complement,
class-wise mid-range thresholds, abstention and class-wise InfoNCE are retained.
The default monotone histogram smoothing and bin lookup follow the official
large-dataset implementation. Optional linear interpolation follows the paper.
Thresholds use D_sup as specified in paper Eq. (8); the released main.py instead
uses all D_l. Missing positive/negative support retains the previous threshold
rather than taking min/max of an empty set.

Runner contract (essential to correctness):
* Randomly reserve 20% of the *labeled training subset* as D_est before warmup.
  Supervised warmup/main use only D_sup. Treat D_est images as unlabeled and
  concatenate them with D_u, without returning their labels to the SSL loss.
* At each main-stage epoch infer EMA probabilities on D_est and call
  refresh_calibration(P_est, Y_est). Independently infer on D_sup and call
  refresh_thresholds(P_sup, Y_sup). Neither pool is validation/test data.
* Weak views/features come from a detached EMA teacher. Strong features retain
  gradients. Both must have shape [B, C, D], not duplicated image embeddings.
  For ML-GCN, class-conditioned channel contributions (pooled visual feature
  multiplied by its GCN-generated class weight) are a parameter-free adaptation
  of the original ML-Decoder class embeddings. Feature normalization is an
  explicit stabilization choice for this adaptation.
* Warmup contrastive inputs should include both D_sup and D_unsup. Passing only
  unlabeled features is supported but changes the original warmup protocol.
* At main/finetune transitions retain the trained model and restart optimizer,
  scheduler and EMA. Finetune freezes/evaluates the image backbone and supervises
  only D_est; no pseudo-label or contrastive loss is used in that phase.

The runner invokes three fixed-phase strategies and allocates its overall step
budget in the official example's effective ratio 12:28:20
(warmup:main:finetune). Optional ``phase=None`` supports this allocation within
one strategy, but does not perform the runner's data/optimizer transitions.
The paper's original
ASL and different augmentation/optimizer choices must be reported separately
from this controlled BCE/ML-GCN comparison. No hidden unlabeled targets are
accepted by forward or refresh_pool.
"""

from __future__ import annotations

import math
from typing import Dict, Optional, Tuple

import torch
from torch import Tensor, nn
from torch.nn import functional as F


class DiCaPStrategy(nn.Module):
    """Stateful DiCaP strategy; all refreshed statistics are checkpoint buffers.

    Args:
        num_classes: Number of independent binary labels.
        refresh_interval: Main-stage optimizer steps between full calibration
            passes. The runner should set this to its steps per epoch.
        posterior_smoothing: ``monotone`` reproduces official non-VOC smoothing;
            ``none`` retains empirical bin rates (Eq. 6).
        weight_interpolation: ``bin`` matches official main.py. ``linear``
            interpolates adjacent bin centres with convex, normalized weights.
        normalize_features: Normalize the ML-GCN channel-contribution features
            before InfoNCE; the original ML-Decoder applies LayerNorm internally.
    """

    requires_features = True
    estimation_fraction = 0.2
    split_seed = 1
    citation = (
        "Bo Han et al. DiCaP: Distribution-Calibrated Pseudo-labeling for "
        "Semi-Supervised Multi-Label Learning. AAAI, 2026. "
        "https://arxiv.org/abs/2511.20225"
    )

    def __init__(
        self,
        num_classes: int,
        *,
        phase: Optional[str] = "main",
        total_steps: Optional[int] = None,
        steps_per_epoch: int = 1,
        num_bins: int = 20,
        temperature: float = 0.1,
        warmup_fraction: float = 0.2,
        finetune_fraction: float = 1.0 / 3.0,
        warmup_contrastive_weight: float = 0.1,
        main_contrastive_weight: float = 1.0,
        refresh_interval: Optional[int] = None,
        posterior_smoothing: str = "monotone",
        weight_interpolation: str = "bin",
        normalize_features: bool = True,
        contrastive_chunk_size: int = 256,
    ) -> None:
        super().__init__()
        if isinstance(num_classes, bool) or int(num_classes) != num_classes or num_classes < 1:
            raise ValueError("num_classes must be a positive integer")
        if isinstance(num_bins, bool) or int(num_bins) != num_bins or num_bins < 2:
            raise ValueError("num_bins must be an integer >= 2")
        if not math.isfinite(temperature) or temperature <= 0:
            raise ValueError("temperature must be finite and positive")
        if not (0 < warmup_fraction < 1 and 0 < finetune_fraction < 1
                and warmup_fraction + finetune_fraction < 1):
            raise ValueError("warmup, main and finetune must each have a positive fraction")
        if not all(math.isfinite(x) and x >= 0 for x in
                   (warmup_contrastive_weight, main_contrastive_weight)):
            raise ValueError("contrastive weights must be finite and non-negative")
        if phase not in {None, "warmup", "main", "finetune"}:
            raise ValueError("phase must be warmup/main/finetune or None")
        if total_steps is not None and (int(total_steps) != total_steps or total_steps < 1):
            raise ValueError("total_steps must be a positive integer")
        if int(steps_per_epoch) != steps_per_epoch or steps_per_epoch < 1:
            raise ValueError("steps_per_epoch must be a positive integer")
        if refresh_interval is None:
            refresh_interval = int(steps_per_epoch)
        if int(refresh_interval) != refresh_interval or refresh_interval < 1:
            raise ValueError("refresh_interval must be a positive integer")
        if int(contrastive_chunk_size) != contrastive_chunk_size or contrastive_chunk_size < 1:
            raise ValueError("contrastive_chunk_size must be a positive integer")
        if posterior_smoothing not in {"none", "monotone"}:
            raise ValueError("posterior_smoothing must be 'none' or 'monotone'")
        if weight_interpolation not in {"bin", "linear"}:
            raise ValueError("weight_interpolation must be 'bin' or 'linear'")
        self.num_classes = int(num_classes)
        self.phase = phase
        self._active_phase = phase or "warmup"
        self.total_steps = total_steps
        self.steps_per_epoch = int(steps_per_epoch)
        self.num_bins = int(num_bins)
        self.temperature = float(temperature)
        self.warmup_fraction = float(warmup_fraction)
        self.finetune_fraction = float(finetune_fraction)
        self.warmup_contrastive_weight = float(warmup_contrastive_weight)
        self.main_contrastive_weight = float(main_contrastive_weight)
        self.refresh_interval = int(refresh_interval)
        self.posterior_smoothing = posterior_smoothing
        self.weight_interpolation = weight_interpolation
        self.normalize_features = bool(normalize_features)
        self.contrastive_chunk_size = int(contrastive_chunk_size)
        self.register_buffer("bin_edges", torch.linspace(0, 1, self.num_bins + 1))
        self.register_buffer("positive_posterior", torch.zeros(self.num_bins))
        self.register_buffer("bin_counts", torch.zeros(self.num_bins))
        self.register_buffer("positive_thresholds", torch.full((self.num_classes,), 0.5))
        self.register_buffer("negative_thresholds", torch.full((self.num_classes,), 0.5))
        self.register_buffer("positive_support", torch.zeros(self.num_classes, dtype=torch.long))
        self.register_buffer("negative_support", torch.zeros(self.num_classes, dtype=torch.long))
        self.register_buffer("calibration_step", torch.tensor(-1, dtype=torch.long))
        self.register_buffer("threshold_step", torch.tensor(-1, dtype=torch.long))

    @property
    def regularizer_weight(self) -> float:
        """The runner multiplies the raw contrastive loss exactly once."""
        if self._active_phase == "warmup":
            return self.warmup_contrastive_weight
        return self.main_contrastive_weight if self._active_phase == "main" else 0.0

    def stage_boundaries(self, total_steps: int) -> Tuple[int, int]:
        """Return exclusive warmup end and inclusive finetune start.

        At least one optimizer step is reserved for every phase, including
        small integration runs. A budget shorter than three steps is invalid.
        """
        if isinstance(total_steps, bool) or int(total_steps) != total_steps or total_steps < 3:
            raise ValueError("DiCaP requires at least 3 total steps for its 3 stages")
        warmup = max(1, min(total_steps - 2, int(total_steps * self.warmup_fraction)))
        finetune = max(1, min(total_steps - warmup - 1,
                              int(total_steps * self.finetune_fraction)))
        return warmup, total_steps - finetune

    def stage(self, step: int, total_steps: int) -> str:
        if isinstance(total_steps, bool) or int(total_steps) != total_steps or total_steps < 1:
            raise ValueError("total_steps must be a positive integer")
        if step < 0 or step >= total_steps:
            raise ValueError("step must be in [0, total_steps)")
        if self.phase is not None:
            return self.phase
        warmup_end, finetune_start = self.stage_boundaries(total_steps)
        return "warmup" if step < warmup_end else ("main" if step < finetune_start else "finetune")

    def needs_calibration_refresh(self, step: int, total_steps: int) -> bool:
        if self.stage(step, total_steps) != "main":
            return False
        return int(self.calibration_step) < 0 or step - int(self.calibration_step) >= self.refresh_interval

    def needs_threshold_refresh(self, step: int, total_steps: int) -> bool:
        if self.stage(step, total_steps) != "main":
            return False
        return int(self.threshold_step) < 0 or step - int(self.threshold_step) >= self.refresh_interval

    def needs_pool_refresh(self, step: int, total_steps: int) -> bool:
        """DiCaP calibrates on held-out labeled training data, not D_u targets."""
        self.stage(step, total_steps)
        return False

    def refresh_pool(self, probabilities: Tensor, targets: Optional[Tensor] = None,
                     *, step: int, total_steps: int) -> None:
        if targets is not None:
            raise ValueError("DiCaP must never use true unlabeled-pool targets")
        self.stage(step, total_steps)

    def _validate_probabilities(self, probabilities: Tensor,
                                targets: Optional[Tensor] = None, *,
                                device: Optional[torch.device] = None) -> Tuple[Tensor, Optional[Tensor]]:
        p = torch.as_tensor(probabilities).detach().to(
            self.bin_edges.device if device is None else device, torch.float32)
        if p.ndim != 2 or p.shape[0] == 0 or p.shape[1] != self.num_classes:
            raise ValueError(f"expected non-empty [N, {self.num_classes}] probabilities")
        if not torch.isfinite(p).all() or (p < 0).any() or (p > 1).any():
            raise ValueError("probabilities must be finite and in [0, 1]")
        y = None
        if targets is not None:
            y = torch.as_tensor(targets).detach().to(p.device, torch.float32)
            if y.shape != p.shape or not torch.isfinite(y).all() or ((y != 0) & (y != 1)).any():
                raise ValueError("targets must be a matching binary multi-label matrix")
        return p, y

    @staticmethod
    def _smooth_posterior(rates: Tensor) -> Tensor:
        """Official non-VOC neighbor smoothing followed by monotone repair."""
        original = rates.clone()
        repaired = rates.clone()
        n = rates.numel()
        if n >= 3:
            for i in range(1, n - 1):
                if original[i] == 1:
                    repaired[i] = (original[i - 1] + original[i + 1]) / 2
            for i in range(3, n - 1):
                if original[i] == 0:
                    repaired[i] = (original[i - 1] + original[i + 1]) / 2
            smooth = repaired.clone()
            smooth[1:-1] = (repaired[:-2] + repaired[1:-1] + repaired[2:]) / 3
        else:
            smooth = repaired
        # Reverse cumulative minimum matches helper_DiCaP.smooth_for_large_dataset.
        smooth = torch.flip(torch.cummin(torch.flip(smooth, (0,)), dim=0).values, (0,))
        smooth[-1] = original[-1]
        return smooth.clamp(0, 1)

    @torch.no_grad()
    def refresh_calibration(self, probabilities: Tensor, targets: Tensor,
                            *, step: int, total_steps: int) -> None:
        """Estimate global P(y=1 | confidence bin) using D_est exclusively."""
        if self.stage(step, total_steps) != "main":
            raise ValueError("refresh calibration only during DiCaP's main stage")
        # CUDA's weighted bincount uses atomic additions and is rejected by
        # torch.use_deterministic_algorithms(True). Calibration is detached and
        # only has K=20 output bins, so build the entire histogram on CPU then
        # copy the resulting statistics to their registered buffer device.
        p, y = self._validate_probabilities(probabilities, targets, device=torch.device("cpu"))
        # Include exact p=1 in the final bin rather than silently dropping it.
        indices = (p.flatten() * self.num_bins).long().clamp(max=self.num_bins - 1)
        counts = torch.bincount(indices, minlength=self.num_bins).to(p.dtype)
        positives = torch.bincount(indices, weights=y.flatten(), minlength=self.num_bins)
        rates = positives / counts.clamp_min(1)
        if self.posterior_smoothing == "monotone":
            rates = self._smooth_posterior(rates)
        self.positive_posterior.copy_(rates)
        self.bin_counts.copy_(counts)
        self.calibration_step.fill_(int(step))

    @torch.no_grad()
    def refresh_thresholds(self, probabilities: Tensor, targets: Tensor,
                           *, step: int, total_steps: int) -> None:
        """Derive class-wise positive/negative mid-ranges on D_sup (paper Eq.8)."""
        if self.stage(step, total_steps) != "main":
            raise ValueError("refresh thresholds only during DiCaP's main stage")
        p, y = self._validate_probabilities(probabilities, targets)
        for c in range(self.num_classes):
            pos = p[:, c][y[:, c] == 1]
            neg = p[:, c][y[:, c] == 0]
            self.positive_support[c] = pos.numel()
            self.negative_support[c] = neg.numel()
            if pos.numel():
                self.positive_thresholds[c] = (pos.min() + pos.max()) / 2
            if neg.numel():
                self.negative_thresholds[c] = (neg.min() + neg.max()) / 2
        self.threshold_step.fill_(int(step))

    def posterior_weights(self, probabilities: Tensor) -> Tensor:
        """Return calibrated positive-label correctness (negative is 1 minus it)."""
        if self.weight_interpolation == "bin":
            # searchsorted(left)-1 is the released main.py's boundary convention.
            i = torch.searchsorted(self.bin_edges, probabilities.contiguous(), right=False) - 1
            return self.positive_posterior[i.clamp(0, self.num_bins - 1)]
        position = (probabilities * self.num_bins - 0.5).clamp(0, self.num_bins - 1)
        left = position.long()
        right = (left + 1).clamp_max(self.num_bins - 1)
        alpha = position - left
        return (1 - alpha) * self.positive_posterior[left] + alpha * self.positive_posterior[right]

    def _features(self, weak: Optional[Tensor], strong: Optional[Tensor],
                  batch_size: int) -> Tuple[Tensor, Tensor]:
        if weak is None or strong is None:
            raise ValueError("DiCaP requires weak/strong class-wise features [B, C, D]")
        if weak.ndim != 3 or weak.shape != strong.shape or weak.shape[1] != self.num_classes:
            raise ValueError("DiCaP features must be matching [B, num_classes, feature_dim] tensors")
        if weak.shape[0] < batch_size or weak.shape[2] < 1:
            raise ValueError("DiCaP feature batch is shorter than the unlabeled batch")
        weak, strong = weak.detach().float(), strong.float()
        if not torch.isfinite(weak).all() or not torch.isfinite(strong).all():
            raise ValueError("DiCaP features must be finite")
        if self.normalize_features:
            weak, strong = F.normalize(weak, dim=-1), F.normalize(strong, dim=-1)
        return weak, strong

    def _cross_view_nce(self, query: Tensor, key: Tensor) -> Tensor:
        """Cross-view InfoNCE with all selected elements as negatives.

        Row chunking bounds memory without sampling or detaching student keys.
        This is the released loss_UCL.py objective, not pseudo-label BCE.
        """
        n = query.shape[0]
        if n < 2:
            return (query.sum() + key.sum()) * 0
        loss = query.new_zeros(())
        for start in range(0, n, self.contrastive_chunk_size):
            stop = min(n, start + self.contrastive_chunk_size)
            similarities = (query[start:stop] @ key.T) / self.temperature
            matching = torch.arange(start, stop, device=query.device)
            loss = loss + F.cross_entropy(similarities, matching, reduction="sum")
        return loss / n

    def forward(
        self, weak_logits: Tensor, strong_logits: Tensor, *, step: int,
        total_steps: int, labeled_logits: Optional[Tensor] = None,
        labeled_targets: Optional[Tensor] = None,
        weak_features: Optional[Tensor] = None,
        strong_features: Optional[Tensor] = None,
        labeled_weak_features: Optional[Tensor] = None,
        labeled_strong_features: Optional[Tensor] = None,
        sample_indices: Optional[Tensor] = None,
        **kwargs,
    ) -> Tuple[Tensor, Tensor, Dict[str, float]]:
        """Return weighted pseudo-BCE, contrastive regularizer and scalar stats.

        In warmup, features may contain [D_sup, D_unsup] together. In main,
        features must correspond exactly to the unlabeled logits. Finetune
        returns zeros, leaving supervised D_est BCE to the shared runner.
        ``labeled_targets`` are deliberately not used for online calibration.
        """
        phase = self.stage(step, total_steps)
        self._active_phase = phase
        if weak_logits.ndim != 2 or weak_logits.shape != strong_logits.shape:
            raise ValueError("weak/strong logits must be matching [B, C] tensors")
        if weak_logits.shape[1] != self.num_classes or weak_logits.shape[0] == 0:
            raise ValueError("incorrect or empty DiCaP logits shape")
        zero = strong_logits.float().sum() * 0
        stats = {"stage": float({"warmup": 0, "main": 1, "finetune": 2}[phase]),
                 "mask_rate": 0.0, "positive_rate": 0.0, "negative_rate": 0.0,
                 "ambiguous_rate": 1.0, "mean_weight": 0.0,
                 "util_ratio": 0.0, "util_pos_ratio": 0.0,
                 "util_neg_ratio": 0.0, "util_ignore_ratio": 1.0,
                 "pseudo_pos_threshold_mean": self.positive_thresholds.mean().item(),
                 "pseudo_neg_threshold_mean": self.negative_thresholds.mean().item(),
                 "unsup_pos_loss": 0.0, "unsup_neg_loss": 0.0}
        if phase == "finetune":
            return zero, zero, stats
        weak, strong = self._features(weak_features, strong_features, weak_logits.shape[0])
        if phase == "warmup":
            if (labeled_weak_features is None) != (labeled_strong_features is None):
                raise ValueError("both labeled weak and strong features must be provided together")
            if labeled_weak_features is not None:
                lw, ls = self._features(labeled_weak_features, labeled_strong_features, 0)
                weak, strong = torch.cat((lw, weak)), torch.cat((ls, strong))
            regularizer = self._cross_view_nce(weak.flatten(0, 1), strong.flatten(0, 1))
            return zero, regularizer, stats
        if int(self.calibration_step) < 0 or int(self.threshold_step) < 0:
            raise RuntimeError("Refresh D_est posterior and D_sup thresholds before the main stage")
        if weak.shape[0] != weak_logits.shape[0]:
            raise ValueError("main-stage DiCaP features must align exactly with unlabeled logits")
        p = weak_logits.detach().float().sigmoid()
        # Official code uses a 0.5 guard so crossing mid-range thresholds cannot
        # assign both signs. An exact tie at 0.5 is left ambiguous here.
        positive = (p > 0.5) & (p >= self.positive_thresholds)
        negative = (p < 0.5) & (p <= self.negative_thresholds)
        confident = positive | negative
        ambiguous = ~confident
        positive_weights = self.posterior_weights(p)
        weights = torch.where(positive, positive_weights, 1 - positive_weights)
        losses = F.binary_cross_entropy_with_logits(strong_logits.float(), positive.float(), reduction="none")
        # Unweighted selected-element normalization preserves calibrated
        # correctness weights' absolute reliability meaning (paper Eq.10).
        denominator = confident.sum().clamp_min(1)
        positive_loss = (losses * weights * positive).sum() / denominator
        negative_loss = (losses * weights * negative).sum() / denominator
        unsupervised = positive_loss + negative_loss
        q, k = weak[ambiguous], strong[ambiguous]
        regularizer = self._cross_view_nce(q, k) + self._cross_view_nce(k, q)
        stats.update({"mask_rate": confident.float().mean().item(),
                      "positive_rate": positive.float().mean().item(),
                      "negative_rate": negative.float().mean().item(),
                      "ambiguous_rate": ambiguous.float().mean().item(),
                      "mean_weight": (weights * confident).sum().item() / max(1, confident.sum().item()),
                      "tau_positive": self.positive_thresholds.mean().item(),
                      "tau_negative": self.negative_thresholds.mean().item(),
                      "calibration_elements": self.bin_counts.sum().item()})
        stats.update({"util_ratio": stats["mask_rate"],
                      "util_pos_ratio": stats["positive_rate"],
                      "util_neg_ratio": stats["negative_rate"],
                      "util_ignore_ratio": stats["ambiguous_rate"],
                      "pseudo_pos_threshold_mean": stats["tau_positive"],
                      "pseudo_neg_threshold_mean": stats["tau_negative"],
                      "unsup_pos_loss": positive_loss.item(),
                      "unsup_neg_loss": negative_loss.item()})
        return unsupervised, regularizer, stats
