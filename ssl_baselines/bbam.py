"""S2ML2-BBAM: balanced angular loss and whole-pool prototype negatives.

Primary references:
https://proceedings.neurips.cc/paper_files/paper/2024/file/b1762f00cbbcd8dd879ddcea41b04b91-Paper-Conference.pdf
https://github.com/changchunli/SSMLL-BBAM

This independent implementation follows paper Eqs. (4)--(11): warmup with BAM;
epoch-frozen CAP pseudo-labels; whole labeled+unlabeled positive prototypes;
nearest-M negatives followed by uniform sampling of eta*Npositive entries;
EMA positive/negative angular distributions; equal-variance Gaussian angular
transforms inside the supervised and unsupervised loss. It is not BCE renamed.

Integration: refresh_pool must receive full-pool features [N,D], labeled_features
[L,D], and labeled_targets [L,C]. Labeled and unlabeled dataset indices must
reach supervised_loss (features['sample_indices']) and forward(sample_indices).
No minibatch replacement for whole-pool mining is silently made. Prototype and
distribution estimation uses CPU, stable sorting and a private seeded generator
for strict CUDA determinism. All inferred U labels come from CAP, never U truth.

Controlled adaptation: the shared MUSeg split, augmentation, optimizer and EMA
runner are retained; ML-GCN-generated cosine classifiers replace the paper's
plain head (see bbam_model.py). CAP's released rank rule is reused, including
its 0.998 negative-budget cap. M=1000 and distribution EMA momentum=0.9 are
explicit exposed choices, not claims about unpublished reference defaults.
Small-support classes retain previous statistics and use unbalanced BAM until
both signs have >=2 observations. Inference is s*(cos(theta)-m), with the shared
sigmoid decision rule; label-dependent transforms are never used at inference.
"""
import math

import torch
from torch import nn
from torch.nn import functional as F

from .cap import CAPStrategy
from .bbam_model import MODEL_OPTIONS, build_comparison_model


class BBAMStrategy(CAPStrategy):
    requires_features = True
    requires_pool_features = True
    requires_labeled_indices = True
    feature_mode = "pooled"
    regularizer_weight = 0.0

    def __init__(self, num_classes, positive_prior, *, phase="main", refresh_interval=1,
                 cos_norm=20.0, cos_margin=0.4, distribution_momentum=0.9,
                 negative_ratio=5.0, negative_pool_size=1000, init_pos_per=1.0,
                 init_neg_per=1.0, seed=42, eps=1e-6):
        super().__init__(num_classes, positive_prior, refresh_interval=refresh_interval,
                         init_pos_per=init_pos_per, init_neg_per=init_neg_per,
                         unsup_loss="bce", reduction="mean", eps=eps)
        if phase not in {"warmup", "main"}:
            raise ValueError("BBAM phase must be warmup or main")
        if not math.isfinite(cos_norm) or cos_norm <= 0 or not math.isfinite(cos_margin) or not -1 < cos_margin < 1:
            raise ValueError("Invalid BBAM cosine scale or margin")
        if not math.isfinite(distribution_momentum) or not 0 <= distribution_momentum < 1:
            raise ValueError("distribution_momentum must lie in [0, 1)")
        if not math.isfinite(negative_ratio) or negative_ratio < 0:
            raise ValueError("negative_ratio must be finite and nonnegative")
        if isinstance(negative_pool_size, bool) or int(negative_pool_size) != negative_pool_size or negative_pool_size < 1:
            raise ValueError("negative_pool_size must be a positive integer")
        if isinstance(seed, bool) or int(seed) != seed or seed < 0:
            raise ValueError("seed must be a nonnegative integer")
        self.phase, self.cos_norm, self.cos_margin = phase, float(cos_norm), float(cos_margin)
        self.distribution_momentum = float(distribution_momentum)
        self.negative_ratio, self.negative_pool_size, self.seed = float(negative_ratio), int(negative_pool_size), int(seed)
        self.register_buffer("prototypes", torch.empty(num_classes, 0))
        self.register_buffer("prototype_initialized", torch.zeros(num_classes, dtype=torch.bool))
        for name in ("positive_mean", "negative_mean"):
            self.register_buffer(name, torch.full((num_classes,), math.pi / 2))
        for name in ("positive_variance", "negative_variance"):
            self.register_buffer(name, torch.ones(num_classes))
        for name in ("positive_initialized", "negative_initialized"):
            self.register_buffer(name, torch.zeros(num_classes, dtype=torch.bool))
        for name in ("positive_support", "negative_support"):
            self.register_buffer(name, torch.zeros(num_classes, dtype=torch.long))
        self.register_buffer("labeled_negative_mask", torch.empty(0, num_classes, dtype=torch.bool))
        self.register_buffer("unlabeled_negative_mask", torch.empty(0, num_classes, dtype=torch.bool))
        self.register_buffer("distribution_updates", torch.zeros((), dtype=torch.long))

    def needs_pool_refresh(self, step, total_steps):
        return self.phase == "main" and super().needs_pool_refresh(step, total_steps)

    @staticmethod
    def _embedding(features):
        if isinstance(features, dict):
            features = features.get("embedding")
        if not isinstance(features, torch.Tensor) or features.ndim != 2 or not features.is_floating_point():
            raise ValueError("BBAM needs pooled embedding features [N,D]")
        if not torch.isfinite(features).all():
            raise ValueError("Non-finite BBAM features")
        return features

    def _update_prototypes(self, features, positive):
        features = features.detach().cpu().float()
        positive = positive.detach().cpu().bool()
        if self.prototypes.shape[1] == 0:
            self.prototypes = self.prototypes.new_zeros(self.num_classes, features.shape[1])
        if self.prototypes.shape[1] != features.shape[1]:
            raise ValueError("BBAM feature dimension changed")
        for c in range(self.num_classes):
            if positive[:, c].any():
                mean = features[positive[:, c]].mean(0).to(self.prototypes.device)
                if self.prototype_initialized[c]:
                    self.prototypes[c].lerp_(mean, 1 - self.distribution_momentum)
                else:
                    self.prototypes[c].copy_(mean)
                    self.prototype_initialized[c] = True

    def _fit_angles(self, features, positive, negative):
        features = F.normalize(features.detach().cpu().float(), dim=-1, eps=self.eps)
        prototypes = F.normalize(self.prototypes.detach().cpu().float(), dim=-1, eps=self.eps)
        angles = (features @ prototypes.T).clamp(-1 + self.eps, 1 - self.eps).acos()
        for sign, selection in (("positive", positive), ("negative", negative)):
            selection = selection.detach().cpu().bool()
            means, variances = getattr(self, sign + "_mean"), getattr(self, sign + "_variance")
            initialized, support = getattr(self, sign + "_initialized"), getattr(self, sign + "_support")
            for c in range(self.num_classes):
                values = angles[selection[:, c], c]
                support[c] = values.numel()
                if values.numel() < 2 or not self.prototype_initialized[c]:
                    continue
                mean = values.mean().to(means.device)
                variance = values.var(unbiased=True).clamp_min(self.eps).to(variances.device)
                if initialized[c]:
                    means[c].lerp_(mean, 1 - self.distribution_momentum)
                    variances[c].lerp_(variance, 1 - self.distribution_momentum)
                else:
                    means[c].copy_(mean)
                    variances[c].copy_(variance)
                    initialized[c] = True
        self.distribution_updates.add_(1)

    @torch.no_grad()
    def refresh_pool(self, probabilities, targets=None, *, step, total_steps,
                     features=None, labeled_features=None, labeled_targets=None, **kwargs):
        if self.phase != "main":
            raise ValueError("Whole-pool CAP/mining refresh belongs to BBAM main stage")
        u = self._embedding(features).detach().cpu().float()
        l = self._embedding(labeled_features).detach().cpu().float()
        y_l = torch.as_tensor(labeled_targets).detach().cpu().float()
        if y_l.shape != (l.shape[0], self.num_classes) or not torch.isfinite(y_l).all() or ((y_l != 0) & (y_l != 1)).any():
            raise ValueError("labeled_targets must contain only labeled-pool binary annotations")
        if u.shape[0] != probabilities.shape[0] or u.shape[1] != l.shape[1] or not len(l):
            raise ValueError("BBAM whole-pool feature/target lengths must match")
        super().refresh_pool(probabilities, targets=None, step=step, total_steps=total_steps)
        labels_u, reliable_u = self.pool_pseudo_labels.cpu(), self.pool_reliable_mask.cpu()
        positive = torch.cat((y_l.bool(), labels_u & reliable_u))
        negative = torch.cat((~y_l.bool(), ~labels_u & reliable_u))
        all_features = torch.cat((l, u))
        self._update_prototypes(all_features, positive)
        similarity = F.normalize(all_features, dim=-1, eps=self.eps) @ F.normalize(
            self.prototypes.detach().cpu(), dim=-1, eps=self.eps).T
        mined = torch.zeros_like(negative)
        generator = torch.Generator().manual_seed(self.seed + int(self.refresh_count) - 1)
        for c in range(self.num_classes):
            candidates = negative[:, c].nonzero(as_tuple=True)[0]
            count = min(int(self.negative_ratio * int(positive[:, c].sum())), len(candidates), self.negative_pool_size)
            if count == 0 or not self.prototype_initialized[c]:
                continue
            order = torch.argsort(similarity[candidates, c], descending=True, stable=True)
            nearest = candidates[order[:self.negative_pool_size]]
            selected = nearest[torch.randperm(len(nearest), generator=generator)[:count]]
            mined[selected, c] = True
        self.labeled_negative_mask = mined[:len(l)].to(self.positive_prior.device)
        self.unlabeled_negative_mask = mined[len(l):].to(self.positive_prior.device)
        self._fit_angles(all_features, positive, mined)

    def _element_loss(self, logits, targets, features=None, balanced=True):
        if isinstance(features, dict) and isinstance(features.get("cosine"), torch.Tensor):
            cosine = features["cosine"].float()
        else:
            cosine = logits.float() / self.cos_norm + self.cos_margin
        if cosine.shape != targets.shape:
            raise ValueError("BBAM cosine values must match the target matrix")
        if not balanced:
            return F.binary_cross_entropy_with_logits(self.cos_norm * (cosine - self.cos_margin), targets.float(), reduction="none")
        theta = cosine.clamp(-1 + self.eps, 1 - self.eps).acos()
        valid = self.positive_initialized & self.negative_initialized
        common_variance = (self.positive_variance + self.negative_variance) / 2
        positive_scale = (common_variance / self.positive_variance.clamp_min(self.eps)).sqrt()
        negative_scale = (common_variance / self.negative_variance.clamp_min(self.eps)).sqrt()
        scale = torch.where(targets.bool(), positive_scale, negative_scale)
        mean = torch.where(targets.bool(), self.positive_mean, self.negative_mean)
        transformed = scale * theta + (1 - scale) * mean
        # Exact BAM for missing/insufficient statistics; no invented prior.
        balanced_cosine = torch.where(valid, transformed.cos(), cosine)
        return F.binary_cross_entropy_with_logits(self.cos_norm * (balanced_cosine - self.cos_margin), targets.float(), reduction="none")

    @staticmethod
    def _indices(indices, count, pool_size, device):
        if indices is None:
            raise ValueError("BBAM whole-pool negative mining requires dataset sample indices")
        indices = torch.as_tensor(indices, device=device)
        if indices.ndim != 1 or len(indices) != count or indices.dtype == torch.bool or indices.is_floating_point():
            raise ValueError("BBAM sample indices must be an integer vector matching the batch")
        indices = indices.long()
        if ((indices < 0) | (indices >= pool_size)).any():
            raise IndexError("BBAM sample indices lie outside the refreshed pool")
        return indices

    def supervised_loss(self, logits, targets, features, default_loss):
        del default_loss
        embedding = self._embedding(features)
        if self.phase == "warmup":
            with torch.no_grad():
                self._update_prototypes(embedding, targets > 0.5)
                self._fit_angles(embedding, targets > 0.5, targets < 0.5)
            return self._element_loss(logits, targets, features, balanced=False).mean()
        if int(self.last_refresh_step) < 0:
            raise RuntimeError("Refresh all BBAM training pools before the main-stage supervised loss")
        indices = self._indices(features.get("sample_indices") if isinstance(features, dict) else None,
                                len(targets), len(self.labeled_negative_mask), self.labeled_negative_mask.device)
        mask = targets.bool() | self.labeled_negative_mask[indices].to(targets.device)
        return (self._element_loss(logits, targets, features) * mask).mean()

    def forward(self, weak_logits, strong_logits, *, step, total_steps,
                labeled_logits=None, labeled_targets=None, weak_features=None,
                strong_features=None, labeled_weak_features=None, sample_indices=None, **kwargs):
        del step, total_steps, labeled_logits, labeled_targets, weak_features, labeled_weak_features, kwargs
        zero = strong_logits.float().sum() * 0
        if self.phase == "warmup":
            return zero, zero, {"util_ratio": 0.0, "util_pos_ratio": 0.0,
                                "util_neg_ratio": 0.0, "util_ignore_ratio": 1.0,
                                "pseudo_pos_threshold_mean": 0.0, "pseudo_neg_threshold_mean": 0.0}
        if int(self.last_refresh_step) < 0:
            raise RuntimeError("Refresh whole-pool CAP and BBAM statistics before the main stage")
        indices = self._indices(sample_indices, len(strong_logits), len(self.pool_pseudo_labels), self.pool_pseudo_labels.device)
        targets = self.pool_pseudo_labels[indices].to(strong_logits.device)
        positives = targets & self.pool_reliable_mask[indices].to(strong_logits.device)
        negatives = self.unlabeled_negative_mask[indices].to(strong_logits.device)
        elements = self._element_loss(strong_logits, targets.float(), strong_features)
        positive_loss, negative_loss = (elements * positives).mean(), (elements * negatives).mean()
        mask = positives | negatives
        stats = {"util_ratio": mask.float().mean(), "util_pos_ratio": positives.float().mean(),
                 "util_neg_ratio": negatives.float().mean(), "util_ignore_ratio": (~mask).float().mean(),
                 "unsup_pos_loss": positive_loss.detach(), "unsup_neg_loss": negative_loss.detach(),
                 "pseudo_pos_threshold_mean": self._finite_threshold_mean(self.positive_threshold),
                 "pseudo_neg_threshold_mean": self._finite_threshold_mean(self.negative_threshold),
                 "bbam_distribution_updates": self.distribution_updates.float(),
                 "bbam_balanced_classes": (self.positive_initialized & self.negative_initialized).sum().float()}
        return positive_loss + negative_loss, zero, stats

    def warm_start_state(self, state):
        """Transfer warmup prototypes/moments, keeping main CAP caches empty."""
        names = ("prototypes", "prototype_initialized", "positive_mean", "negative_mean",
                 "positive_variance", "negative_variance", "positive_initialized",
                 "negative_initialized", "positive_support", "negative_support", "distribution_updates")
        with torch.no_grad():
            for name in names:
                if name not in state:
                    raise ValueError(f"Missing BBAM warmup statistic: {name}")
                source = state[name].to(self.positive_prior.device)
                if name == "prototypes" and source.ndim == 2 and source.shape[0] == self.num_classes:
                    self.prototypes = source.clone()
                elif source.shape == getattr(self, name).shape:
                    getattr(self, name).copy_(source)
                else:
                    raise ValueError(f"Invalid BBAM warmup statistic shape: {name}")

    def _load_from_state_dict(self, state_dict, prefix, local_metadata, strict,
                              missing_keys, unexpected_keys, error_msgs):
        for name in ("prototypes", "labeled_negative_mask", "unlabeled_negative_mask"):
            source = state_dict.get(prefix + name)
            if isinstance(source, torch.Tensor) and source.ndim == 2 and source.shape[0 if name == "prototypes" else 1] == self.num_classes:
                self._buffers[name] = torch.empty_like(source, device=self.positive_prior.device)
        super()._load_from_state_dict(state_dict, prefix, local_metadata, strict,
                                     missing_keys, unexpected_keys, error_msgs)
