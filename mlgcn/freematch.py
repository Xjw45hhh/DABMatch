# -*- coding: utf-8 -*-
"""
FreeMatch (Microsoft Semi-supervised-learning / USB) adapted to multi-label classification.

References:
  - FreeMatch: https://github.com/microsoft/Semi-supervised-learning.git  (semilearn.algorithms.freematch)
  - CAP (NeurIPS 2023): https://arxiv.org/abs/2305.02795 (class-wise positive/negative selection)
  - Adapted from the prior working implementation in
    D:\\freematch_mlgcn\\semilearn\\algorithms\\freematch_mlgcn\\.

What FreeMatch does and how it is adapted for multi-label
----------------------------------------------------------
  1. Two thresholds per class select positive and negative pseudo-labels separately.
     The interval between the thresholds is ignored. Training uses CAP-inspired
     labeled-frequency quantiles, estimated from a bounded recent-score queue.
  2. Pseudo-labels are generated on a weakly-augmented unlabeled view (via an EMA teacher by
     default) and enforced on a strongly-augmented view with a masked consistency loss.
  3. An entropy regularizer (confidence + fairness terms) sharpens model prediction and prevents
     collapse toward a few dominant classes.

This module is framework-agnostic: it exposes a ``FreeMatchMultiLabel`` class with a
``train_step``, ``evaluate``, ``update`` (EMA), and ``state_dict``. It does not depend on the
semilearn framework, so it is easy to run on a small (4 GB) GPU with a standalone train.py.
"""
import copy
from collections.abc import Mapping
from numbers import Integral, Real

import numpy as np
import torch
import torch.nn as nn

from .metrics import compute_logit_stats, compute_metrics
from .pseudo_label import DualThresholdSelector


def entropy_loss(mask, logits_s, prob_model, label_hist, fairness_weight=0.15,
                 class_weight_max=20.0, loss_clamp=10.0):
    """
    Multi-label entropy regularizer (FreeMatch) — confidence + fairness terms.

    Keep [B, C] until the masked per-class means are computed. Classes without
    selected entries are excluded from the relative-distribution fairness term.
    All computation is forced to float32 for AMP stability.
    """
    logits_s = logits_s.float()
    mask = mask.to(device=logits_s.device, dtype=torch.bool)
    if logits_s.ndim != 2 or mask.shape != logits_s.shape:
        raise ValueError("mask and logits_s must have the same [B, C] shape")

    prob_model = prob_model.detach().to(device=logits_s.device, dtype=torch.float32).reshape(-1)
    label_hist = label_hist.detach().to(device=logits_s.device, dtype=torch.float32).reshape(-1)
    if prob_model.numel() != logits_s.shape[1] or label_hist.numel() != logits_s.shape[1]:
        raise ValueError("prob_model and label_hist must have one value per class")

    mask_f = mask.float()                            # [B, C]
    class_count = mask_f.sum(dim=0)                 # [C]
    valid_class = class_count > 0                   # [C]
    if not valid_class.any():
        return logits_s.sum() * 0.0

    prob_s = torch.sigmoid(logits_s)
    prob_s = torch.clamp(prob_s, 1e-7, 1 - 1e-7)

    # 1) Confidence: average only the selected sample-class entries.
    binary_entropy = -(prob_s * torch.log(prob_s) + (1 - prob_s) * torch.log(1 - prob_s))
    confidence_loss = (binary_entropy * mask_f).sum() / mask_f.sum().clamp_min(1.0)

    # 2) Fairness: aggregate over B, retaining a separate statistic for each class.
    hist_s = (prob_s * mask_f).sum(dim=0) / class_count.clamp_min(1.0)  # [C]
    hist_s = hist_s[valid_class]
    prob_model = prob_model[valid_class]
    label_hist = label_hist[valid_class].clamp_min(1e-7)

    class_weight = (1.0 / label_hist).clamp(max=class_weight_max)  # capped so rare classes do not dominate
    class_weight = class_weight / class_weight.sum().clamp_min(1e-7)

    hist_s_norm = hist_s / hist_s.sum().clamp_min(1e-7)
    hist_s_norm = hist_s_norm.clamp(min=1e-7)
    prob_model_norm = prob_model / prob_model.sum().clamp_min(1e-7)
    prob_model_norm = prob_model_norm.clamp(min=1e-7)

    fairness_loss = -(class_weight * prob_model_norm * torch.log(hist_s_norm)).sum()

    loss = confidence_loss + fairness_weight * fairness_loss
    return torch.clamp(loss, 0.0, loss_clamp)


class FreeMatchMultiLabel:
    """Self-contained FreeMatch + multi-label trainer (student + EMA teacher)."""

    def __init__(self, model, num_classes, criterion, consistency_criterion, loss_type="asl",
                 T=0.5, hard_label=False, ema_p=0.999, ema_m=0.999, use_ema_teacher=True,
                 use_quantile=True, clip_thresh=True, time_p_init=0.3,
                 lambda_u=1.0, lambda_e=0.02, use_class_balancing=True,
                 asl_warmup_ratio=0.03, label_counts=None, cb_beta=0.999,
                 thresh_q=0.7, thresh_mod_min=0.15, thresh_lo=0.15, thresh_hi=0.85,
                 clip_lo=0.4, clip_hi=0.90,
                 conf_pow=2.0, unsup_class_balance=True,
                 fairness_weight=0.15, fairness_class_weight_max=20.0,
                 device="cuda", use_amp=False, logger=print,
                 pseudo_threshold_mode="fixed", pseudo_pos_threshold=0.95,
                 pseudo_neg_threshold=0.05, pseudo_pos_fraction=0.5,
                 pseudo_neg_fraction=0.5, pseudo_queue_size=2048, labeled_size=None,
                 pseudo_pos_threshold_by_class=None, pseudo_pos_fraction_by_class=None,
                 sup_pos_loss_multiplier_by_class=None,
                 pseudo_neg_threshold_by_class=None, pseudo_neg_fraction_by_class=None,
                 sup_hard_neg_loss_multiplier_by_class=None,
                 sup_hard_neg_topk=2, sup_hard_neg_min_prob=0.5,
                 unsup_pos_neg_balance=True):
        self.model = model
        self.ema_model = copy.deepcopy(model)
        self.num_classes = num_classes
        self.criterion = criterion
        self.consistency_criterion = consistency_criterion

        # ==============================
        # 新增
        # ==============================
        self.loss_type = str(loss_type).lower()
        if self.loss_type not in ("asl", "bce"):
            raise ValueError(
                f"Unsupported loss_type={loss_type}. Expected 'asl' or 'bce'."
            )

        self.T = T
        if not np.isfinite(T) or T <= 0:
            raise ValueError("pseudo-label temperature T must be finite and positive")
        if not np.isfinite(conf_pow) or conf_pow < 0:
            raise ValueError("conf_pow must be finite and non-negative")
        self.use_hard_label = hard_label
        self.ema_p = ema_p  # threshold EMA momentum
        self.ema_m = ema_m  # weight EMA momentum
        self.use_ema_teacher = use_ema_teacher
        self.use_quantile = use_quantile
        self.clip_thresh = clip_thresh

        # Legacy FreeMatch statistics remain for entropy regularization and old
        # checkpoints. They no longer decide which pseudo-label entries are used.
        self.thresh_q = thresh_q  # quantile of unlabeled probs used to update time_p
        self.thresh_mod_min = thresh_mod_min
        self.thresh_lo = thresh_lo
        self.thresh_hi = thresh_hi
        self.clip_lo = clip_lo  # clamp bounds applied to time_p when clip_thresh=True
        self.clip_hi = clip_hi
        # ---- P1-2: confidence-soft-weighted unsupervised consistency loss ----
        self.conf_pow = conf_pow  # 0 => plain binary mask (old behaviour)
        self.unsup_class_balance = unsup_class_balance  # tail-aware re-weighting of pseudo-labels
        self.unsup_pos_neg_balance = unsup_pos_neg_balance  # False => pool both signs
        # ---- P1-3: strengthened entropy fairness term ----
        self.fairness_weight = fairness_weight
        self.fairness_class_weight_max = fairness_class_weight_max

        self.lambda_u = lambda_u
        self.lambda_e = lambda_e
        self.use_class_balancing = use_class_balancing
        self.cb_beta = cb_beta
        # True per-class positive counts of the *labeled* pool (not the model-estimated
        # ``label_hist``) — used for effective-number class balancing so that rare classes get a
        # large, stable re-balancing weight instead of tracking the model's own long-tail bias.
        if label_counts is not None:
            self.label_counts = torch.as_tensor(label_counts, dtype=torch.float32, device=device)
        else:
            self.label_counts = torch.ones((num_classes,), dtype=torch.float32, device=device)
        self.asl_warmup_ratio = asl_warmup_ratio
        self.device = device
        self._sup_pos_loss_multipliers = self._build_sup_pos_loss_multipliers(
            sup_pos_loss_multiplier_by_class
        )
        if (isinstance(sup_hard_neg_topk, bool)
                or not isinstance(sup_hard_neg_topk, Integral) or sup_hard_neg_topk < 1):
            raise ValueError("sup_hard_neg_topk must be a positive integer")
        if (isinstance(sup_hard_neg_min_prob, bool)
                or not isinstance(sup_hard_neg_min_prob, Real)
                or not 0.0 <= sup_hard_neg_min_prob <= 1.0):
            raise ValueError("sup_hard_neg_min_prob must be finite and in [0, 1]")
        self.sup_hard_neg_topk = int(sup_hard_neg_topk)
        self.sup_hard_neg_min_prob = float(sup_hard_neg_min_prob)
        self._sup_hard_neg_loss_multipliers = self._build_sup_hard_neg_loss_multipliers(
            sup_hard_neg_loss_multiplier_by_class
        )
        self._last_sup_hard_neg_count = 0
        self.use_amp = use_amp
        self.log = logger

        # AMP autocast context manager (torch 2.x API).
        self.amp_cm = torch.amp.autocast(device_type="cuda", enabled=use_amp)

        # FreeMatch running statistics (per class).
        self.p_model = torch.full((num_classes,), 0.5, device=device)
        self.label_hist = torch.full((num_classes,), 1.0 / num_classes, device=device)
        self.time_p = torch.tensor(time_p_init, device=device)
        self.it = 0

        positive_prior = None
        if labeled_size is not None:
            if label_counts is None or labeled_size <= 0:
                raise ValueError("labeled_size must be positive and accompanied by label_counts")
            positive_prior = self.label_counts / float(labeled_size)
        self.pseudo_selector = DualThresholdSelector(
            num_classes, mode=pseudo_threshold_mode,
            positive_threshold=pseudo_pos_threshold, negative_threshold=pseudo_neg_threshold,
            positive_fraction=pseudo_pos_fraction, negative_fraction=pseudo_neg_fraction,
            positive_prior=positive_prior, queue_size=pseudo_queue_size, device=device,
            positive_threshold_by_class=pseudo_pos_threshold_by_class,
            positive_fraction_by_class=pseudo_pos_fraction_by_class,
            negative_threshold_by_class=pseudo_neg_threshold_by_class,
            negative_fraction_by_class=pseudo_neg_fraction_by_class,
        )

    # ------------------------------------------------------------------ utils
    def _to_device(self, *tensors):
        return [t.to(self.device) for t in tensors]

    def _update_loss_schedule(self):
        """
        Update loss-specific training schedule.
        ASL:
            progressively enables gamma / clipping
            during the first asl_warmup_ratio of training.
        BCE:
            no warmup is required.
        """

        if self.loss_type != "asl":
            return

        if not hasattr(self.criterion, "set_progress"):
            return

        warmup_iters = max(1, int(self.num_train_iter * self.asl_warmup_ratio))
        progress = min(1.0,self.it / warmup_iters)
        self.criterion.set_progress(progress)

    def _per_class_threshold(self):
        """Compatibility accessor for the positive half of the new thresholds."""
        return self.pseudo_selector.thresholds()[0]

    def _per_class_thresholds(self):
        return self.pseudo_selector.thresholds()

    @torch.no_grad()
    def _update_threshold(self, probs_ulb):
        """Update the dual-threshold score queue and legacy entropy statistics."""
        self.pseudo_selector.update(probs_ulb)
        max_probs = probs_ulb.max(dim=-1)[0]
        if self.use_quantile:
            flat = probs_ulb.flatten().float()
            q = torch.quantile(flat, self.thresh_q)
        else:
            q = torch.quantile(max_probs.float(), self.thresh_q)
        self.time_p = self.time_p * self.ema_p + (1 - self.ema_p) * q
        if self.clip_thresh:
            self.time_p = torch.clamp(self.time_p, self.clip_lo, self.clip_hi)

        self.p_model = self.p_model * self.ema_p + (1 - self.ema_p) * probs_ulb.float().mean(dim=0)

        pos_count = (probs_ulb > 0.5).sum(dim=0).to(self.p_model.dtype)
        pos_sum = pos_count.sum()
        if pos_sum > 0:
            self.label_hist = self.label_hist * self.ema_p + (1 - self.ema_p) * (pos_count / pos_sum)

    def _ema_update(self):
        """Exponential moving average of the student weights into the teacher."""
        with torch.no_grad():
            for p, tp in zip(self.model.parameters(), self.ema_model.parameters()):
                tp.mul_(self.ema_m).add_(p.detach(), alpha=1 - self.ema_m)
            for bp, tbp in zip(self.model.buffers(), self.ema_model.buffers()):
                tbp.copy_(bp)

    # ------------------------------------------------------------------ train
    def _class_balancing_weight(self):
        """Effective-number (class-balanced) per-class weight from the *labeled* class counts.

        ``label_counts[c]`` = number of labeled images containing class c. Using the effective
        number ``(1-beta)/(1-beta^{n_c})`` (Cui et al., CVPR 2019) gives rare classes a much larger
        weight than the old linear ``1/n`` term capped at 5.0. Weights are mean-normalised and then
        clamped (0.05..20) so no single class dominates a batch.
        根据有标签数据中每个类别的出现次数，计算每个类别的平衡权重，返回形状为 [C] 的向量。
        """
        counts = self.label_counts.clamp(min=1.0)
        beta = float(self.cb_beta)
        beta_t = torch.tensor(beta, device=counts.device)
        en = (1.0 - beta_t.pow(counts)) / (1.0 - beta + 1e-7)  # effective number E_n
        w = 1.0 / en.clamp(min=1e-7)  # class-balanced weight = 1 / E_n
        w = w / (w.mean().clamp(min=1e-7))
        return w.clamp(0.05, 20.0)

    def _loss_matrix(self, logits, targets):
        """Evaluate the configured hard-label loss and validate its [B, C] contract."""
        per_elem = self.criterion(logits, targets)
        if per_elem.ndim == 0:
            raise RuntimeError(
                "Supervised criterion returned a scalar. FreeMatch requires "
                "reduction='none' so that the loss shape is [B, C]."
            )
        if per_elem.shape != targets.shape:
            raise RuntimeError(
                f"Loss shape mismatch: loss={tuple(per_elem.shape)}, "
                f"target={tuple(targets.shape)}"
            )
        return per_elem

    def _target_weight(self, targets):
        """
        Return per-entry effective-number weights for one hard target matrix.
        为每个样本-类别对生成权重，形状 [B, C]
        只有正类会被类别平衡加权，负类权重始终为 1
        若不做类别平衡,直接返回全 1 矩阵
        """
        if not self.use_class_balancing:
            return torch.ones_like(targets)
        with torch.no_grad():
            class_weight = self._class_balancing_weight().to(targets.device)
            return torch.where(
                targets > 0.5,
                class_weight.unsqueeze(0),
                torch.ones((), device=targets.device, dtype=targets.dtype),
            )

    def _build_sup_pos_loss_multipliers(self, overrides):
        if overrides is None:
            return None
        if not isinstance(overrides, Mapping):
            raise ValueError("sup_pos_loss_multiplier_by_class must map class IDs to multipliers")
        multipliers = [1.0] * self.num_classes
        max_multiplier = torch.finfo(torch.float32).max
        for class_id, value in overrides.items():
            if (isinstance(class_id, bool) or not isinstance(class_id, Integral)
                    or not 0 <= class_id < self.num_classes):
                raise ValueError(f"sup_pos_loss_multiplier_by_class has invalid class ID: {class_id!r}")
            if (isinstance(value, bool) or not isinstance(value, Real)
                    or not 0 <= value <= max_multiplier):
                raise ValueError(
                    f"sup_pos_loss_multiplier_by_class[{class_id}] must be finite and nonnegative in float32"
                )
            multipliers[class_id] = float(value)
        if all(value == 1.0 for value in multipliers):
            return None
        return torch.tensor(multipliers, dtype=torch.float32, device=self.device)

    def _build_sup_hard_neg_loss_multipliers(self, overrides):
        """Validate extra multipliers for mined ground-truth negatives only."""
        if overrides is None:
            return {}
        option = "sup_hard_neg_loss_multiplier_by_class"
        if not isinstance(overrides, Mapping):
            raise ValueError(f"{option} must map class IDs to multipliers")
        multipliers = {}
        for class_id, value in overrides.items():
            if (isinstance(class_id, bool) or not isinstance(class_id, Integral)
                    or not 0 <= class_id < self.num_classes):
                raise ValueError(f"{option} has invalid class ID: {class_id!r}")
            if (isinstance(value, bool) or not isinstance(value, Real)
                    or not 1.0 <= value <= torch.finfo(torch.float32).max):
                raise ValueError(f"{option}[{class_id}] must be finite and >= 1 in float32")
            if value > 1.0:
                multipliers[int(class_id)] = float(value)
        return multipliers

    @torch.no_grad()
    def _supervised_hard_negative_multipliers(self, logits, targets):
        """Mine at most K entries per configured class in this labeled batch.

        Scores are detached student logits. Only exact ground-truth zeros
        reaching the probability cutoff are eligible. Ranking logits preserves
        their order when sigmoid saturates; stable ties retain batch row order.
        """
        multipliers = torch.ones_like(logits, dtype=torch.float32)
        scores = logits.detach()
        if scores.dtype in (torch.float16, torch.bfloat16):
            scores = scores.float()
        probabilities = torch.sigmoid(scores)
        selected_count = 0
        for class_id, multiplier in self._sup_hard_neg_loss_multipliers.items():
            eligible = (targets[:, class_id] == 0) & (
                probabilities[:, class_id] >= self.sup_hard_neg_min_prob
            )
            rows = eligible.nonzero(as_tuple=True)[0]
            order = torch.argsort(scores[rows, class_id], descending=True, stable=True)
            selected = rows[order[:self.sup_hard_neg_topk]]
            multipliers[selected, class_id] = multiplier
            selected_count += selected.numel()
        self._last_sup_hard_neg_count = selected_count
        return multipliers

    def _sup_loss(self, logits_x_lb, y_lb):
        """Supervised ASL/BCE with optional effective-number class weights."""
        self._last_sup_hard_neg_count = 0
        per_elem = self._loss_matrix(logits_x_lb, y_lb)
        weight = self._target_weight(y_lb)
        weighted_loss = per_elem * weight
        if self._sup_pos_loss_multipliers is not None:
            # Scale only the supervised numerator for selected ground-truth positives.
            multiplier = torch.where(y_lb > 0.5, self._sup_pos_loss_multipliers, 1.0)
            weighted_loss = weighted_loss * multiplier
        if self._sup_hard_neg_loss_multipliers:
            weighted_loss = weighted_loss * self._supervised_hard_negative_multipliers(
                logits_x_lb, y_lb,
            )
        # Mining changes the numerator only, retaining the reference denominator.
        return weighted_loss.sum() / weight.sum().clamp(min=1.0)

    def _pseudo_label_loss(self, logits_s, pseudo_targets, probs_w, pos_mask, neg_mask):
        """Optionally balance selected positive and negative pseudo-labels.

        Confidence is p for selected positives and 1-p for selected negatives.
        With unsup_pos_neg_balance, each non-empty sign contributes one weighted
        mean; otherwise all selected entries share one weight denominator.
        Class balancing is applied only to positives, independently of this switch.
        """
        per_elem = self.consistency_criterion(logits_s, pseudo_targets)
        if per_elem.ndim == 0 or per_elem.shape != pseudo_targets.shape:
            raise RuntimeError("Consistency criterion must return an unreduced [U, C] loss")
        probabilities = probs_w.detach().float()
        pos_weight = pos_mask.float() * probabilities.pow(self.conf_pow)
        neg_weight = neg_mask.float() * (1.0 - probabilities).pow(self.conf_pow)
        if self.unsup_class_balance:
            pos_weight = pos_weight * self._class_balancing_weight().unsqueeze(0)

        pos_mass, neg_mass = pos_weight.sum(), neg_weight.sum()
        positive_loss = (per_elem * pos_weight).sum() / pos_mass.clamp_min(1e-7)
        negative_loss = (per_elem * neg_weight).sum() / neg_mass.clamp_min(1e-7)
        if self.unsup_pos_neg_balance:
            active_sides = (pos_mass > 0).float() + (neg_mass > 0).float()
            loss = (positive_loss + negative_loss) / active_sides.clamp_min(1.0)
        else:
            loss = (per_elem * (pos_weight + neg_weight)).sum() / (
                pos_mass + neg_mass
            ).clamp_min(1e-7)
        return loss, positive_loss, negative_loss

    def sup_train_step(self, x_lb, y_lb):
        """Supervised-only step (used for full-supervision baselines / no-unlabeled runs).
        Compatible with:ASL     BCE
        """
        x_lb, y_lb = self._to_device(x_lb, y_lb)
        self.it += 1

        # ASL warmup; BCE automatically skips
        self._update_loss_schedule()
        with self.amp_cm:
            logits_x_lb = self.model(x_lb)
            sup_loss = self._sup_loss(logits_x_lb, y_lb)
        return {"sup_loss": sup_loss.item(), "unsup_loss": 0.0,
                "sup_hard_neg_count": self._last_sup_hard_neg_count,
                "ent_loss": 0.0, "total_loss": sup_loss.item(), "util_ratio": 0.0,
                "util_pos_ratio": 0.0, "util_neg_ratio": 0.0, "util_ignore_ratio": 1.0,
                "pseudo_pos_threshold_mean": self._per_class_thresholds()[0].mean().item(),
                "pseudo_neg_threshold_mean": self._per_class_thresholds()[1].mean().item()}, sup_loss

    def train_step(self, x_lb, y_lb, x_ulb_w, x_ulb_s):
        """
        Args:
            x_lb:    [B, 3, H, W] labeled images
            y_lb:    [B, C]      labeled targets in {0, 1}
            x_ulb_w: [U, 3, H, W] weakly-augmented unlabeled images
            x_ulb_s: [U, 3, H, W] strongly-augmented unlabeled images
        Returns: dict of scalar losses.
        """
        x_lb, y_lb, x_ulb_w, x_ulb_s = self._to_device(x_lb, y_lb, x_ulb_w, x_ulb_s)
        self.it += 1

        # ================================
        # ASL → warmup
        # BCE → no-op
        # ================================
        self._update_loss_schedule()

        # ---- forward (student) ----
        with self.amp_cm:
            logits_x_lb = self.model(x_lb)
            logits_x_ulb_s = self.model(x_ulb_s)

            # ---- supervised loss (ASL or BCE, with optional class re-balancing) ----
            sup_loss = self._sup_loss(logits_x_lb, y_lb)

            # ---- pseudo-label from the EMA teacher on the weak view ----
            with torch.no_grad():
                teacher = self.ema_model if self.use_ema_teacher else self.model
                logits_x_ulb_w = teacher(x_ulb_w)                           # [U, C]
                probs_x_ulb_w = torch.sigmoid(logits_x_ulb_w.float())       # [U, C]
                self._update_threshold(probs_x_ulb_w)

                pos_mask, neg_mask = self.pseudo_selector.select(probs_x_ulb_w)
                mask = pos_mask | neg_mask
                if self.use_hard_label:
                    # Selected negative entries must have target 0, not 1.
                    pseudo_label = pos_mask.float()
                else:
                    pseudo_label = torch.sigmoid(logits_x_ulb_w.float() / self.T)  # [U, C] sharpened soft labels
                    pseudo_label = pseudo_label.clamp(1e-6,1.0 - 1e-6)
                pseudo_label = pseudo_label.float()

            unsup_loss, unsup_pos_loss, unsup_neg_loss = self._pseudo_label_loss(
                logits_x_ulb_s, pseudo_label, probs_x_ulb_w, pos_mask, neg_mask,
            )

            # ---- entropy regularizer ----
            if mask.sum() > 0:
                ent_loss = entropy_loss(mask, logits_x_ulb_s, self.p_model, self.label_hist,
                                        fairness_weight=self.fairness_weight,
                                        class_weight_max=self.fairness_class_weight_max)
                if torch.isnan(ent_loss):
                    ent_loss = torch.tensor(0.0, device=x_ulb_s.device)
            else:
                ent_loss = torch.tensor(0.0, device=x_ulb_s.device)

            total_loss = sup_loss + self.lambda_u * unsup_loss + self.lambda_e * ent_loss

        return {
            "sup_loss": sup_loss.item(),
            "sup_hard_neg_count": self._last_sup_hard_neg_count,
            "unsup_loss": unsup_loss.item(),
            "ent_loss": ent_loss.item(),
            "total_loss": total_loss.item(),
            "util_ratio": mask.float().mean().item(),
            "util_pos_ratio": pos_mask.float().mean().item(),
            "util_neg_ratio": neg_mask.float().mean().item(),
            "util_ignore_ratio": (~mask).float().mean().item(),
            "unsup_pos_loss": unsup_pos_loss.item(),
            "unsup_neg_loss": unsup_neg_loss.item(),
            "pseudo_pos_threshold_mean": self._per_class_thresholds()[0].mean().item(),
            "pseudo_neg_threshold_mean": self._per_class_thresholds()[1].mean().item(),
        }, total_loss

    # ------------------------------------------------------------------ eval
    @torch.no_grad()
    def evaluate(self, loader, use_ema=True, threshold=0.5, eval_name="eval"):
        """Compute metrics, then restore the student and teacher's previous modes."""
        student_was_training = self.model.training
        teacher_was_training = (
            self.ema_model.training if self.ema_model is not None else None
        )
        eval_model = self.ema_model if (use_ema and self.ema_model is not None) else self.model
        all_logits, all_targets = [], []
        try:
            self.model.eval()
            eval_model.eval()
            for batch in loader:
                x, y = batch
                x = x.to(self.device)
                logits = eval_model(x)
                all_logits.append(logits.detach().cpu().numpy())
                all_targets.append(y.numpy())
        finally:
            self.model.train(student_was_training)
            if self.ema_model is not None:
                self.ema_model.train(teacher_was_training)

        all_logits = np.concatenate(all_logits, axis=0)
        all_targets = np.concatenate(all_targets, axis=0)
        stats = compute_logit_stats(all_logits)
        self.log(
            f"[{eval_name}] logits min={stats['min']:.4f} max={stats['max']:.4f} "
            f"mean={stats['mean']:.4f} std={stats['std']:.4f} "
            f"|x|>16={stats['abs_gt_16_ratio']:.3%} "
            f"|x|>80={stats['abs_gt_80_ratio']:.3%} "
            f"nonfinite={stats['nonfinite']}"
        )

        metrics = compute_metrics(
            all_targets, all_logits, threshold=threshold,
            class_names=getattr(self, "class_names", None), eval_name=eval_name,
            from_logits=True,
        )
        tail_ids = [
            int(class_id) for class_id in getattr(self, "rare_class_ids", [])
            if 0 <= int(class_id) < all_targets.shape[1]
        ]
        if tail_ids:
            names = getattr(
                self, "class_names", [f"Class_{i}" for i in range(all_targets.shape[1])]
            )
            metrics[f"{eval_name}/tail-mAP"] = float(np.mean([
                metrics[f"{eval_name}/per_class/{names[i]}/AP"] for i in tail_ids
            ]))
            metrics[f"{eval_name}/tail-recall"] = float(np.mean([
                metrics[f"{eval_name}/per_class/{names[i]}/recall"] for i in tail_ids
            ]))
            metrics[f"{eval_name}/tail-precision"] = float(np.mean([
                metrics[f"{eval_name}/per_class/{names[i]}/precision"] for i in tail_ids
            ]))
        return metrics, all_logits, all_targets

    # ------------------------------------------------------------------ io
    def update(self):
        self._ema_update()

    def state_dict(self):
        return {
            "model": self.model.state_dict(),
            "ema_model": self.ema_model.state_dict(),
            "p_model": self.p_model.cpu(),
            "label_hist": self.label_hist.cpu(),
            "time_p": self.time_p.cpu(),
            "pseudo_selector": self.pseudo_selector.state_dict(),
            "it": self.it,
        }

    def load_state_dict(self, sd):
        if "pseudo_selector" in sd:
            self.pseudo_selector.load_state_dict(sd["pseudo_selector"])
        else:
            self.pseudo_selector.reset()
            self.log("[train] legacy checkpoint has no dual-threshold history; initializing a fresh selector")
        self.model.load_state_dict(sd["model"])
        self.ema_model.load_state_dict(sd["ema_model"])
        self.p_model = sd["p_model"].to(self.device)
        self.label_hist = sd["label_hist"].to(self.device)
        self.time_p = sd["time_p"].to(self.device)
        self.it = sd.get("it", self.it)


if __name__ == "__main__":
    # Smoke test with random data (no dataset needed).
    from losses import build_loss
    from models import build_model

    torch.manual_seed(0)
    model = build_model(15, backbone="resnet50", variant="gcn", pretrained=False,
                        adj_file=None, inp=None)
    algo = FreeMatchMultiLabel(model, 15, build_loss("asl", reduction="none"),
                               build_loss("bce", reduction="none"),
                               device="cpu", use_ema_teacher=True)
    algo.num_train_iter = 1000
    x_lb = torch.randn(8, 3, 224, 224)
    y_lb = (torch.rand(8, 15) > 0.6).float()
    x_u_w = torch.randn(16, 3, 224, 224)
    x_u_s = torch.randn(16, 3, 224, 224)
    log_dict, loss = algo.train_step(x_lb, y_lb, x_u_w, x_u_s)
    print("loss:", loss.item(), log_dict)
