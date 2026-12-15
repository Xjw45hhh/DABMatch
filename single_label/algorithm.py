"""Single-label FreeMatch loss, independent of the existing multi-label code.

This is a stand-alone implementation of the SAT and SAF equations, following
Wang et al., FreeMatch (ICLR 2023), and the public Microsoft implementation:
https://arxiv.org/abs/2205.07246
https://github.com/microsoft/Semi-supervised-learning/tree/main/semilearn/algorithms/freematch

The weak prediction comes from the student, is detached, and supplies a single
hard pseudo-label. EMA model weights for evaluation belong to the training
runner; they are separate from the prediction-statistic EMA implemented here.
"""
import math

import torch
from torch import nn
from torch.nn import functional as F


class FreeMatchObjective(nn.Module):
    """Supervised CE + SAT-masked CE + the signed SAF objective.

    Inputs are logits_l [B, C], integer labels_l [B], and weak/strong logits
    [U, C]. All losses and moving statistics are computed in float32. The
    returned statistics contain plain Python numbers for logging.

    As in the original implementation, SAF is a *negative* cross entropy:
    it is added, with a positive lambda_f, to the minimized total objective.
    No CAP quantiles or multi-label positive/negative masks are used.
    """

    def __init__(self, num_classes, lambda_u=1.0, lambda_f=0.01, ema_p=0.999,
                 use_quantile=False, clip_thresh=False):
        super().__init__()
        if isinstance(num_classes, bool) or not isinstance(num_classes, int) or num_classes < 2:
            raise ValueError("num_classes must be an integer of at least 2")
        if not math.isfinite(ema_p) or not 0.0 <= ema_p < 1.0:
            raise ValueError("ema_p must be finite and in [0, 1)")
        for name, value in (("lambda_u", lambda_u), ("lambda_f", lambda_f)):
            if not math.isfinite(value) or value < 0.0:
                raise ValueError(f"{name} must be finite and non-negative")
        self.num_classes = num_classes
        self.lambda_u = float(lambda_u)
        self.lambda_f = float(lambda_f)
        self.ema_p = float(ema_p)
        self.use_quantile = bool(use_quantile)
        self.clip_thresh = bool(clip_thresh)
        uniform = torch.full((num_classes,), 1.0 / num_classes, dtype=torch.float32)
        self.register_buffer("p_model", uniform.clone())
        self.register_buffer("label_hist", uniform.clone())
        self.register_buffer("time_p", torch.tensor(1.0 / num_classes, dtype=torch.float32))
        self.register_buffer("num_updates", torch.zeros((), dtype=torch.long))

    def _validate_inputs(self, logits_l, labels_l, logits_uw, logits_us):
        for name, logits in (("logits_l", logits_l), ("logits_uw", logits_uw),
                             ("logits_us", logits_us)):
            if not isinstance(logits, torch.Tensor) or logits.ndim != 2:
                raise ValueError(f"{name} must be a [batch, num_classes] tensor")
            if logits.shape[1] != self.num_classes:
                raise ValueError(f"{name} has an incorrect class dimension")
            if logits.device != self.p_model.device:
                raise ValueError("Move the objective and all logits to the same device")
            if not logits.is_floating_point() or not torch.isfinite(logits).all():
                raise ValueError(f"{name} must contain finite floating-point logits")
        if logits_l.shape[0] == 0:
            raise ValueError("The labeled batch must not be empty")
        if logits_uw.shape != logits_us.shape:
            raise ValueError("Weak and strong unlabeled batches must have the same shape")
        if (not isinstance(labels_l, torch.Tensor) or labels_l.ndim != 1
                or labels_l.shape[0] != logits_l.shape[0]):
            raise ValueError("labels_l must be a vector of one integer class ID per image")
        if labels_l.dtype not in (torch.uint8, torch.int8, torch.int16, torch.int32, torch.int64):
            raise ValueError("labels_l must contain integer class IDs, not multi-hot targets")
        if labels_l.device != logits_l.device:
            raise ValueError("labels_l and logits_l must be on the same device")
        if ((labels_l < 0) | (labels_l >= self.num_classes)).any():
            raise ValueError("labels_l contains a class ID outside [0, num_classes)")

    @torch.no_grad()
    def _update_statistics(self, weak_probabilities):
        confidence, pseudo_labels = weak_probabilities.max(dim=1)
        statistic = (torch.quantile(confidence, 0.8) if self.use_quantile
                     else confidence.mean())
        self.time_p.lerp_(statistic, 1.0 - self.ema_p)
        if self.clip_thresh:
            self.time_p.clamp_(0.0, 0.95)
        self.p_model.lerp_(weak_probabilities.mean(dim=0), 1.0 - self.ema_p)
        frequency = torch.bincount(pseudo_labels, minlength=self.num_classes).float()
        frequency.div_(weak_probabilities.shape[0])
        self.label_hist.lerp_(frequency, 1.0 - self.ema_p)
        self.num_updates.add_(1)
        return confidence, pseudo_labels

    def class_thresholds(self):
        """The current global threshold scaled by each class probability EMA."""
        return self.time_p * (self.p_model / self.p_model.max().clamp_min(1e-12))

    def _fairness_loss(self, selected_logits):
        probabilities = selected_logits.float().softmax(dim=1)
        with torch.no_grad():
            strong_histogram = torch.bincount(
                probabilities.argmax(dim=1), minlength=self.num_classes
            ).float()
            strong_histogram.div_(selected_logits.shape[0])
            inverse_histogram = torch.zeros_like(strong_histogram)
            present = strong_histogram > 0
            inverse_histogram[present] = strong_histogram[present].reciprocal()
            inverse_history = torch.zeros_like(self.label_hist)
            observed = self.label_hist > 0
            inverse_history[observed] = self.label_hist[observed].reciprocal()
            target = self.p_model * inverse_history
            target = target / target.sum().clamp_min(1e-12)
        current = probabilities.mean(dim=0) * inverse_histogram
        current = current / current.sum().clamp_min(1e-12)
        return (target * torch.log(current + 1e-12)).sum()

    def forward(self, logits_l, labels_l, logits_uw, logits_us):
        self._validate_inputs(logits_l, labels_l, logits_uw, logits_us)
        supervised = F.cross_entropy(logits_l.float(), labels_l.long())
        # A differentiable zero preserves the labeled/strong graph when no
        # unlabeled image is accepted, without touching the weak graph.
        zero = logits_us.float().sum() * 0.0
        unsupervised, fairness = zero, zero
        selected_count = 0
        unlabeled_size = logits_uw.shape[0]
        if unlabeled_size:
            weak_probabilities = logits_uw.detach().float().softmax(dim=1)
            confidence, pseudo_labels = self._update_statistics(weak_probabilities)
            thresholds = self.class_thresholds()
            selected = confidence >= thresholds[pseudo_labels]
            per_image_loss = F.cross_entropy(logits_us.float(), pseudo_labels, reduction="none")
            # The original consistency loss averages over the full U batch,
            # not over the number of accepted images.
            unsupervised = (per_image_loss * selected.float()).mean()
            selected_count = int(selected.sum().item())
            if selected_count:
                fairness = self._fairness_loss(logits_us[selected])
        total = supervised + self.lambda_u * unsupervised + self.lambda_f * fairness
        thresholds = self.class_thresholds().detach()
        stats = {
            "sup_loss": float(supervised.detach().item()),
            "unsup_loss": float(unsupervised.detach().item()),
            "fairness_loss": float(fairness.detach().item()),
            "total_loss": float(total.detach().item()),
            "util_ratio": selected_count / unlabeled_size if unlabeled_size else 0.0,
            "selected_count": selected_count,
            "threshold": float(self.time_p.item()),
            "threshold_min": float(thresholds.min().item()),
            "threshold_max": float(thresholds.max().item()),
        }
        return total, stats
