"""D2L + Metric-Adaptive Thresholding (MAT), adapted to the MUSeg comparison.

Paper: Xiao et al., ECCV 2024, Eqs. (1)--(6), Algorithm 1:
https://www.ecva.net/papers/eccv_2024/papers_ECCV/papers/06917.pdf
Official implementation and experiment defaults:
https://github.com/JiahaoXxX/SSMLL-D2L_MAT/blob/main/run_main.py
https://github.com/JiahaoXxX/SSMLL-D2L_MAT/blob/main/run.sh

The companion model keeps both decouplings: shared whole-image/patch visual
features with different global/local heads, and separate clean-label generation
vs. pseudo-label utilization classifiers. MAT optimizes a class-wise metric on
the complete labeled TRAINING pool, never validation/test or hidden U labels.
Weak EMA generation predictions provide hard targets for every unlabeled class:
above the MAT threshold -> 1; otherwise -> 0. There is no CAP quantile or gap.

Controlled defaults use BCE/mean as in other MUSeg comparisons. Official code
uses ASL (gamma_neg=4, gamma_pos=0, clip=.05), sums both branch losses, warms up
12 epochs, and uses EMA=.9997. The trainer controls backbone/augmentation,
warmup/main stages and optimizer/EMA. Select unsup_loss='asl', reduction='sum'
and an ASL supervised criterion to match the released loss convention.

MAT defaults follow the paper/run.sh: F_beta with beta=.5 and grid [0,1) in
.01 steps; ties choose the first/smallest threshold. The paper's standard
F_beta denominator beta**2*P+R is used. Released run_main.py line 642 instead
uses beta*P+R; legacy_fbeta=True reproduces that expression. A class with no
labeled positives retains its previous threshold (initially .5), avoiding the
released code's all-positive threshold 0; legacy_missing_class=True restores
that edge behavior. These differences are explicit numerical/data safeguards.
"""
import math

import torch
from torch import nn
from torch.nn import functional as F

from .d2l_model import D2LMATModel, aggregate_patch_logits, build_comparison_model


class D2LMATStrategy(nn.Module):
    requires_features = True
    # Official lib/utils/helper.py ModelEma.__init__ keeps its module in eval.
    teacher_eval = True
    selection_protocol = "d2l_mat_global_local_dual_classifier_v1"

    def __init__(self, num_classes, phase="main", refresh_interval=1,
                 beta=0.5, grid_step=0.01, metric="fbeta", legacy_fbeta=False,
                 legacy_missing_class=False, unsup_loss="bce", reduction="mean",
                 gamma_neg=4.0, gamma_pos=0.0, clip=0.05,
                 grid_perside=2, patch_temperature=1.0, patch_resize=True):
        super().__init__()
        if isinstance(num_classes, bool) or int(num_classes) != num_classes or num_classes < 1:
            raise ValueError("num_classes must be a positive integer")
        if isinstance(refresh_interval, bool) or int(refresh_interval) != refresh_interval or refresh_interval < 1:
            raise ValueError("refresh_interval must be a positive integer")
        if phase not in {"warmup", "main"}:
            raise ValueError("D2L phase must be 'warmup' or 'main'")
        if not math.isfinite(beta) or beta <= 0:
            raise ValueError("beta must be finite and positive")
        if not math.isfinite(grid_step) or not 0 < grid_step <= 1:
            raise ValueError("grid_step must lie in (0, 1]")
        if metric not in {"fbeta", "f1", "precision", "recall"}:
            raise ValueError("MAT metric must be fbeta, f1, precision or recall")
        if not isinstance(legacy_fbeta, bool) or not isinstance(legacy_missing_class, bool):
            raise ValueError("MAT legacy switches must be boolean")
        if unsup_loss not in {"bce", "asl"} or reduction not in {"mean", "sum"}:
            raise ValueError("D2L loss must be bce/asl and reduction mean/sum")
        if any(not math.isfinite(x) or x < 0 for x in (gamma_neg, gamma_pos)):
            raise ValueError("ASL exponents must be finite and nonnegative")
        if not math.isfinite(clip) or not 0 <= clip < 1:
            raise ValueError("ASL clipping must lie in [0, 1)")
        # Model options are accepted by the shared CLI constructor protocol.
        if isinstance(grid_perside, bool) or int(grid_perside) != grid_perside or grid_perside < 1:
            raise ValueError("grid_perside must be a positive integer")
        if not math.isfinite(patch_temperature) or patch_temperature <= 0 or not isinstance(patch_resize, bool):
            raise ValueError("Invalid D2L patch model options")
        self.num_classes, self.phase = int(num_classes), phase
        self.refresh_interval = int(refresh_interval)
        self.beta, self.grid_step, self.metric = float(beta), float(grid_step), metric
        self.legacy_fbeta, self.legacy_missing_class = legacy_fbeta, legacy_missing_class
        self.unsup_loss, self.reduction = unsup_loss, reduction
        self.gamma_neg, self.gamma_pos, self.clip = float(gamma_neg), float(gamma_pos), float(clip)
        self.register_buffer("thresholds", torch.full((self.num_classes,), 0.5))
        self.register_buffer("last_threshold_step", torch.tensor(-1, dtype=torch.long))
        self.register_buffer("threshold_updates", torch.tensor(0, dtype=torch.long))
        self.register_buffer("calibration_positive_counts", torch.zeros(self.num_classes))
        self.register_buffer("_d2l_mat_version", torch.tensor(1, dtype=torch.long))

    def needs_threshold_refresh(self, step, total_steps):
        del total_steps
        return self.phase == "main" and (self.last_threshold_step.item() < 0
                or int(step) - self.last_threshold_step.item() >= self.refresh_interval)

    @torch.no_grad()
    def refresh_thresholds(self, probabilities, targets, *, step, total_steps, **kwargs):
        """Optimize MAT on all labeled-training generation/EMA probabilities."""
        del total_steps, kwargs
        scores = torch.as_tensor(probabilities).detach().to(device="cpu", dtype=torch.float32)
        truth = torch.as_tensor(targets).detach().to(device="cpu", dtype=torch.float32)
        if scores.ndim != 2 or scores.shape[0] == 0 or scores.shape[1] != self.num_classes or truth.shape != scores.shape:
            raise ValueError("MAT requires matching nonempty labeled pool [N_L, C] scores/targets")
        if not torch.isfinite(scores).all() or ((scores < 0) | (scores > 1)).any():
            raise ValueError("MAT scores must be finite sigmoid probabilities")
        if not torch.isfinite(truth).all() or not ((truth == 0) | (truth == 1)).all():
            raise ValueError("MAT labels must be complete binary training targets")
        true_count = truth.sum(dim=0)
        best_score = torch.zeros(self.num_classes)
        best_threshold = torch.zeros(self.num_classes)
        # Float64 grid construction mirrors np.arange in the authors' code;
        # comparisons and persisted thresholds use the prediction's float32.
        grid = torch.arange(math.ceil(1 / self.grid_step), dtype=torch.float64) * self.grid_step
        for threshold in grid[grid < 1].float():
            prediction = scores >= threshold
            true_positive = (prediction * truth).sum(dim=0)
            predicted_count = prediction.sum(dim=0).float()
            if self.metric == "precision":
                value = true_positive / predicted_count.clamp_min(1)
            elif self.metric == "recall":
                value = true_positive / true_count.clamp_min(1)
            else:
                beta = 1.0 if self.metric == "f1" else self.beta
                coefficient = beta if self.legacy_fbeta else beta ** 2
                value = (1 + beta ** 2) * true_positive / (coefficient * true_count + predicted_count).clamp_min(1e-12)
            improve = value > best_score
            best_score[improve] = value[improve]
            best_threshold[improve] = threshold
        if not self.legacy_missing_class:
            best_threshold = torch.where(true_count > 0, best_threshold, self.thresholds.detach().cpu())
        self.thresholds.copy_(best_threshold.to(self.thresholds.device))
        self.calibration_positive_counts.copy_(true_count.to(self.thresholds.device))
        self.last_threshold_step.fill_(int(step))
        self.threshold_updates.add_(1)

    def _branch_logits(self, features, prefix, batch_shape):
        if not isinstance(features, dict):
            raise ValueError("D2L needs its model's global/local feature dictionary")
        branches = []
        for key in (prefix + "_global", prefix + "_local"):
            value = features.get(key)
            if not isinstance(value, torch.Tensor) or value.shape != batch_shape or not torch.isfinite(value).all():
                raise ValueError(f"D2L missing/invalid {key} logits with shape {tuple(batch_shape)}")
            branches.append(value.float())
        return branches

    def supervised_loss(self, logits, targets, features, default_loss, criterion=None):
        """Only the two generation heads receive true-label supervision."""
        del default_loss
        global_logits, local_logits = self._branch_logits(features, "gen", targets.shape)
        if criterion is not None:
            if not callable(criterion):
                raise ValueError("D2L supervised criterion must be callable")
            return criterion(global_logits, targets) + criterion(local_logits, targets)
        # Fallback for protocol consumers without the project's weighted loss.
        return F.binary_cross_entropy_with_logits(global_logits, targets.float()) + F.binary_cross_entropy_with_logits(local_logits, targets.float())

    def _element_loss(self, logits, targets):
        if self.unsup_loss == "bce":
            return F.binary_cross_entropy_with_logits(logits, targets, reduction="none")
        positive = logits.sigmoid()
        negative = (1 - positive + self.clip).clamp(max=1)
        log_likelihood = targets * positive.clamp_min(1e-8).log() + (1 - targets) * negative.clamp_min(1e-8).log()
        with torch.no_grad():
            true_probability = targets * positive + (1 - targets) * negative
            exponent = targets * self.gamma_pos + (1 - targets) * self.gamma_neg
            weight = (1 - true_probability).pow(exponent)
        return -log_likelihood * weight

    def forward(self, weak_logits, strong_logits, *, step, total_steps,
                labeled_logits=None, labeled_targets=None, weak_features=None,
                strong_features=None, labeled_weak_features=None, sample_indices=None, **kwargs):
        del step, total_steps, labeled_logits, labeled_targets, weak_features, labeled_weak_features, sample_indices, kwargs
        if weak_logits.ndim != 2 or weak_logits.shape != strong_logits.shape or weak_logits.shape[1] != self.num_classes or not weak_logits.numel():
            raise ValueError("D2L weak/strong logits must match nonempty [U, C]")
        if not torch.isfinite(weak_logits).all() or not torch.isfinite(strong_logits).all():
            raise ValueError("D2L logits must be finite")
        if self.phase != "main" or self.last_threshold_step.item() < 0:
            raise RuntimeError("D2L SSL requires main phase and a complete labeled-pool MAT refresh")
        with torch.no_grad():
            pseudo = (weak_logits.detach().float().sigmoid() >= self.thresholds).float()
        global_logits, local_logits = self._branch_logits(strong_features, "util", pseudo.shape)
        elements = self._element_loss(global_logits, pseudo) + self._element_loss(local_logits, pseudo)
        denominator = elements.numel() if self.reduction == "mean" else 1
        pos_loss = (elements * pseudo).sum() / denominator
        neg_loss = (elements * (1 - pseudo)).sum() / denominator
        loss = pos_loss + neg_loss
        zero = (global_logits.sum() + local_logits.sum()) * 0
        positive_fraction = pseudo.mean()
        stats = {"util_ratio": 1.0, "util_pos_ratio": positive_fraction,
                 "util_neg_ratio": 1 - positive_fraction, "util_ignore_ratio": 0.0,
                 "unsup_pos_loss": pos_loss.detach(), "unsup_neg_loss": neg_loss.detach(),
                 "pseudo_pos_threshold_mean": self.thresholds.mean(),
                 "pseudo_neg_threshold_mean": self.thresholds.mean(),
                 "mat_missing_labeled_classes": (self.calibration_positive_counts == 0).sum(),
                 "mat_threshold_updates": self.threshold_updates}
        return loss, zero, stats
