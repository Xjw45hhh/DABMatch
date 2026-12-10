"""Algorithm injection for the unchanged multi-label training runner.

Method-specific classifiers, supervised/SSL objectives and auxiliary optimizer
hooks are injected here. Evaluation and the outer loop come from the project.
"""
from typing import NamedTuple
import inspect

import torch
from torch.nn import functional as F

from mlgcn.freematch import FreeMatchMultiLabel


class IndexedImages(NamedTuple):
    """Carry sample IDs through the original runner's two-item batch contract."""

    images: torch.Tensor
    indices: torch.Tensor


class PairedImages(NamedTuple):
    """Labeled weak/strong views for DiCaP's warmup contrastive objective."""

    weak: torch.Tensor
    strong: torch.Tensor


class ComparisonAlgorithm(FreeMatchMultiLabel):
    """Keep the reference trainer while delegating SSL losses to a strategy."""

    def __init__(self, *args, strategy, comparison_name, phase="train",
                 refresh_callback=None, initial_weights=None, **kwargs):
        super().__init__(*args, **kwargs)
        self.strategy = strategy.to(self.device)
        self.comparison_name = comparison_name
        self.phase = phase
        self.refresh_callback = refresh_callback
        self._announced = False
        self._awaiting_student_update = False
        self._internal_phase = None
        if initial_weights is not None:
            # A new stage starts with the preceding best student, a fresh EMA,
            # and the original runner's fresh optimizer and scheduler.
            self.model.load_state_dict(initial_weights, strict=True)
            if phase == "main" and callable(getattr(self.model, "transfer_utilization_heads", None)):
                self.model.transfer_utilization_heads()
                initial_weights = self.model.state_dict()
            self.ema_model.load_state_dict(initial_weights, strict=True)
        if phase == "finetune":
            if not hasattr(self.model, "features"):
                raise ValueError("DiCaP fine-tuning requires model.features")
            for parameter in self.model.features.parameters():
                parameter.requires_grad_(False)

    def _announce(self):
        if not self._announced:
            self.log(f"[comparison] method={self.comparison_name} phase={self.phase} "
                     f"strategy={type(self.strategy).__name__} "
                     f"lambda_u={self.lambda_u} "
                     f"regularizer_weight={getattr(self.strategy, 'regularizer_weight', self.lambda_e)}")
            self._announced = True

    def _forward(self, model, images, features=False):
        if not features:
            return model(images), None
        if callable(getattr(model, "forward_with_features", None)):
            return model.forward_with_features(images)
        if not hasattr(model, "pooling"):
            raise ValueError("Class-conditioned features require model.pooling")
        captured = {}

        def capture_pool(_module, _inputs, output):
            captured["pool"] = output.flatten(1)

        def capture_weights(_module, _inputs, output):
            captured["weights"] = output

        handles = [model.pooling.register_forward_hook(capture_pool)]
        if hasattr(model, "gc2"):
            handles.append(model.gc2.register_forward_hook(capture_weights))
        try:
            logits = model(images)
        finally:
            for handle in handles:
                handle.remove()
        if getattr(self.strategy, "feature_mode", None) == "pooled":
            return logits, captured["pool"].float()
        weights = captured.get("weights")
        if weights is None and hasattr(model, "fc"):
            weights = model.fc.weight
        if weights is None or weights.ndim != 2 or weights.shape[0] != self.num_classes:
            raise ValueError("Cannot extract the model's class classifier weights")
        # ML-GCN adaptation: use each graph-generated classifier to condition
        # the same pooled visual feature, without adding a projection network.
        conditioned = captured["pool"][:, None, :].float() * weights[None, :, :].float()
        return logits, F.normalize(conditioned, p=2, dim=-1, eps=1e-8)

    def _refresh(self):
        if self.refresh_callback is not None:
            self.refresh_callback(self, self._strategy_step(), self.num_train_iter)

    def _strategy_step(self):
        # DiCaP's phase scheduler is zero-based; the original runner and CAP
        # retain their one-based update counters.
        return self.it - 1 if self.comparison_name == "dicap" else self.it

    def _supervised_loss(self, logits, targets, features):
        default = self._sup_loss(logits, targets)
        custom = getattr(self.strategy, "supervised_loss", None)
        if not callable(custom):
            return default
        kwargs = {"criterion": self._sup_loss} if "criterion" in inspect.signature(custom).parameters else {}
        return custom(logits, targets, features, default, **kwargs)

    def sup_train_step(self, x_lb, y_lb):
        self._discard_skipped_update()
        self._announce()
        labeled_indices = None
        if isinstance(x_lb, IndexedImages):
            x_lb, labeled_indices = x_lb
        if isinstance(x_lb, PairedImages):
            x_lb = x_lb.weak
        if self.phase == "finetune":
            # The outer runner calls model.train() each epoch. Keep frozen
            # backbone batch-normalization buffers fixed as well as parameters.
            self.model.features.eval()
        if callable(getattr(self.strategy, "supervised_loss", None)):
            x_lb, y_lb = self._to_device(x_lb, y_lb)
            self.it += 1
            self._update_loss_schedule()
            if getattr(self.strategy, "requires_pool_features", False):
                self._refresh()
            with self.amp_cm:
                logits, features = self._forward(self.model, x_lb, True)
                if labeled_indices is not None:
                    features = dict(features, sample_indices=labeled_indices)
                loss = self._supervised_loss(logits, y_lb, features)
            stats = {"sup_loss": float(loss.detach()), "unsup_loss": 0.0,
                     "ent_loss": 0.0, "total_loss": float(loss.detach()),
                     "util_ratio": 0.0, "util_pos_ratio": 0.0, "util_neg_ratio": 0.0,
                     "util_ignore_ratio": 1.0, "sup_hard_neg_count": self._last_sup_hard_neg_count}
        else:
            stats, loss = super().sup_train_step(x_lb, y_lb)
        # No pseudo-label selection takes place in a supervised-only stage.
        # Suppress the inherited, unused CAP-inspired threshold placeholders.
        stats["pseudo_pos_threshold_mean"] = 0.0
        stats["pseudo_neg_threshold_mean"] = 0.0
        return stats, loss

    def train_step(self, x_lb, y_lb, x_ulb_w, x_ulb_s):
        self._discard_skipped_update()
        self._announce()
        labeled_indices = None
        if isinstance(x_lb, IndexedImages):
            x_lb, labeled_indices = x_lb
        sample_indices = None
        if isinstance(x_ulb_w, IndexedImages):
            sample_indices = x_ulb_w.indices
            x_ulb_w = x_ulb_w.images
        labeled_strong = None
        if isinstance(x_lb, PairedImages):
            x_lb, labeled_strong = x_lb
        x_lb, y_lb, x_ulb_w, x_ulb_s = self._to_device(x_lb, y_lb, x_ulb_w, x_ulb_s)
        if labeled_strong is not None:
            labeled_strong = labeled_strong.to(self.device)
        self.it += 1
        self._update_loss_schedule()
        self._refresh()
        need_features = bool(getattr(self.strategy, "requires_features", False))
        with self.amp_cm:
            logits_lb, labeled_weak_features = self._forward(self.model, x_lb, need_features)
            if labeled_indices is not None:
                labeled_weak_features = dict(labeled_weak_features, sample_indices=labeled_indices)
            logits_s, strong_features = self._forward(self.model, x_ulb_s, need_features)
            labeled_strong_features = None
            if need_features and labeled_strong is not None:
                _, labeled_strong_features = self._forward(self.model, labeled_strong, True)
            sup_loss = self._supervised_loss(logits_lb, y_lb, labeled_weak_features)
            with torch.no_grad():
                teacher = self.ema_model if self.use_ema_teacher else self.model
                modes = {module: module.training for module in teacher.modules()}
                try:
                    if getattr(self.strategy, "teacher_eval", False):
                        teacher.eval()
                    logits_w, weak_features = self._forward(teacher, x_ulb_w, need_features)
                    labeled_teacher_logits = (teacher(x_lb) if getattr(self.strategy, "requires_labeled_teacher", False)
                                              else None)
                finally:
                    for module, mode in modes.items():
                        module.training = mode
            feature_context = {}
            if need_features:
                feature_context.update(labeled_weak_features=labeled_weak_features,
                                       labeled_strong_features=labeled_strong_features)
            unsup, regularizer, stats = self.strategy(
                logits_w, logits_s, step=self._strategy_step(), total_steps=self.num_train_iter,
                labeled_logits=logits_lb, labeled_targets=y_lb,
                labeled_teacher_logits=labeled_teacher_logits,
                weak_features=weak_features, strong_features=strong_features,
                sample_indices=sample_indices,
                **feature_context,
            )
            if "pclp_warmup" in stats:
                internal_phase = "warmup" if stats["pclp_warmup"] else "main"
                if internal_phase != self._internal_phase:
                    self.log(f"[comparison] pclp internal_phase={internal_phase} step={self.it}")
                    self._internal_phase = internal_phase
            if unsup.ndim != 0 or regularizer.ndim != 0:
                raise ValueError("Strategy losses must be scalar tensors")
            regularizer_weight = getattr(self.strategy, "regularizer_weight", self.lambda_e)
            total = sup_loss + self.lambda_u * unsup + regularizer_weight * regularizer
        defaults = {
            "util_ratio": 0.0, "util_pos_ratio": 0.0, "util_neg_ratio": 0.0,
            "util_ignore_ratio": 1.0, "pseudo_pos_threshold_mean": 0.0,
            "pseudo_neg_threshold_mean": 0.0,
        }
        for key, value in stats.items():
            defaults[key] = float(value.detach().item()) if torch.is_tensor(value) else float(value)
        defaults.update(sup_loss=float(sup_loss.detach()), unsup_loss=float(unsup.detach()),
                        ent_loss=float(regularizer.detach()), total_loss=float(total.detach()),
                        sup_hard_neg_count=self._last_sup_hard_neg_count)
        self._awaiting_student_update = callable(getattr(self.strategy, "after_student_update", None))
        return defaults, total

    def state_dict(self):
        self._discard_skipped_update()
        state = super().state_dict()
        state["comparison"] = {"method": self.comparison_name, "phase": self.phase,
                               "strategy": self.strategy.state_dict()}
        return state

    def update(self):
        # The outer loop calls this only after a successful (unskipped) student
        # optimizer step. PCLP uses it for its separate generator/SCM update.
        after_step = getattr(self.strategy, "after_student_update", None)
        if callable(after_step):
            after_step()
        self._awaiting_student_update = False
        super().update()

    def _discard_skipped_update(self):
        if self._awaiting_student_update:
            skipped = getattr(self.strategy, "on_student_update_skipped", None)
            if callable(skipped):
                skipped()
            self._awaiting_student_update = False

    def load_state_dict(self, state):
        comparison = state.get("comparison")
        if (not isinstance(comparison, dict)
                or comparison.get("method") != self.comparison_name
                or comparison.get("phase") != self.phase
                or set(comparison) != {"method", "phase", "strategy"}):
            raise ValueError("Checkpoint belongs to another comparison method or stage")
        super().load_state_dict(state)
        self.strategy.load_state_dict(comparison["strategy"], strict=True)
