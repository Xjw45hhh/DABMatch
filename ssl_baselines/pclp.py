"""PCLP with a learned SCM prior and alternating bidirectional adversarial VLE.

Source: Liu, Xu, Fang and Geng, Correlation-Induced Label Prior for
Semi-Supervised Multi-Label Learning, ICML 2024, PMLR 235:32224--32238.
https://proceedings.mlr.press/v235/liu24bt.html
https://github.com/palm-biaoliu/pclp/blob/main/main.py

Trace to released main.py: upper-triangular SCM support (267--271), distinct
D/E/G/prior optimizers (276--287), joint discriminator logistic loss (562--587),
encoder density-ratio gradient + supervised + soft consistency (600--615),
clipped density-ratio generator/SCM gradient (616--639), then encoder-only
supervised/consistency training (655--705). The README's VOC settings give
latent_dim=32, enc_coef=.001 and ub_coef=.1, with a 10/20 epoch warmup/main split.

This is a documented MUSeg *feature-space adaptation*, not an exact reproduction
of the released pixel-space ResNet/SAGAN model. A pooled ML-GCN visual feature
replaces an image in the bidirectional generative model; a two-layer MLP replaces
the image generator/discriminator. The first C Gaussian-posterior mean entries
are the actual shared classifier logits, so the learned joint prior regularizes
the classifier itself. Remaining coordinates encode nuisance variation. The
SCM prior is a learned acyclic nonlinear structural model, not a label
co-occurrence table or post-hoc matrix multiplication on pseudo-labels.

The original code estimates its variational joint-distribution objective using
adversarial density ratios. It does not add an independent reconstruction MSE
or standard-normal analytic KL in its training loop; doing so would change the
objective and destroy the correlated prior. Accordingly this port retains the
implicit variational objective, stochastic reparameterization, joint D/E/G game,
and subsequent soft-label consistency. It does not fabricate separate KL or
reconstruction terms. No external test/validation labels enter the strategy.

Runner integration:
  shared_parameters() -> encoder auxiliary parameters for the shared optimizer.
  forward() performs a detached D step, freezes D, returns the encoder objective.
  after_student_update() performs a fresh G/SCM step after the shared E step.
The hook must run once after each successful student update, before EMA update.
Private D/G/SCM Adam optimizer states are included in nn.Module extra state.
If AMP skips the shared update, call on_student_update_skipped(): the pending
G/SCM update is discarded, while the already completed finite D update remains.
"""

from __future__ import annotations

from contextlib import contextmanager
import math
from typing import Dict, Iterable, Optional

import torch
from torch import Tensor, nn
from torch.nn import functional as F


@contextmanager
def _trainable(modules: Iterable[nn.Module], enabled: bool):
    parameters = [p for module in modules for p in module.parameters()]
    previous = [p.requires_grad for p in parameters]
    for p in parameters:
        p.requires_grad_(enabled)
    try:
        yield
    finally:
        for p, flag in zip(parameters, previous):
            p.requires_grad_(flag)


class NonlinearSCMPrior(nn.Module):
    """DAG prior d = g((I - A.T)^(-1) h(epsilon)), epsilon ~ N(0,I).

    The strict upper-triangular support ensures acyclicity exactly. Sampling is
    a finite causal recursion rather than an inverse of a potentially singular
    unconstrained adjacency. Learnable independent location/scale parameters
    let the prior match label prevalence without assuming balanced positives.
    Elementwise g/h are learned affine-plus-tanh functions with positive
    derivatives. In particular g is invertible, as required by paper Eq. (8).
    """

    def __init__(self, num_classes: int, latent_dim: int, positive_prior: Optional[Tensor] = None):
        super().__init__()
        self.num_classes = num_classes
        self.latent_dim = latent_dim
        self.adjacency = nn.Parameter(torch.zeros(num_classes, num_classes))
        self.register_buffer("dag_mask", torch.triu(torch.ones(num_classes, num_classes), diagonal=1))
        location = torch.zeros(latent_dim)
        if positive_prior is not None:
            prior = torch.as_tensor(positive_prior, dtype=torch.float32)
            if prior.shape != (num_classes,) or not torch.isfinite(prior).all() or (prior < 0).any() or (prior > 1).any():
                raise ValueError("positive_prior must contain C finite labeled-training frequencies in [0,1]")
            # An optional training-only initialization; no empirical label
            # correlations are inserted, and zero-support classes stay finite.
            location[:num_classes] = torch.logit(prior.clamp(.01, .99))
        self.location = nn.Parameter(location)
        self.log_scale = nn.Parameter(torch.zeros(latent_dim))
        self.h_curvature = nn.Parameter(torch.full((latent_dim,), -2.0))
        self.g_curvature = nn.Parameter(torch.full((num_classes,), -2.0))
        self.g_log_scale = nn.Parameter(torch.zeros(num_classes))

    def forward(self, independent_noise: Tensor) -> Tensor:
        if independent_noise.ndim != 2 or independent_noise.shape[1] != self.latent_dim:
            raise ValueError("SCM noise must have shape [B, latent_dim]")
        # Bounded edge strengths/scale stabilize a small MUSeg labeled split.
        weights = self.adjacency.tanh() * self.dag_mask
        h_noise = independent_noise + F.softplus(self.h_curvature) * independent_noise.tanh()
        eps = h_noise * self.log_scale.clamp(-4, 2).exp()
        values = []
        for c in range(self.num_classes):
            value = eps[:, c]
            if c:
                value = value + torch.stack(values, dim=1) @ weights[:c, c]
            values.append(value)
        structural = torch.stack(values, dim=1)
        causal = ((structural + F.softplus(self.g_curvature) * structural.tanh())
                  * self.g_log_scale.clamp(-4, 2).exp() + self.location[:self.num_classes])
        nuisance = eps[:, self.num_classes:] + self.location[self.num_classes:]
        return torch.cat((causal, nuisance), dim=1)


class JointDiscriminator(nn.Module):
    """Density-ratio critic of observed/inferred vs generated/prior joints."""

    def __init__(self, feature_dim: int, latent_dim: int, hidden_dim: int):
        super().__init__()
        self.feature_norm = nn.LayerNorm(feature_dim)
        self.net = nn.Sequential(nn.Linear(feature_dim + latent_dim, hidden_dim),
                                 nn.LeakyReLU(.2), nn.Linear(hidden_dim, hidden_dim),
                                 nn.LeakyReLU(.2), nn.Linear(hidden_dim, 1))

    def forward(self, features: Tensor, latent: Tensor) -> Tensor:
        return self.net(torch.cat((self.feature_norm(features), latent), dim=1)).squeeze(1)


class PCLPStrategy(nn.Module):
    """PCLP's Gaussian encoder, learned SCM and genuine alternating BGM game."""

    requires_features = True
    feature_mode = "pooled"
    teacher_eval = True
    regularizer_weight = 1.0
    citation = ("Biao Liu, Ning Xu, Xiangyu Fang, Xin Geng. Correlation-Induced "
                "Label Prior for Semi-Supervised Multi-Label Learning. ICML 2024. "
                "https://proceedings.mlr.press/v235/liu24bt.html")

    def __init__(self, num_classes: int, *, feature_dim: int = 2048,
                 latent_dim: int = 32, hidden_dim: int = 512,
                 positive_prior: Optional[Tensor] = None,
                 warmup_ratio: float = 1.0 / 3.0,
                 encoder_coefficient: float = .001,
                 consistency_coefficient: float = .1,
                 discriminator_lr: float = 1e-4,
                 generator_lr: float = 1e-4, prior_lr: float = 1e-4,
                 adjacency_lr: float = 1e-4, discriminator_steps: int = 1,
                 generator_steps: int = 1, phase: str = "train"):
        super().__init__()
        if any(isinstance(x, bool) or int(x) != x or x < 1
               for x in (num_classes, feature_dim, latent_dim, hidden_dim,
                         discriminator_steps, generator_steps)):
            raise ValueError("class/feature/latent/hidden dimensions and step counts must be positive integers")
        if latent_dim < num_classes:
            raise ValueError("latent_dim must be >= num_classes; first C coordinates represent labels")
        if not math.isfinite(warmup_ratio) or not 0 < warmup_ratio < 1:
            raise ValueError("warmup_ratio must lie strictly between zero and one")
        if any(not math.isfinite(x) or x < 0 for x in (encoder_coefficient, consistency_coefficient)):
            raise ValueError("loss coefficients must be finite and non-negative")
        if any(not math.isfinite(x) or x <= 0 for x in
               (discriminator_lr, generator_lr, prior_lr, adjacency_lr)):
            raise ValueError("private optimizer learning rates must be finite and positive")
        if phase not in {"train", "warmup", "main"}:
            raise ValueError("phase must be train, warmup or main")
        self.num_classes, self.feature_dim = int(num_classes), int(feature_dim)
        self.latent_dim, self.hidden_dim = int(latent_dim), int(hidden_dim)
        self.warmup_ratio = float(warmup_ratio)
        self.encoder_coefficient = float(encoder_coefficient)
        self.consistency_coefficient = float(consistency_coefficient)
        self.phase = phase
        self.discriminator_steps, self.generator_steps = int(discriminator_steps), int(generator_steps)
        self.optimizer_rates = dict(discriminator_lr=discriminator_lr, generator_lr=generator_lr,
                                    prior_lr=prior_lr, adjacency_lr=adjacency_lr)
        self.posterior_log_variance = nn.Linear(feature_dim, latent_dim)
        nn.init.zeros_(self.posterior_log_variance.weight)
        nn.init.zeros_(self.posterior_log_variance.bias)
        self.nuisance_mean = (nn.Linear(feature_dim, latent_dim - num_classes)
                              if latent_dim > num_classes else None)
        self.prior = NonlinearSCMPrior(num_classes, latent_dim, positive_prior)
        self.generator = nn.Sequential(nn.Linear(latent_dim, hidden_dim), nn.LeakyReLU(.2),
                                       nn.Linear(hidden_dim, feature_dim))
        self.discriminator = JointDiscriminator(feature_dim, latent_dim, hidden_dim)
        # Private game parameters are deliberately excluded from the shared
        # student optimizer. Frozen D still differentiates its input latent.
        for module in (self.prior, self.generator, self.discriminator):
            module.requires_grad_(False)
        self.register_buffer("discriminator_updates", torch.zeros((), dtype=torch.long))
        self.register_buffer("generator_updates", torch.zeros((), dtype=torch.long))
        self._optimizers = None
        self._optimizer_state_to_load = None
        self._pending_generator_batch = None
        self._last_generator_loss = 0.0

    def shared_parameters(self):
        yield from self.posterior_log_variance.parameters()
        if self.nuisance_mean is not None:
            yield from self.nuisance_mean.parameters()

    def _ensure_optimizers(self):
        if self._optimizers is None:
            rates = self.optimizer_rates
            self._optimizers = {
                "discriminator": torch.optim.Adam(self.discriminator.parameters(), lr=rates["discriminator_lr"]),
                "generator": torch.optim.Adam(self.generator.parameters(), lr=rates["generator_lr"]),
                "adjacency": torch.optim.Adam([self.prior.adjacency], lr=rates["adjacency_lr"]),
                "prior": torch.optim.Adam([p for name, p in self.prior.named_parameters()
                                            if name != "adjacency"], lr=rates["prior_lr"]),
            }
        if self._optimizer_state_to_load is not None:
            for name, state in self._optimizer_state_to_load.items():
                self._optimizers[name].load_state_dict(state)
            self._optimizer_state_to_load = None

    def get_extra_state(self):
        return {"version": 1,
                "optimizers": ({name: opt.state_dict() for name, opt in self._optimizers.items()}
                               if self._optimizers is not None else self._optimizer_state_to_load),
                "last_generator_loss": self._last_generator_loss}

    def set_extra_state(self, state):
        if not isinstance(state, dict) or state.get("version") != 1:
            raise ValueError("Unsupported PCLP strategy checkpoint state")
        optimizer_state = state.get("optimizers")
        if optimizer_state is not None and set(optimizer_state) != {"discriminator", "generator", "adjacency", "prior"}:
            raise ValueError("Incomplete PCLP private optimizer state")
        self._optimizers = None
        self._optimizer_state_to_load = optimizer_state
        self._pending_generator_batch = None
        self._last_generator_loss = float(state.get("last_generator_loss", 0))

    def is_warmup(self, step: int, total_steps: int) -> bool:
        # The shared project uses one-based optimizer steps. Reserve at least
        # one warmup and one main update in a short integration run.
        if total_steps < 2 or step < 0 or step > total_steps:
            raise ValueError("PCLP needs >=2 steps; shared step must be in [0,total_steps]")
        if self.phase != "train":
            return self.phase == "warmup"
        warmup_steps = max(1, min(total_steps - 1, int(total_steps * self.warmup_ratio)))
        return max(1, int(step)) <= warmup_steps

    def _validate_features(self, features: Optional[Tensor], logits: Tensor) -> Tensor:
        if features is None or features.shape != (logits.shape[0], self.feature_dim):
            raise ValueError(f"PCLP needs aligned pooled features [B,{self.feature_dim}]")
        if not torch.isfinite(features).all() or not torch.isfinite(logits).all():
            raise ValueError("PCLP features and logits must be finite")
        return features.float()

    def _posterior(self, features: Tensor, logits: Tensor, sample: bool = True):
        means = logits.float()
        if self.nuisance_mean is not None:
            means = torch.cat((means, self.nuisance_mean(features)), dim=1)
        log_variance = self.posterior_log_variance(features).clamp(-8, 4)
        latent = means + torch.randn_like(means) * (.5 * log_variance).exp() if sample else means
        return latent, means, log_variance

    @staticmethod
    def _step_private(loss: Tensor, optimizers):
        if not torch.isfinite(loss):
            raise FloatingPointError("Non-finite PCLP adversarial objective")
        for optimizer in optimizers:
            optimizer.zero_grad(set_to_none=True)
        loss.backward()
        parameters = [p for opt in optimizers for group in opt.param_groups for p in group["params"]]
        if any(p.grad is not None and not torch.isfinite(p.grad).all() for p in parameters):
            for optimizer in optimizers:
                optimizer.zero_grad(set_to_none=True)
            raise FloatingPointError("Non-finite PCLP private optimizer gradient")
        for optimizer in optimizers:
            optimizer.step()
            optimizer.zero_grad(set_to_none=True)

    def after_student_update(self):
        """Fresh G/SCM gradient after E, with D parameters held fixed."""
        if self._pending_generator_batch is None:
            return
        batch_size, device = self._pending_generator_batch
        self._ensure_optimizers()
        with torch.enable_grad(), torch.autocast(device_type=device.type, enabled=False), \
                _trainable((self.generator, self.prior), True), _trainable((self.discriminator,), False):
            for _ in range(self.generator_steps):
                noise = torch.randn(batch_size, self.latent_dim, device=device)
                latent = self.prior(noise)
                generated = self.generator(latent)
                score = self.discriminator(generated, latent)
                # exp(score).clamp(.5,2), evaluated without gradients, is the
                # official clipped density ratio; clamp before exp is stable.
                ratio = score.detach().clamp(math.log(.5), math.log(2)).exp()
                loss = -(ratio * score).mean()
                self._step_private(loss, [self._optimizers[k] for k in ("generator", "adjacency", "prior")])
                self.generator_updates.add_(1)
                self._last_generator_loss = float(loss.detach())
        self._pending_generator_batch = None

    def on_student_update_skipped(self):
        """Discard the pending generator update when GradScaler skips E."""
        self._pending_generator_batch = None

    def forward(self, weak_logits: Tensor, strong_logits: Tensor, *, step: int,
                total_steps: int, labeled_logits: Optional[Tensor] = None,
                labeled_targets: Optional[Tensor] = None,
                weak_features: Optional[Tensor] = None,
                strong_features: Optional[Tensor] = None,
                labeled_weak_features: Optional[Tensor] = None,
                sample_indices: Optional[Tensor] = None, **kwargs):
        if (weak_logits.ndim != 2 or weak_logits.shape != strong_logits.shape
                or weak_logits.shape[1] != self.num_classes or weak_logits.shape[0] < 1):
            raise ValueError("PCLP weak/strong logits must have matching [B,C] shapes")
        if not torch.isfinite(weak_logits).all():
            raise ValueError("PCLP teacher logits must be finite")
        strong = self._validate_features(strong_features, strong_logits)
        warmup = self.is_warmup(step, total_steps)
        # All Bernoulli soft targets are used; PCLP has no confidence mask.
        target = weak_logits.detach().float().sigmoid()
        element_loss = F.binary_cross_entropy_with_logits(strong_logits.float(), target, reduction="none")
        unsupervised = element_loss.mean() * self.consistency_coefficient
        regularizer = strong_logits.float().sum() * 0
        stats: Dict[str, float] = {
            "pclp_warmup": float(warmup), "util_ratio": 1.,
            "util_pos_ratio": float((target >= .5).float().mean()),
            "util_neg_ratio": float((target < .5).float().mean()), "util_ignore_ratio": 0.,
            "pseudo_pos_threshold_mean": .5, "pseudo_neg_threshold_mean": .5,
            "pclp_discriminator_loss": 0., "pclp_encoder_adversarial_loss": 0.,
            "pclp_generator_loss_previous": self._last_generator_loss,
            "pclp_discriminator_updates": float(self.discriminator_updates),
            "pclp_generator_updates": float(self.generator_updates),
        }
        if not warmup:
            if self._pending_generator_batch is not None:
                raise RuntimeError("PCLP after_student_update hook was not called after the preceding warmup step")
            return unsupervised, regularizer, stats
        if self._pending_generator_batch is not None:
            raise RuntimeError("Call PCLP after_student_update exactly once after each successful shared optimizer update")
        if labeled_logits is None or labeled_targets is None:
            raise ValueError("PCLP warmup needs the labeled-training logits and labels")
        if labeled_logits.ndim != 2 or labeled_logits.shape[1] != self.num_classes:
            raise ValueError("PCLP labeled logits must have shape [B,C]")
        labeled = self._validate_features(labeled_weak_features, labeled_logits)
        if labeled_targets.shape != labeled_logits.shape or ((labeled_targets != 0) & (labeled_targets != 1)).any():
            raise ValueError("PCLP labeled targets must be an aligned binary matrix")
        # Shared strong features retain the encoder gradient. Using the strong
        # unlabeled view here is a disclosed augmentation change from main.py's
        # trainable weak view (the comparison's weak branch is an EMA teacher).
        features = torch.cat((labeled, strong), dim=0)
        logits = torch.cat((labeled_logits.float(), strong_logits.float()), dim=0)
        self._ensure_optimizers()
        with torch.enable_grad(), torch.autocast(device_type=features.device.type, enabled=False):
            with _trainable((self.discriminator,), True), _trainable((self.generator, self.prior), False):
                for _ in range(self.discriminator_steps):
                    with torch.no_grad():
                        inferred, _, _ = self._posterior(features.detach(), logits.detach())
                        prior_latent = self.prior(torch.randn(features.shape[0], self.latent_dim, device=features.device))
                        generated = self.generator(prior_latent)
                    encoder_score = self.discriminator(features.detach(), inferred.detach())
                    generator_score = self.discriminator(generated.detach(), prior_latent.detach())
                    discriminator_loss = F.softplus(generator_score).mean() + F.softplus(-encoder_score).mean()
                    self._step_private(discriminator_loss, [self._optimizers["discriminator"]])
                    self.discriminator_updates.add_(1)
            # No optimizer step/mutation of the discriminator is permitted
            # between construction and backward of this shared encoder graph.
            with _trainable((self.discriminator, self.generator, self.prior), False):
                latent, means, log_variance = self._posterior(features, logits)
                # The observed feature is held fixed on this branch, just as
                # observed pixels are fixed in the original image-space BGM.
                # The shared backbone still receives gradients through q(z|f).
                encoder_loss = self.discriminator(features.detach(), latent).mean()
                regularizer = self.encoder_coefficient * encoder_loss
            self._pending_generator_batch = (features.shape[0], features.device)
        stats.update(pclp_discriminator_loss=float(discriminator_loss.detach()),
                     pclp_encoder_adversarial_loss=float(encoder_loss.detach()),
                     pclp_posterior_variance=float(log_variance.detach().exp().mean()),
                     pclp_scm_edge_norm=float((self.prior.adjacency.detach().tanh() * self.prior.dag_mask).norm()),
                     pclp_discriminator_updates=float(self.discriminator_updates))
        return unsupervised, regularizer, stats
