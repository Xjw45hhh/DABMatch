"""Cosine classifier for the BBAM comparison, retaining original model keys.

The paper uses an ordinary cosine head. This controlled MUSeg adaptation uses
the existing ML-GCN graph-generated class vectors (or existing linear vectors),
L2-normalizes both sides, and returns s * (cos(theta) - margin) as binary logits.
Inference uses these unbalanced logits: balancing depends on a known training
target and is therefore applied only inside BBAMStrategy's training loss.
No parameters or graph buffers are renamed; optimizer groups remain inherited.
"""
import math

import torch
from torch.nn import functional as F

from mlgcn.models import GCNResnet, PlainResNet


MODEL_OPTIONS = {"cos_norm", "cos_margin"}


def _cosine_output(model, embedding, classifier):
    # Angular statistics and acos losses are sensitive to half-precision
    # normalization near +/-1. Keep the small cosine head in float32 under AMP.
    with torch.autocast(device_type=embedding.device.type, enabled=False):
        cosine = F.normalize(embedding.float(), dim=-1, eps=1e-8) @ F.normalize(
            classifier.float(), dim=-1, eps=1e-8).T
        logits = model.bbam_cos_norm * (cosine - model.bbam_cos_margin)
    return logits, {"embedding": embedding.float(), "cosine": cosine,
                    "classifier": classifier.float()}


class BBAMGCNResnet(GCNResnet):
    def forward_with_features(self, images):
        embedding = self.pooling(self.features(images)).flatten(1)
        classifier = self.gc2(self.relu(self.gc1(self.inp, self.adj)), self.adj)
        return _cosine_output(self, embedding, classifier)

    def forward(self, images):
        return self.forward_with_features(images)[0]


class BBAMPlainResNet(PlainResNet):
    def forward_with_features(self, images):
        embedding = self.pooling(self.features(images)).flatten(1)
        return _cosine_output(self, embedding, self.fc.weight)

    def forward(self, images):
        return self.forward_with_features(images)[0]


def build_comparison_model(base_model, options=None):
    """Specialize the supplied model in memory, without changing disk sources."""
    options = dict(options or {})
    scale, margin = float(options.get("cos_norm", 20.0)), float(options.get("cos_margin", 0.4))
    if not math.isfinite(scale) or scale <= 0 or not math.isfinite(margin) or not -1 < margin < 1:
        raise ValueError("BBAM requires cos_norm > 0 and cos_margin in (-1, 1)")
    if isinstance(base_model, GCNResnet):
        base_model.__class__ = BBAMGCNResnet
    elif isinstance(base_model, PlainResNet):
        base_model.__class__ = BBAMPlainResNet
        if base_model.fc.bias is not None:
            base_model.fc.bias.requires_grad_(False)
    else:
        raise TypeError("BBAM supports the project's GCNResnet and PlainResNet models")
    for name, value in (("bbam_cos_norm", scale), ("bbam_cos_margin", margin)):
        if name in base_model._buffers:
            base_model._buffers[name].fill_(value)
        else:
            base_model.register_buffer(name, torch.tensor(value, dtype=torch.float32))
    return base_model
