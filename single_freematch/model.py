"""Independent ResNet classifier for single-label FreeMatch.

Only this new package is used: the existing multi-label models are not imported.
ImageNet V1 initialization is explicit so training and reconstruction are stable.
"""
from numbers import Integral

from torch import nn
from torchvision import models


_BACKBONES = {
    "resnet18": (models.resnet18, models.ResNet18_Weights.IMAGENET1K_V1),
    "resnet34": (models.resnet34, models.ResNet34_Weights.IMAGENET1K_V1),
    "resnet50": (models.resnet50, models.ResNet50_Weights.IMAGENET1K_V1),
    "resnet101": (models.resnet101, models.ResNet101_Weights.IMAGENET1K_V1),
}


def build_model(num_classes, backbone="resnet101", pretrained=True):
    """Return a ResNet with a linear [feature_dim, num_classes] classifier.

    The output is raw logits. Training uses softmax cross-entropy; prediction
    uses a single argmax. Set ``pretrained=False`` when restoring a checkpoint
    to avoid any network access or dependency on a local ImageNet cache.
    """
    if isinstance(num_classes, bool) or not isinstance(num_classes, Integral) or num_classes < 1:
        raise ValueError("num_classes must be a positive integer")
    if not isinstance(backbone, str) or backbone.lower() not in _BACKBONES:
        raise ValueError(f"backbone must be one of {tuple(_BACKBONES)}")
    if not isinstance(pretrained, bool):
        raise ValueError("pretrained must be a boolean")
    constructor, weights = _BACKBONES[backbone.lower()]
    model = constructor(weights=weights if pretrained else None)
    model.fc = nn.Linear(model.fc.in_features, int(num_classes))
    return model
