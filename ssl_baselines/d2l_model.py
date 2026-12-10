"""Global/patch and generation/utilization decoupling for the D2L MUSeg port.

Reference: https://github.com/JiahaoXxX/SSMLL-D2L_MAT/blob/main/run_main.py
The official run_main.py aggregates patch *logits* with spatial softmax, then
averages global/local logits before sigmoid. We follow that released code;
Eq. (4) in the ECCV paper describes aggregation in probability notation.

MUSeg adaptation: retain the supplied backbone, pooling and graph classifiers.
Four independently trainable copies of its classifier replace the four linear
heads of the original ResNet. All four share the same fixed label graph. Image
patches are cut/resized from the already augmented input tensor; the released
loader instead crops the raw image and independently augments its patches.
This ordering difference and the five-view computational cost must be reported.
"""
import copy
import math

import torch
from torch import nn
from torch.nn import functional as F


class _GraphHead(nn.Module):
    def __init__(self, base):
        super().__init__()
        self.gc1 = copy.deepcopy(base.gc1)
        self.gc2 = copy.deepcopy(base.gc2)
        self.relu = copy.deepcopy(base.relu)
        self.inp = nn.Parameter(base.inp.detach().clone(), requires_grad=base.inp.requires_grad)

    def forward(self, feature, adjacency):
        weights = self.gc2(self.relu(self.gc1(self.inp, adjacency)), adjacency)
        return F.linear(feature, weights)


class _LinearHead(nn.Module):
    def __init__(self, base):
        super().__init__()
        self.fc = copy.deepcopy(base.fc)

    def forward(self, feature, adjacency=None):
        return self.fc(feature)


def aggregate_patch_logits(patch_logits, temperature=1.0):
    """[B, patches, C] -> [B, C], exactly the released spatial weighting."""
    if patch_logits.ndim != 3 or patch_logits.shape[1] == 0:
        raise ValueError("patch_logits must have shape [B, nonempty patches, C]")
    if not math.isfinite(temperature) or temperature <= 0:
        raise ValueError("patch_temperature must be finite and positive")
    logits = patch_logits.float()
    return (torch.softmax(logits / temperature, dim=1) * logits).sum(dim=1)


class D2LMATModel(nn.Module):
    """Shared visual features and four independent global/local classifiers."""

    def __init__(self, base_model, grid_perside=2, patch_temperature=1.0, patch_resize=True):
        super().__init__()
        if isinstance(grid_perside, bool) or int(grid_perside) != grid_perside or grid_perside < 1:
            raise ValueError("grid_perside must be a positive integer")
        if not math.isfinite(patch_temperature) or patch_temperature <= 0:
            raise ValueError("patch_temperature must be finite and positive")
        if not isinstance(patch_resize, bool):
            raise ValueError("patch_resize must be boolean")
        if not hasattr(base_model, "features") or not hasattr(base_model, "pooling"):
            raise ValueError("D2L requires a backbone exposing features and pooling")
        self.features, self.pooling = base_model.features, base_model.pooling
        self.num_classes = int(base_model.num_classes)
        self.grid_perside = int(grid_perside)
        self.patch_temperature = float(patch_temperature)
        self.patch_resize = patch_resize
        self.is_graph_head = all(hasattr(base_model, name) for name in ("gc1", "gc2", "inp", "adj", "A"))
        if self.is_graph_head:
            # Preserve the graph validator's original top-level buffer names.
            self.register_buffer("A", base_model.A.detach().clone())
            self.register_buffer("adj", base_model.adj.detach().clone())
            classifier = _GraphHead(base_model)
        elif hasattr(base_model, "fc") and isinstance(base_model.fc, nn.Linear):
            classifier = _LinearHead(base_model)
        else:
            raise ValueError("D2L supports the project's graph or linear ResNet classifiers")
        self.generation_global = classifier
        self.generation_local = copy.deepcopy(classifier)
        self.utilization_global = copy.deepcopy(classifier)
        self.utilization_local = copy.deepcopy(classifier)
        for name in ("image_normalization_mean", "image_normalization_std"):
            if hasattr(base_model, name):
                setattr(self, name, copy.deepcopy(getattr(base_model, name)))

    @torch.no_grad()
    def transfer_utilization_heads(self):
        """Call after warmup weights load, before creating/synchronizing EMA."""
        self.utilization_global.load_state_dict(self.generation_global.state_dict())
        self.utilization_local.load_state_dict(self.generation_local.state_dict())

    def _pooled(self, images):
        return self.pooling(self.features(images)).flatten(1)

    def _patches(self, images):
        height, width = images.shape[-2:]
        grid = self.grid_perside
        if height < grid or width < grid:
            raise ValueError("Image height/width must be at least grid_perside")
        for row in range(grid):
            for column in range(grid):
                patch = images[..., row * height // grid:(row + 1) * height // grid,
                               column * width // grid:(column + 1) * width // grid]
                if self.patch_resize:
                    patch = F.interpolate(patch, size=(height, width), mode="bilinear", align_corners=False)
                yield patch

    def forward_with_features(self, images):
        if images.ndim != 4 or images.shape[0] == 0:
            raise ValueError("D2L expects nonempty [B, channels, H, W] images")
        adjacency = self.adj if self.is_graph_head else None
        global_feature = self._pooled(images)
        gen_global = self.generation_global(global_feature, adjacency).float()
        util_global = self.utilization_global(global_feature, adjacency).float()
        gen_patches, util_patches = [], []
        # Sequential patch backbone calls avoid a single 5*B-sized activation
        # allocation. Gradient graphs for all strong patches are still retained.
        for patch in self._patches(images):
            feature = self._pooled(patch)
            gen_patches.append(self.generation_local(feature, adjacency))
            util_patches.append(self.utilization_local(feature, adjacency))
        gen_local = aggregate_patch_logits(torch.stack(gen_patches, dim=1), self.patch_temperature)
        util_local = aggregate_patch_logits(torch.stack(util_patches, dim=1), self.patch_temperature)
        logits = (gen_global + gen_local) / 2
        return logits, {"gen_global": gen_global, "gen_local": gen_local,
                        "util_global": util_global, "util_local": util_local}

    def forward(self, images):
        # Inference/calibration always use clean-label generation heads.
        return self.forward_with_features(images)[0]

    def get_config_optim(self, lr, lrp):
        heads = [self.generation_global, self.generation_local,
                 self.utilization_global, self.utilization_local]
        return [{"params": self.features.parameters(), "lr": lr * lrp},
                {"params": [p for head in heads for p in head.parameters()], "lr": lr}]


def build_comparison_model(base_model, options=None):
    options = dict(options or {})
    return D2LMATModel(base_model, grid_perside=options.get("grid_perside", 2),
                       patch_temperature=options.get("patch_temperature", 1.0),
                       patch_resize=options.get("patch_resize", True))
