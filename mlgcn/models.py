# -*- coding: utf-8 -*-
"""
ML-GCN model definitions adapted for the private multi-label dataset.

Source / reference:
  - ML-GCN (megvii-research/ML-GCN): https://github.com/megvii-research/ML-GCN.git
  - The prior (already working) implementation in D:\\freematch_mlgcn\\semilearn\\nets\\models_mlgcn.py

Provided components
-------------------
  * GCNResnet   — the graph-based classifier (ML-GCN) applied on top of a ResNet backbone.
  * GCNResnetIdentity — the same classifier with identity adjacency (no cross-label propagation).
  * build_model — factory for 'gcn', 'gcn_identity', 'gap' and 'gmp'.
                  'gap' / 'gmp' serve as ablation baselines (no label-correlation graph + no GCN head).

Key design notes
----------------
  * Backbone is configurable (resnet18/34/50/101). The GCN output dim is tied to the backbone
    feature dim (2048 for resnet50/101, 512 for resnet18/34) so that the diagram dimension matches.
  * Adjacency matrix is pre-computed from ``adj_file`` (a pickle ``{"P": [C, C]}`` conditional-probability
    matrix), binarised with threshold ``t``, column-reweighted with the official ML-GCN rule,
    given unit self-loops and transpose-normalised, then registered as a non-trainable buffer.
  * ``inp`` (optional GloVe word embeddings [C, in_channel]) is used as the *learnable* initial label
    embedding fed into the GCN.
  * GMP (global max pooling) is used by default, matching the original ML-GCN paper.
"""
import json
import math
import os
import pickle

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import torchvision.models as models
from torch.nn import Parameter


# 标签关系图构建，得到P -> [C, C]
def label_cooccurrence_from_annotations(anno_path, num_classes, smoothing=0.0, self_loop=True):
    """Build ``P`` from selected annotation records or a legacy JSON file path.

    Training must pass ``train_lb.img_list`` so hidden labels are never consulted.
    A JSON path remains supported for standalone/full-supervision utilities.
    The conditional probability is the ML-GCN convention:

        P[i, j] = P(label j present | label i present) = co_count(i, j) / count(i)

    where ``co_count(i, j)`` counts images containing **both** labels. The diagonal is 1.0
    automatically (a label always co-occurs with itself). Optional additive ``smoothing`` avoids
    the 0/0 on very rare classes. Returns a numpy ``[C, C]`` float32 matrix of P values.

    No annotation files are opened when an in-memory record iterable is supplied.
    """
    if num_classes <= 0:
        raise ValueError("num_classes must be positive")
    if not np.isfinite(smoothing) or smoothing < 0:
        raise ValueError("adjacency smoothing must be finite and non-negative")
    if isinstance(anno_path, (str, os.PathLike)):
        with open(anno_path, "r", encoding="utf-8") as f:
            annos = json.load(f)
    else:
        annos = anno_path

    co = np.zeros((num_classes, num_classes), dtype=np.float64)
    cnt = np.zeros((num_classes,), dtype=np.float64)
    for item in annos:
        labels = sorted({int(x) for x in item["labels"]})
        if not labels:
            continue
        if labels[0] < 0 or labels[-1] >= num_classes:
            raise ValueError(f"class id outside [0, {num_classes}): {labels}")
        cnt[labels] += 1.0
        for i in labels:
            for j in labels:
                co[i, j] += 1.0

    P = np.zeros((num_classes, num_classes), dtype=np.float64)
    for i in range(num_classes):
        if cnt[i] > 0:
            P[i] = (co[i] + smoothing) / (cnt[i] + smoothing)
        else:
            P[i] = smoothing / (smoothing + 1e-7) if smoothing > 0 else 0.0
    if self_loop:
        np.fill_diagonal(P, 1.0)
    return P.astype(np.float32)


# ---------------------------------------------------------------------------
# Adjacency matrix construction (adapted from the official ML-GCN util.py)
# ---------------------------------------------------------------------------
def gen_A(num_classes, t, adj_source):
    """Threshold label probabilities and apply the official ML-GCN column re-weighting.

    ``adj_source`` may be any of:
      * a path to a pickle ``{"P": [C, C]}``  (the original custom_adj.pkl style)
      * a mapping / dict carrying the key "P"
      * a numpy [C, C] conditional-probability matrix directly (e.g. from
        :func:`label_cooccurrence_from_annotations`).

    P[i, j] = P(label j | label i). Its diagonal is excluded before counting
    edges, since this project includes self-occurrence in P. Each non-empty
    column shares a total neighbour weight of approximately 0.25 (the official
    1e-6 denominator stabiliser is retained), then unit self-loops are added.
    This A is paired with the transpose normalisation in :func:`gen_adj`.
    """
    if isinstance(adj_source, (str, os.PathLike)):
        with open(adj_source, "rb") as f:
            result = pickle.load(f)
        P = result["P"]
    elif isinstance(adj_source, dict):
        P = adj_source.get("P", adj_source)
    else:
        P = adj_source
    P = np.asarray(P, dtype=np.float32)  # conditional probability matrix, values in [0, 1]
    if P.shape != (num_classes, num_classes):
        raise ValueError(f"expected label probabilities of shape {(num_classes, num_classes)}, got {P.shape}")
    if not np.isfinite(P).all():
        raise ValueError("label probabilities must be finite")
    A = (P >= t).astype(np.float32)
    np.fill_diagonal(A, 0.0)

    # Official util.py: column neighbour budget 0.25, followed by A + I.
    A = A * 0.25 / (A.sum(axis=0, keepdims=True) + 1e-6)
    A += np.eye(num_classes, dtype=np.float32)
    return A


# 对P进行gen_A阈值化，邻居权重处理得到A
def build_adjacency_from_annotations(anno_path, num_classes, t=0.4, **kw):
    """One-shot: rebuild the binarised/re-weighted ML-GCN adjacency from train annotations.

    Equivalent to :func:`gen_A` applied to :func:`label_cooccurrence_from_annotations`, i.e. it
    returns the *re-weighted* adjacency matrix (before the transpose normalisation in
    ``GCNResnet``). Prefer passing ``label_cooccurrence_from_annotations(...)`` to ``build_model``
    so the model performs the normalisation itself.
    """
    P = label_cooccurrence_from_annotations(anno_path, num_classes, **kw)
    return gen_A(num_classes, t, P)


# 按官方 ML-GCN 对 A 转置并归一化，得到传播矩阵
def gen_adj(A):
    """Official ML-GCN normalisation: D^{-1/2} A.T D^{-1/2}.

    D uses row sums of A before transposition, matching official util.py.
    Thus A[i, j] propagates features from label i to label j in ``adj @ H``.
    """
    D = torch.sum(A, dim=1)
    D = torch.pow(D, -0.5)
    D[torch.isinf(D)] = 0.0
    D = torch.diag(D)
    adj = torch.matmul(torch.matmul(A, D).t(), D)
    return adj


def load_clip_class_embeddings(class_names, model_name="openai/clip-vit-base-patch32",
                               device=None, batch_size=32, local_files_only=False):
    """Encode ``class_names`` (list[str]) with a CLIP text encoder into ``[C, d]`` float32.

    Uses HuggingFace ``transformers`` (``CLIPModel`` + ``CLIPProcessor``); the returned vector is
    L2-normalised. The embedding dim ``d`` is taken from the model (e.g. 512 for ViT-B/32, 768 for
    ViT-L/14) and is inferred by ``build_model``/``GCNResnet`` so it always matches the first GCN
    layer.

    .. note:: First use needs the CLIP weights.
        * Online: ``local_files_only=False`` (default) downloads the model from the HF hub once.
        * Offline / already downloaded: pass ``local_files_only=True`` (fails fast, no network),
          after e.g. ``python -c "from transformers import CLIPModel; CLIPModel.from_pretrained('openai/clip-vit-base-patch32')"``.

    If the model cannot be loaded (e.g. offline and not cached), a random ``[C, 512]`` embedding is
    returned so training can still proceed — inspect the warning before trusting it.
    """
    try:
        import os as _os
        _os.environ.setdefault("HF_HUB_DOWNLOAD_TIMEOUT", "15")  # bound per-request timeout
        import torch
        from transformers import CLIPModel, CLIPProcessor
        dev = device or ("cuda" if torch.cuda.is_available() else "cpu")
        # model = CLIPModel.from_pretrained(model_name, local_files_only=local_files_only)
        # processor = CLIPProcessor.from_pretrained(model_name, local_files_only=local_files_only)
        model = CLIPModel.from_pretrained("/root/autodl-tmp/free_mlgcn/clip_model")
        processor = CLIPProcessor.from_pretrained("/root/autodl-tmp/free_mlgcn/clip_model")
        model.to(dev).eval()
        texts = [f"a photo of {name}" for name in class_names]
        embs = []
        with torch.no_grad():
            for i in range(0, len(texts), batch_size):
                chunk = texts[i:i + batch_size]
                inputs = processor(text=chunk, return_tensors="pt", padding=True).to(dev)
                feats = model.get_text_features(**inputs)
                feats = feats / feats.norm(dim=-1, keepdim=True)
                embs.append(feats.cpu().numpy())
        return np.concatenate(embs, axis=0).astype(np.float32)
    except Exception as e:
        print(f"[models] WARNING: CLIP text embedding failed ({e}); falling back to random init.")
        return np.random.randn(len(class_names), 512).astype(np.float32)


class GraphConvolution(nn.Module):
    """GCN layer with optional (broadcastable) bias, as used by ML-GCN.
        support = input @ weight
        output = adj @ support
        即 H′ = AHW
    """

    def __init__(self, in_features, out_features, bias=False):
        super(GraphConvolution, self).__init__()
        self.in_features = in_features
        self.out_features = out_features
        self.weight = Parameter(torch.Tensor(in_features, out_features))
        if bias:
            self.bias = Parameter(torch.Tensor(1, 1, out_features))
        else:
            self.register_parameter("bias", None)
        self.reset_parameters()

    def reset_parameters(self):
        stdv = 1.0 / math.sqrt(self.weight.size(1))
        self.weight.data.uniform_(-stdv, stdv)
        if self.bias is not None:
            self.bias.data.uniform_(-stdv, stdv)

    def forward(self, input, adj):
        support = torch.matmul(input, self.weight)
        output = torch.matmul(adj, support)
        if self.bias is not None:
            return output + self.bias
        return output


class GlobalMaxPool2d(nn.Module):
    """Global max with first-maximum gradients and deterministic CUDA backward.

    AdaptiveMaxPool2d(1) has no deterministic CUDA backward in some PyTorch
    versions. Reducing over the flattened spatial dimensions preserves its
    finite-input values, tie-breaking, output shape, and parameter-free state.
    """

    def forward(self, x):
        return x.flatten(start_dim=-2).max(dim=-1, keepdim=True).values.unsqueeze(-1)


class GCNResnet(nn.Module):
    """ML-GCN: ResNet backbone -> GMP -> matmul(label graph features)."""

    def __init__(self, model, num_classes, in_channel=300, t=0.4,
                 adj_file=None, inp=None, gcn_hidden=1024, feature_dim=2048,
                 pooling="max", mean=None, std=None):
        super(GCNResnet, self).__init__()
        self.features = nn.Sequential(
            model.conv1, model.bn1, model.relu, model.maxpool,
            model.layer1, model.layer2, model.layer3, model.layer4,
        )
        self.num_classes = num_classes
        # ML-GCN paper uses global max pooling (GMP).
        if inp is not None:
            in_channel = inp.shape[1]
        self.pooling = GlobalMaxPool2d() if pooling == "max" else nn.AdaptiveAvgPool2d(1)

        self.gc1 = GraphConvolution(in_channel, gcn_hidden)  # 300 -> 1024
        self.gc2 = GraphConvolution(gcn_hidden, feature_dim)  # 1024 -> 2048
        self.relu = nn.LeakyReLU(0.2)

        # Pre-compute + register the normalised adjacency matrix (non-trainable buffer).
        if adj_file is not None:
            _adj = gen_A(num_classes, t, adj_file)
            A = torch.from_numpy(_adj).float()
            self.register_buffer("A", A)
            adj_final = gen_adj(A).detach()
            self.register_buffer("adj", adj_final)
        else:
            # Fallback: identity adjacency (no label-correlation graph used).
            A = torch.eye(num_classes)
            self.register_buffer("A", A)
            self.register_buffer("adj", torch.eye(num_classes))

        # Word embeddings as learnable parameters (GloVe or random).
        if inp is not None:
            if isinstance(inp, np.ndarray):
                inp = torch.from_numpy(inp).float()
            self.inp = nn.Parameter(inp.clone(), requires_grad=True)
        else:
            self.inp = nn.Parameter(torch.randn(num_classes, in_channel), requires_grad=True)
            print("[models] WARNING: random label embedding used; pass GloVe for best results.")

        self.image_normalization_mean = mean if mean is not None else [0.2318, 0.2274, 0.2761]
        self.image_normalization_std = std if std is not None else [0.2077, 0.2220, 0.2262]

    def forward(self, x):
        # 输入 x = [B,3,H,W]
        feature = self.features(x)                  # ResNet->(B, feature_dim, h, w)
        feature = self.pooling(feature)             # 全局池化->(B, feature_dim, 1, 1)
        feature = feature.view(feature.size(0), -1) # 拉平 -> (B, feature_dim)

        inp = self.inp  # (C, in_channel)
        adj = self.adj  # (C, C)

        x_gcn = self.gc1(inp, adj)  # 隐藏层gc1->(C, gcn_hidden)
        x_gcn = self.relu(x_gcn)
        x_gcn = self.gc2(x_gcn, adj)  # 隐藏层gc2->(C, feature_dim)
        x_gcn = x_gcn.transpose(0, 1)  # (C, feature_dim) -> (feature_dim, C)

        logits = torch.matmul(feature, x_gcn)  # (B, feature_dim)×(feature_dim, C) -> (B, C)
        return logits  # logits，而不是概率。

    def get_config_optim(self, lr, lrp):
        return [
            {"params": self.features.parameters(), "lr": lr * lrp},
            {"params": self.gc1.parameters(), "lr": lr},
            {"params": self.gc2.parameters(), "lr": lr},
            {"params": self.inp, "lr": lr},
        ]


# ---------------------------------------------------------------------------
# Identity-graph ablation: retain both GCN layers and learnable label embeddings.
# ---------------------------------------------------------------------------
class GCNResnetIdentity(GCNResnet):
    """ML-GCN with A = adj = I, preserving all trainable model components.

    The supplied label graph is deliberately ignored, even if it is a path.
    Only label-to-label propagation changes; the backbone, pooling, embeddings,
    GCN weights, forward computation and optimizer groups are inherited.
    """

    def __init__(self, model, num_classes, in_channel=300, t=0.4,
                 adj_file=None, inp=None, gcn_hidden=1024, feature_dim=2048,
                 pooling="max", mean=None, std=None):
        super().__init__(
            model, num_classes, in_channel=in_channel, t=t,
            adj_file=None, inp=inp, gcn_hidden=gcn_hidden,
            feature_dim=feature_dim, pooling=pooling, mean=mean, std=std,
        )

    def _load_from_state_dict(self, state_dict, prefix, local_metadata, strict,
                              missing_keys, unexpected_keys, error_msgs):
        # Training/evaluation restore these buffers from checkpoints. Reject a
        # correlated graph instead of silently undoing the identity ablation.
        for name in ("A", "adj"):
            value = state_dict.get(prefix + name)
            if value is None:
                continue  # Let PyTorch handle missing keys under its strict flag.
            if (not isinstance(value, torch.Tensor)
                    or value.shape != (self.num_classes, self.num_classes)
                    or not torch.equal(value, torch.eye(
                        self.num_classes, dtype=value.dtype, device=value.device))):
                error_msgs.append(f"{prefix}{name} must be an identity matrix for gcn_identity")
                return
        super()._load_from_state_dict(
            state_dict, prefix, local_metadata, strict,
            missing_keys, unexpected_keys, error_msgs,
        )


# ---------------------------------------------------------------------------
# Plain baselines: same backbone + GMP/GAP, two-layer classification head.
# ---------------------------------------------------------------------------
class PlainResNet(nn.Module):
    """ResNet -> pooling -> Linear -> LeakyReLU -> Linear -> class logits.

    Both linear layers share the existing bias flag. The factory reuses
    gcn_hidden as the head's hidden dimension for the classifier comparison.
    """

    def __init__(self, model, num_classes, pooling="max", bias=True,
                 mean=None, std=None, hidden_dim=1024):
        super(PlainResNet, self).__init__()
        if isinstance(hidden_dim, bool) or not isinstance(hidden_dim, int) or hidden_dim < 1:
            raise ValueError("hidden_dim must be a positive integer")
        self.features = nn.Sequential(
            model.conv1, model.bn1, model.relu, model.maxpool,
            model.layer1, model.layer2, model.layer3, model.layer4,
        )
        self.num_classes = num_classes
        self.pooling = GlobalMaxPool2d() if pooling == "max" else nn.AdaptiveAvgPool2d(1)
        self.fc = nn.Sequential(
            nn.Linear(self._feat_dim(model), hidden_dim, bias=bias),
            nn.LeakyReLU(0.2),
            nn.Linear(hidden_dim, num_classes, bias=bias),
        )
        for layer in self.fc:
            if isinstance(layer, nn.Linear):
                self.reset_parameters(layer=layer)
        self.image_normalization_mean = mean if mean is not None else [0.2318, 0.2274, 0.2761]
        self.image_normalization_std = std if std is not None else [0.2077, 0.2220, 0.2262]

    @staticmethod
    def _feat_dim(model):
        # Read the out-channels of the last block (layer4).
        try:
            return model.layer4[-1].conv3.out_channels
        except Exception:
            return model.fc.in_features

    @staticmethod
    def reset_parameters(layer):
        stdv = 1.0 / math.sqrt(layer.weight.size(1))
        layer.weight.data.uniform_(-stdv, stdv)
        if layer.bias is not None:
            layer.bias.data.uniform_(-stdv, stdv)

    def forward(self, x):
        feature = self.features(x)                      # ResNet->(B, feature_dim, h, w)
        feature = self.pooling(feature)                 # 全局池化->(B, feature_dim, 1, 1)
        feature = feature.view(feature.size(0), -1)     # 拉平 -> (B, feature_dim)
        return self.fc(feature)                         # logits(B, C)

    def get_config_optim(self, lr, lrp):
        return [
            {"params": self.features.parameters(), "lr": lr * lrp},
            {"params": self.fc.parameters(), "lr": lr},
        ]


# ---------------------------------------------------------------------------
# Factory
# ---------------------------------------------------------------------------
BACKBONE_ARCHS = ("resnet18", "resnet34", "resnet50", "resnet101")


# 加载 ImageNet 预训练权重，同时兼容不同版本的 torchvision
def _backbone(name, pretrained=True):
    if name not in BACKBONE_ARCHS:
        raise ValueError(f"Unsupported backbone '{name}'. Choose one of {BACKBONE_ARCHS}.")
    fn = getattr(models, name)
    print(f"[models] initializing backbone={name}, pretrained={pretrained}", flush=True)
    # Use the modern torchvision `weights` API to avoid the `pretrained` deprecation.
    try:
        model = fn(weights="IMAGENET1K_V1" if pretrained else None)
    except TypeError:
        # Older torchvision fallback.
        model = fn(pretrained=pretrained)
    if pretrained:
        print(f"[models] loaded ImageNet pretrained weights: {name}/IMAGENET1K_V1", flush=True)
    else:
        print(f"[models] initialized {name} with random weights (pretrained=False)", flush=True)
    return model


def build_model(num_classes, backbone="resnet50", variant="gcn",
                pretrained=True, t=0.4, adj_file=None, inp=None,
                in_channel=300, gcn_hidden=1024, feature_dim=2048,
                pooling="max", mean=None, std=None):
    """
    Build a model by ``variant``:
      * 'gcn' → ML-GCN (graph head, default)
      * 'gcn_identity' → identical ML-GCN with identity adjacency
      * 'gap' → plain ResNet + global average pooling + two-layer head
      * 'gmp' → plain ResNet + global max pooling + two-layer head
    """
    prefix = {"resnet18": 512, "resnet34": 512, "resnet50": 2048, "resnet101": 2048}
    feat_dim = prefix[backbone] if backbone in prefix else feature_dim

    model = _backbone(backbone, pretrained=pretrained)

    if inp is not None:
        inp = np.asarray(inp, dtype=np.float32)
        in_channel = inp.shape[1]

    if variant == "gcn":
        return GCNResnet(model, num_classes,
                         in_channel=in_channel, t=t, adj_file=adj_file, inp=inp,
                         gcn_hidden=gcn_hidden, feature_dim=feat_dim,
                         pooling=pooling, mean=mean, std=std)
    elif variant == "gcn_identity":
        return GCNResnetIdentity(model, num_classes,
                                in_channel=in_channel, t=t, adj_file=adj_file, inp=inp,
                                gcn_hidden=gcn_hidden, feature_dim=feat_dim,
                                pooling=pooling, mean=mean, std=std)
    elif variant in ("gap", "gmp"):
        return PlainResNet(model, num_classes,
                           pooling=("avg" if variant == "gap" else "max"),
                           bias=(variant == "gap"), mean=mean, std=std,
                           hidden_dim=gcn_hidden)
    else:
        raise ValueError(f"Unknown variant '{variant}'.")


def load_class_embeddings(inp_file):
    """Load the GloVe-style class embeddings [C, d] from a pickle file."""
    with open(inp_file, "rb") as f:
        inp = pickle.load(f)
    return np.asarray(inp, dtype=np.float32)


if __name__ == "__main__":
    # Quick smoke test.
    import torch

    adj_file = r"dataset/custom_muti/custom_adj.pkl"
    inp_file = r"dataset/custom_muti/custom_glove_word2vec.pkl"
    inp = load_class_embeddings(inp_file)
    m = build_model(num_classes=15, backbone="resnet50", variant="gcn",
                    pretrained=False, t=0.4, adj_file=adj_file, inp=inp)
    x = torch.randn(8, 3, 224, 224)
    out = m(x)
    print("GCN output:", out.shape, "| params:", sum(p.numel() for p in m.parameters()))
    for v in ("gap", "gmp"):
        m2 = build_model(num_classes=15, backbone="resnet50", variant=v, pretrained=False)
        print(f"{v} output:", m2(x).shape)
