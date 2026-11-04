# -*- coding: utf-8 -*-
"""Shared runtime helpers for multi-label classification analysis tools.

The command-line Grad-CAM and error-analysis programs intentionally share
this module so that checkpoint restoration, model reconstruction, class
selection, and threshold decisions cannot silently drift apart.
"""
from __future__ import annotations

import argparse
import csv
import math
import re
from collections.abc import Iterable, Mapping, Sequence
from pathlib import Path
from typing import Any

import numpy as np
import torch

from .models import build_model


DEFAULT_MEAN = [0.2318, 0.2274, 0.2761]
DEFAULT_STD = [0.2077, 0.2220, 0.2262]
MODEL_DEFAULTS = {
    "data_dir": r"dataset/custom_multi",
    "num_classes": 15,
    "backbone": "resnet101",
    "variant": "gcn",
    "gcn_t": 0.4,
    "gcn_hidden": 1024,
    "embedding": "glove",
    "emb_model": "openai/clip-vit-base-patch32",
    "img_size": 224,
    "labeled_ratio": 0.2,
    "split_mode": "by_prefix",
    "seed": 42,
}


def str2bool(value: Any) -> bool:
    """Parse a command-line boolean without treating every string as true."""
    if isinstance(value, bool):
        return value
    normalized = str(value).strip().lower()
    if normalized in ("1", "true", "yes", "on"):
        return True
    if normalized in ("0", "false", "no", "off"):
        return False
    raise argparse.ArgumentTypeError(f"invalid boolean value: {value!r}")


def source_value(source: Any, name: str) -> Any:
    """Read ``name`` from either a mapping or an attribute namespace."""
    if source is None:
        return None
    if isinstance(source, Mapping):
        return source.get(name)
    return getattr(source, name, None)


def resolve_model_args(
    args: Any,
    saved_args: Any = None,
    config_values: Any = None,
    inferred_values: Any = None,
) -> Any:
    """Resolve model settings with CLI > checkpoint > YAML > inference > defaults.

    Callers should declare model/data CLI arguments with a default of ``None``
    when an explicit command-line value must override checkpoint metadata.
    The namespace is updated in place and returned for convenience.
    """
    if args is None:
        raise TypeError("args must be a namespace or mapping-like object")
    for name, default in MODEL_DEFAULTS.items():
        if getattr(args, name, None) is not None:
            continue
        value = source_value(saved_args, name)
        if value is None:
            value = source_value(config_values, name)
        if value is None:
            value = source_value(inferred_values, name)
        setattr(args, name, default if value is None else value)
    return args


def extract_model_state(
    checkpoint: Any,
    use_ema: bool,
) -> tuple[Mapping[str, torch.Tensor], str]:
    """Extract a pure state dict from current, legacy, and raw checkpoints."""
    state = checkpoint.get("algorithm", checkpoint) if isinstance(checkpoint, Mapping) else checkpoint
    weights_source = "checkpoint root"
    if isinstance(state, Mapping):
        preferred_key = "ema_model" if use_ema else "model"
        if preferred_key in state and isinstance(state[preferred_key], Mapping):
            state = state[preferred_key]
            weights_source = preferred_key
        elif "model" in state and isinstance(state["model"], Mapping):
            state = state["model"]
            weights_source = "model"
        elif "state_dict" in state and isinstance(state["state_dict"], Mapping):
            state = state["state_dict"]
            weights_source = "state_dict"
        elif "model_state_dict" in state and isinstance(state["model_state_dict"], Mapping):
            state = state["model_state_dict"]
            weights_source = "model_state_dict"

    if not isinstance(state, Mapping) or not state:
        raise ValueError("checkpoint does not contain a model state dict")
    if not all(isinstance(value, torch.Tensor) for value in state.values()):
        raise ValueError(
            "could not identify a pure model state dict in the checkpoint; "
            "expected algorithm.model/ema_model, model, state_dict, or model_state_dict"
        )

    keys = list(state.keys())
    if keys and all(key.startswith("module.") for key in keys):
        state = {key[len("module."):]: value for key, value in state.items()}
        weights_source += " (module prefix removed)"
    return state, weights_source


def infer_model_settings(model_state: Mapping[str, torch.Tensor]) -> dict[str, Any]:
    """Infer architecture values encoded unambiguously in tensor names/shapes."""
    if not isinstance(model_state, Mapping) or not model_state:
        raise ValueError("model_state must be a non-empty state dict")

    inferred: dict[str, Any] = {}
    if "gc1.weight" in model_state and "gc2.weight" in model_state:
        inferred["variant"] = "gcn"
        inferred["gcn_hidden"] = int(model_state["gc1.weight"].shape[1])
        if "inp" in model_state:
            inferred["num_classes"] = int(model_state["inp"].shape[0])
            inferred["embedding_dim"] = int(model_state["inp"].shape[1])
        elif "A" in model_state:
            inferred["num_classes"] = int(model_state["A"].shape[0])
            inferred["embedding_dim"] = int(model_state["gc1.weight"].shape[0])
    elif "fc.weight" in model_state:
        inferred["variant"] = "gap" if "fc.bias" in model_state else "gmp"
        inferred["num_classes"] = int(model_state["fc.weight"].shape[0])

    stage_counts: dict[int, int] = {}
    has_bottleneck = False
    for key in model_state:
        match = re.match(r"^features\.(4|5|6|7)\.(\d+)\.", key)
        if match:
            stage = int(match.group(1))
            stage_counts[stage] = max(stage_counts.get(stage, 0), int(match.group(2)) + 1)
        if re.match(r"^features\.[4-7]\.\d+\.conv3\.weight$", key):
            has_bottleneck = True
    counts = tuple(stage_counts.get(stage, 0) for stage in (4, 5, 6, 7))
    backbone_by_counts = {
        (2, 2, 2, 2): "resnet18",
        (3, 4, 6, 3): "resnet34",
        (3, 4, 6, 3, True): "resnet50",
        (3, 4, 23, 3, True): "resnet101",
    }
    if has_bottleneck:
        inferred["backbone"] = backbone_by_counts.get(counts + (True,))
    else:
        inferred["backbone"] = backbone_by_counts.get(counts)
    if inferred.get("backbone") is None:
        inferred.pop("backbone", None)
    return inferred


def validate_model_settings(args: Any, inferred: Mapping[str, Any]) -> None:
    """Reject CLI/checkpoint combinations that cannot load strictly."""
    for name in ("variant", "num_classes", "backbone"):
        inferred_value = inferred.get(name)
        resolved_value = getattr(args, name, None)
        if inferred_value is not None and resolved_value != inferred_value:
            raise ValueError(
                f"resolved {name}={resolved_value!r}, but checkpoint weights imply "
                f"{name}={inferred_value!r}"
            )
    if getattr(args, "variant", None) == "gcn":
        resolved_hidden = int(getattr(args, "gcn_hidden"))
        inferred_hidden = int(inferred.get("gcn_hidden", resolved_hidden))
        if resolved_hidden != inferred_hidden:
            raise ValueError(
                f"resolved gcn_hidden={resolved_hidden}, but checkpoint weights imply "
                f"gcn_hidden={inferred_hidden}"
            )


def resolve_device(raw_value: Any) -> torch.device:
    """Resolve ``auto`` or an explicit torch device with CUDA validation."""
    normalized = str(raw_value).strip().lower()
    if normalized == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    try:
        device = torch.device(normalized)
    except (TypeError, RuntimeError) as exc:
        raise ValueError(f"invalid device: {raw_value!r}") from exc
    if device.type not in ("cpu", "cuda"):
        raise ValueError("device must be auto, cpu, cuda, or cuda:N")
    if device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA was requested but is not available")
    if (
        device.type == "cuda"
        and device.index is not None
        and device.index >= torch.cuda.device_count()
    ):
        raise RuntimeError(
            f"CUDA device index {device.index} is unavailable; "
            f"found {torch.cuda.device_count()} device(s)"
        )
    return device


def safe_name(value: Any, max_length: int = 100) -> str:
    """Return a Windows-safe, bounded path component."""
    if max_length <= 0:
        raise ValueError("max_length must be positive")
    cleaned = re.sub(r"[^A-Za-z0-9._-]+", "_", str(value)).strip("._")
    return (cleaned or "item")[:max_length]


def write_csv(
    path: str | Path,
    rows: Iterable[Mapping[str, Any]],
    fieldnames: Sequence[str],
) -> Path:
    """Write mapping rows as UTF-8-with-BOM CSV for spreadsheet compatibility."""
    if not fieldnames:
        raise ValueError("fieldnames must not be empty")
    output = Path(path)
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("w", newline="", encoding="utf-8-sig") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(fieldnames), extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)
    return output


def load_checkpoint_model(
    args: Any,
    model_state: Mapping[str, torch.Tensor],
    inferred: Mapping[str, Any],
    dataset: Any,
    device: torch.device,
) -> torch.nn.Module:
    """Build a checkpoint-shaped classifier and strictly restore all weights."""
    dataset_classes = int(getattr(dataset, "num_classes"))
    if dataset_classes != int(getattr(args, "num_classes")):
        raise ValueError(
            f"checkpoint/config expects {args.num_classes} classes but dataset has "
            f"{dataset_classes}"
        )

    inp = None
    if args.variant == "gcn":
        embedding_dim = inferred.get("embedding_dim")
        if embedding_dim is None:
            raise ValueError("could not infer the GCN embedding dimension from checkpoint weights")
        inp = np.zeros((dataset_classes, int(embedding_dim)), dtype=np.float32)

    model = build_model(
        dataset_classes,
        backbone=args.backbone,
        variant=args.variant,
        pretrained=False,
        t=args.gcn_t,
        adj_file=None,
        inp=inp,
        gcn_hidden=args.gcn_hidden,
    ).to(device)
    model.load_state_dict(model_state, strict=True)
    model.eval()
    return model


def collect_predictions(
    model: torch.nn.Module,
    loader: Iterable[Any],
    device: torch.device,
) -> tuple[np.ndarray, np.ndarray]:
    """Collect aligned logits and multi-hot targets from a deterministic loader."""
    all_logits: list[torch.Tensor] = []
    all_targets: list[torch.Tensor] = []
    with torch.inference_mode():
        for batch in loader:
            if not isinstance(batch, (tuple, list)) or len(batch) != 2:
                raise ValueError("analysis loader must yield (images, targets) batches")
            images, targets = batch
            logits = model(images.to(device, non_blocking=True))
            if not isinstance(logits, torch.Tensor) or logits.ndim != 2:
                raise ValueError("model must return a [B, num_classes] logits tensor")
            target_tensor = torch.as_tensor(targets)
            if target_tensor.ndim != 2 or target_tensor.shape != logits.shape:
                raise ValueError(
                    "targets and logits must have the same [B, num_classes] shape; "
                    f"got {tuple(target_tensor.shape)} and {tuple(logits.shape)}"
                )
            if not torch.isfinite(logits).all() or not torch.isfinite(target_tensor).all():
                raise ValueError("non-finite logits or targets detected")
            all_logits.append(logits.detach().cpu())
            all_targets.append(target_tensor.detach().cpu())
    if not all_logits:
        raise ValueError("evaluation dataset is empty")
    return torch.cat(all_logits).numpy(), torch.cat(all_targets).numpy()


def target_layer_from_model(model: torch.nn.Module, layer_name: str) -> torch.nn.Module:
    """Resolve the last residual block in ResNet layer3 or layer4."""
    if layer_name not in ("layer3", "layer4"):
        raise ValueError("layer_name must be 'layer3' or 'layer4'")
    core = model.module if hasattr(model, "module") else model
    if not hasattr(core, "features") or len(core.features) < 2:
        raise ValueError("model does not expose the expected ResNet 'features' sequence")
    stage = core.features[-1] if layer_name == "layer4" else core.features[-2]
    try:
        return stage[-1]
    except (TypeError, IndexError):
        return stage


def resolve_classes(specs: Any, class_names: Sequence[str]) -> list[int]:
    """Resolve class names or zero-based IDs, preserving order and deduplicating.

    Names are matched case-insensitively. A comma-separated string is accepted
    in addition to an argument-parser list, while names containing spaces remain
    intact when passed as one list item.
    """
    if not class_names:
        raise ValueError("class_names must not be empty")
    normalized_names = [str(name).strip() for name in class_names]
    folded_to_id: dict[str, int] = {}
    for class_id, name in enumerate(normalized_names):
        folded = name.casefold()
        if folded in folded_to_id:
            raise ValueError(f"duplicate class name under case-insensitive matching: {name!r}")
        folded_to_id[folded] = class_id

    if specs is None:
        return []
    if isinstance(specs, (str, int, np.integer)):
        raw_specs = [specs]
    else:
        raw_specs = list(specs)
    expanded: list[Any] = []
    for value in raw_specs:
        if isinstance(value, str) and "," in value:
            expanded.extend(part for part in value.split(",") if part.strip())
        else:
            expanded.append(value)

    selected: list[int] = []
    for raw_spec in expanded:
        spec = str(raw_spec).strip()
        if not spec:
            continue
        try:
            class_id = int(spec)
        except ValueError:
            folded = spec.casefold()
            if folded not in folded_to_id:
                available = ", ".join(
                    f"{index}:{name}" for index, name in enumerate(normalized_names)
                )
                raise ValueError(f"unknown class {spec!r}; available classes: {available}")
            class_id = folded_to_id[folded]
        if not 0 <= class_id < len(normalized_names):
            raise ValueError(
                f"class index {class_id} is outside [0, {len(normalized_names) - 1}]"
            )
        if class_id not in selected:
            selected.append(class_id)
    return selected


def threshold_to_logit(threshold: float) -> float:
    """Convert a sigmoid probability threshold to its numerically stable logit."""
    threshold = float(threshold)
    if not math.isfinite(threshold) or not 0.0 < threshold < 1.0:
        raise ValueError("threshold must be finite and strictly between 0 and 1")
    return math.log(threshold) - math.log1p(-threshold)


def classification_status(target: Any, logit: Any, threshold: float) -> str:
    """Classify one image/class decision as TP, FP, FN, or TN.

    Prediction uses the same strict ``logit > logit(threshold)`` rule as the
    project metrics. The target must be an explicit binary label.
    """
    target_value = float(target)
    logit_value = float(logit)
    if not math.isfinite(target_value) or target_value not in (0.0, 1.0):
        raise ValueError(f"target must be exactly 0 or 1, got {target!r}")
    if not math.isfinite(logit_value):
        raise ValueError(f"logit must be finite, got {logit!r}")
    predicted = logit_value > threshold_to_logit(threshold)
    positive = bool(target_value)
    if positive:
        return "TP" if predicted else "FN"
    return "FP" if predicted else "TN"


def image_path_for(dataset: Any, index: int) -> Path:
    """Return and validate the source image path for a ``MultiLabelDataset`` item."""
    if not isinstance(index, (int, np.integer)):
        raise TypeError("index must be an integer")
    index = int(index)
    if not 0 <= index < len(dataset):
        raise IndexError(f"dataset index {index} is outside [0, {len(dataset) - 1}]")
    if not hasattr(dataset, "img_list"):
        raise ValueError("dataset does not expose img_list metadata")
    item = dataset.img_list[index]
    if not isinstance(item, Mapping) or not item.get("file_name"):
        raise ValueError(f"dataset item {index} has no file_name")
    path = Path(str(item["file_name"]))
    if not path.is_absolute():
        if not hasattr(dataset, "data_dir") or not hasattr(dataset, "phase"):
            raise ValueError("dataset does not expose data_dir and phase")
        path = Path(dataset.data_dir) / "data" / str(dataset.phase) / path
    path = path.resolve()
    if not path.is_file():
        raise FileNotFoundError(f"image not found: {path}")
    return path


__all__ = [
    "DEFAULT_MEAN",
    "DEFAULT_STD",
    "MODEL_DEFAULTS",
    "classification_status",
    "collect_predictions",
    "extract_model_state",
    "image_path_for",
    "infer_model_settings",
    "load_checkpoint_model",
    "resolve_classes",
    "resolve_device",
    "resolve_model_args",
    "safe_name",
    "source_value",
    "str2bool",
    "target_layer_from_model",
    "threshold_to_logit",
    "validate_model_settings",
    "write_csv",
]
