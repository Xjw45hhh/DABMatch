#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""Generate traceable Grad-CAM reports for a multi-label classifier.

The workflow mirrors the PETDet analysis tool at classification granularity:
one event is one image/target-class decision. Dataset evaluation mode renders
selected TP/FP/FN events, while class mode explains requested classes for a
single image or dataset images. Optional comparison maps explain another class
and the target-minus-comparison logit margin.

Examples
--------
    # Render every TP/FP/FN event for two classes on the validation set.
    python visualize_gradcam.py \
        --checkpoint outputs/freematch_mlgcn/best.pth \
        --classes container person --phase val

    # Diagnose only false positives and false negatives, with contrast maps.
    python visualize_gradcam.py \
        --checkpoint outputs/freematch_mlgcn/best.pth \
        --classes container --result-types FP FN --auto-compare

    # Explain an external image without ground-truth labels.
    python visualize_gradcam.py path/to/image.jpg \
        --checkpoint outputs/freematch_mlgcn/best.pth \
        --mode class --classes container --auto-compare
"""
from __future__ import annotations

import argparse
import json
import sys
from collections import OrderedDict, defaultdict
from collections.abc import Mapping
from datetime import datetime
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch
import yaml
from PIL import Image
from torch.utils.data import DataLoader, Subset
from torchvision import transforms

if sys.platform.startswith("win"):
    try:
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
        sys.stderr.reconfigure(encoding="utf-8", errors="replace")
    except Exception:
        pass

from data import MultiLabelDataset, collate_fn
from mlgcn import compute_metrics, format_report
from mlgcn.analysis import (
    DEFAULT_MEAN,
    DEFAULT_STD,
    classification_status,
    collect_predictions,
    extract_model_state,
    image_path_for,
    infer_model_settings,
    load_checkpoint_model,
    resolve_classes,
    resolve_device,
    resolve_model_args,
    safe_name,
    source_value,
    str2bool,
    target_layer_from_model,
    threshold_to_logit,
    validate_model_settings,
    write_csv,
)
from mlgcn.gradcam import (
    GradCAM,
    rank_hard_classes,
    save_cam_panel,
    save_cam_visualization,
)


RESULT_TYPES = ("TP", "FP", "FN", "TN")
DEFAULT_EVALUATION_TYPES = ("TP", "FP", "FN")

# Compatibility for callers that imported the old private helper.
_source_value = source_value


def parse_args(argv=None):
    parser = argparse.ArgumentParser(
        description=(
            "Per-class Grad-CAM visualization for multi-label image "
            "classification, including TP/FP/FN evaluation events."
        )
    )
    parser.add_argument(
        "image",
        nargs="?",
        help="optional single image; omit it to analyze a configured dataset split",
    )
    parser.add_argument("--checkpoint", required=True, help="trained checkpoint")
    parser.add_argument("--config", default="", help="fallback YAML for old checkpoints")
    parser.add_argument(
        "--phase",
        "--dataset-split",
        dest="phase",
        choices=("train", "val", "test"),
        default="val",
    )
    parser.add_argument(
        "--mode",
        choices=("evaluation", "class"),
        help="dataset default: evaluation; single-image default: class",
    )
    parser.add_argument(
        "--output-dir",
        "--output_dir",
        "--out-dir",
        dest="output_dir",
        default="",
        help="new or empty output directory; default: timestamped checkpoint directory",
    )

    # Explicit CLI values override checkpoint metadata; None preserves precedence.
    parser.add_argument("--data-dir", "--data_dir", dest="data_dir", default=None)
    parser.add_argument("--num-classes", "--num_classes", dest="num_classes", type=int, default=None)
    parser.add_argument("--backbone", default=None)
    parser.add_argument("--variant", choices=("gcn", "gap", "gmp"), default=None)
    parser.add_argument("--gcn-t", "--gcn_t", dest="gcn_t", type=float, default=None)
    parser.add_argument("--gcn-hidden", "--gcn_hidden", dest="gcn_hidden", type=int, default=None)
    parser.add_argument("--embedding", choices=("glove", "clip", "random"), default=None)
    parser.add_argument("--emb-model", "--emb_model", dest="emb_model", default=None)
    parser.add_argument("--img-size", "--img_size", dest="img_size", type=int, default=None)
    parser.add_argument(
        "--labeled-ratio", "--labeled_ratio", dest="labeled_ratio", type=float, default=None
    )
    parser.add_argument(
        "--split-mode",
        "--split_mode",
        dest="split_mode",
        choices=("random", "by_prefix"),
        default=None,
    )
    parser.add_argument("--seed", type=int, default=None)

    parser.add_argument("--batch-size", "--batch_size", dest="batch_size", type=int, default=16)
    parser.add_argument(
        "--num-workers", "--num_workers", dest="num_workers", type=int, default=4
    )
    parser.add_argument("--device", default="auto", help="auto, cpu, cuda, or cuda:N")
    parser.add_argument(
        "--use-ema",
        "--use_ema",
        dest="use_ema",
        type=str2bool,
        default=None,
        help="default: checkpoint eval_with_ema, otherwise true",
    )
    parser.add_argument(
        "--threshold",
        "--score-thr",
        dest="threshold",
        type=float,
        default=0.5,
        help="per-class sigmoid decision threshold",
    )
    parser.add_argument(
        "--min-probability",
        type=float,
        default=0.0,
        help="class mode only: skip target classes below this probability",
    )

    parser.add_argument(
        "--classes",
        "--target-class",
        "--target-classes",
        dest="classes",
        nargs="+",
        help="target class names or zero-based IDs; may contain multiple values",
    )
    parser.add_argument(
        "--class-ids",
        "--class_ids",
        dest="class_ids",
        default="",
        help="legacy comma-separated target IDs",
    )
    parser.add_argument(
        "--top-k",
        "--top_k",
        dest="top_k",
        type=int,
        default=3,
        help="when classes are omitted, select this many lowest-AP eligible classes",
    )
    parser.add_argument(
        "--min-positive",
        "--min_positive",
        dest="min_positive",
        type=int,
        default=5,
    )
    parser.add_argument(
        "--result-types",
        "--error-types",
        dest="result_types",
        nargs="+",
        type=str.upper,
        choices=RESULT_TYPES,
        help="evaluation events to render (default: TP FP FN)",
    )
    parser.add_argument(
        "--image-filter",
        choices=("all", "gt"),
        default="all",
        help="class mode: all images or only images containing the target class",
    )
    parser.add_argument(
        "--max-images",
        type=int,
        help="maximum dataset images used for inference and visualization",
    )
    parser.add_argument(
        "--max-events-per-type",
        "--samples-per-group",
        dest="max_events_per_type",
        type=int,
        help="optional per-class/per-result output cap; omitted means all events",
    )
    parser.add_argument(
        "--compare-class",
        help="optional class name or ID whose logit and target-minus-compare margin are explained",
    )
    parser.add_argument(
        "--auto-compare",
        action="store_true",
        help="compare with the highest-logit non-target class for each image",
    )
    parser.add_argument(
        "--target-layer",
        "--target_layer",
        dest="target_layer",
        choices=("layer3", "layer4"),
        default="layer4",
    )
    parser.add_argument("--alpha", type=float, default=0.45, help="heatmap opacity")

    args = parser.parse_args(argv)
    if args.mode is None:
        args.mode = "evaluation" if args.image is None else "class"
    if args.result_types is None:
        args.result_types = list(DEFAULT_EVALUATION_TYPES)
    else:
        args.result_types = list(dict.fromkeys(args.result_types))
    validate_args(parser, args)
    return args


def get_args():
    """Backward-compatible no-argument parser entry point."""
    return parse_args()


def parse_id_list(raw_value):
    """Parse the legacy comma-separated ``--class-ids`` value."""
    if raw_value is None or raw_value == "":
        return []
    values = raw_value if isinstance(raw_value, (list, tuple)) else str(raw_value).split(",")
    result = []
    for value in values:
        class_id = int(value)
        if class_id not in result:
            result.append(class_id)
    return result


def validate_args(parser, args):
    checkpoint = Path(args.checkpoint)
    if not checkpoint.is_file():
        parser.error(f"checkpoint not found: {checkpoint}")
    if args.config and not Path(args.config).is_file():
        parser.error(f"config not found: {args.config}")
    if args.image is not None and not Path(args.image).is_file():
        parser.error(f"image not found: {args.image}")
    if args.mode == "evaluation" and args.image is not None:
        parser.error("evaluation mode requires dataset labels; omit IMAGE")
    if args.mode == "evaluation" and args.image_filter != "all":
        parser.error("evaluation mode requires --image-filter all so negatives can produce FP")
    if args.image is not None and args.phase != "val":
        parser.error("--phase/--dataset-split applies only when IMAGE is omitted")
    if args.classes and args.class_ids:
        parser.error("use --classes or --class-ids, not both")
    if args.image is not None and not (args.classes or args.class_ids):
        parser.error("single-image class mode requires --classes")
    if args.image_filter == "gt" and not (args.classes or args.class_ids):
        parser.error("--image-filter gt requires explicit --classes")
    if args.compare_class is not None and args.auto_compare:
        parser.error("use only one of --compare-class and --auto-compare")
    if not 0.0 < args.threshold < 1.0:
        parser.error("--threshold must be strictly between 0 and 1")
    if not 0.0 <= args.min_probability <= 1.0:
        parser.error("--min-probability must be between 0 and 1")
    if args.batch_size <= 0:
        parser.error("--batch-size must be positive")
    if args.num_workers < 0:
        parser.error("--num-workers must be non-negative")
    if args.top_k <= 0:
        parser.error("--top-k must be positive")
    if args.min_positive < 1:
        parser.error("--min-positive must be at least 1")
    if args.max_images is not None and args.max_images <= 0:
        parser.error("--max-images must be positive")
    if args.max_events_per_type is not None and args.max_events_per_type <= 0:
        parser.error("--max-events-per-type must be positive")
    if not 0.0 <= args.alpha <= 1.0:
        parser.error("--alpha must be between 0 and 1")
    if args.output_dir:
        output = Path(args.output_dir)
        if output.exists() and (not output.is_dir() or any(output.iterdir())):
            parser.error("--output-dir must be new or empty to avoid mixing runs")


def choose_output_dir(args):
    if args.output_dir:
        return Path(args.output_dir)
    root = Path(args.checkpoint).resolve().parent / f"gradcam_{args.phase}"
    run_name = f"{datetime.now().strftime('%Y%m%d_%H%M%S')}_{args.mode}_{args.target_layer}"
    candidate = root / run_name
    suffix = 2
    while candidate.exists():
        candidate = root / f"{run_name}_{suffix}"
        suffix += 1
    return candidate


def load_runtime(args):
    checkpoint = torch.load(args.checkpoint, map_location="cpu", weights_only=False)
    saved_args = checkpoint.get("args") if isinstance(checkpoint, Mapping) else None
    config_values = None
    if args.config:
        with open(args.config, "r", encoding="utf-8") as handle:
            config_values = yaml.safe_load(handle) or {}
    if args.use_ema is None:
        saved_eval_with_ema = source_value(saved_args, "eval_with_ema")
        if saved_eval_with_ema is None:
            saved_eval_with_ema = source_value(config_values, "eval_with_ema")
        args.use_ema = True if saved_eval_with_ema is None else str2bool(saved_eval_with_ema)

    model_state, weights_source = extract_model_state(checkpoint, args.use_ema)
    inferred = infer_model_settings(model_state)
    resolve_model_args(args, saved_args, config_values, inferred)
    validate_model_settings(args, inferred)

    transform = transforms.Compose([
        transforms.Resize((args.img_size, args.img_size)),
        transforms.ToTensor(),
        transforms.Normalize(DEFAULT_MEAN, DEFAULT_STD),
    ])
    if args.image is None:
        dataset = MultiLabelDataset(
            args.data_dir,
            phase=args.phase,
            is_unlabeled=False,
            labeled_ratio=1.0,
            seed=args.seed,
            split_mode=args.split_mode,
            weak_transform=transform,
        )
    else:
        category_path = Path(args.data_dir) / "data" / "category.json"
        if not category_path.is_file():
            raise FileNotFoundError(
                "single-image mode needs the training class order in "
                f"{category_path}"
            )
        with category_path.open("r", encoding="utf-8") as handle:
            categories = json.load(handle)
        if not isinstance(categories, dict) or not categories:
            raise ValueError(f"invalid category mapping: {category_path}")
        category_ids = sorted(int(value) for value in categories.values())
        if category_ids != list(range(len(categories))):
            raise ValueError("category IDs must be contiguous and zero-based")
        dataset = SimpleNamespace(
            num_classes=len(categories),
            idx2cat={int(value): str(name) for name, value in categories.items()},
        )
    class_names = [dataset.idx2cat[index] for index in range(dataset.num_classes)]
    device = resolve_device(args.device)
    model = load_checkpoint_model(args, model_state, inferred, dataset, device)
    del model_state
    del checkpoint
    return dataset, class_names, transform, model, device, weights_source


def requested_class_specs(args):
    if args.classes:
        return args.classes
    return parse_id_list(args.class_ids)


def dataset_indices(dataset, args, target_ids):
    indices = list(range(len(dataset)))
    if args.mode == "class" and args.image_filter == "gt":
        wanted = set(target_ids)
        indices = [
            index
            for index in indices
            if wanted.intersection(int(value) for value in dataset.img_list[index]["labels"])
        ]
    if args.max_images is not None:
        indices = indices[: args.max_images]
    if not indices:
        raise ValueError("no dataset images match the selected filter")
    return indices


def make_loader(dataset, indices, args, device):
    return DataLoader(
        Subset(dataset, indices),
        batch_size=args.batch_size,
        shuffle=False,
        drop_last=False,
        num_workers=args.num_workers,
        pin_memory=device.type == "cuda",
        collate_fn=collate_fn,
    )


def select_classes(args, class_names, metrics, ranking):
    specs = requested_class_specs(args)
    if specs:
        selected = resolve_classes(specs, class_names)
    else:
        selected = [row["class_id"] for row in ranking if row["eligible"]][: args.top_k]
    if not selected:
        raise ValueError(
            "no classes meet --min-positive; lower it or pass explicit --classes"
        )
    compare_id = None
    if args.compare_class is not None:
        compare_id = resolve_classes([args.compare_class], class_names)[0]
        if compare_id in selected:
            raise ValueError("--compare-class must differ from every target class")
    return selected, compare_id


def prediction_context(logits, targets, class_names, threshold):
    decision = threshold_to_logit(threshold)
    predicted_ids = np.flatnonzero(np.asarray(logits) > decision).tolist()
    predicted_names = [class_names[index] for index in predicted_ids]
    if targets is None:
        target_ids = []
        target_names = []
    else:
        target_ids = np.flatnonzero(np.asarray(targets) > 0.5).tolist()
        target_names = [class_names[index] for index in target_ids]
    return target_ids, target_names, predicted_ids, predicted_names


def compare_forward_logits(planned_logits, cam_logits, target_id, threshold):
    """Summarize batch/no-grad versus single-image/gradient forward drift.

    CUDA convolution kernels can legitimately produce small floating-point
    differences when the batch shape and autograd mode change. Those
    differences are diagnostic information, not a reason to discard a valid
    CAM. Shape/non-finite mismatches remain hard errors.
    """
    planned = np.asarray(planned_logits, dtype=np.float64)
    actual = np.asarray(cam_logits, dtype=np.float64)
    if planned.ndim != 1 or actual.shape != planned.shape:
        raise ValueError(
            "planning and Grad-CAM logits must have the same [num_classes] "
            f"shape; got {planned.shape} and {actual.shape}"
        )
    if not np.isfinite(planned).all() or not np.isfinite(actual).all():
        raise ValueError("planning or Grad-CAM logits contain NaN/Inf")
    if not 0 <= int(target_id) < len(planned):
        raise ValueError(f"target class {target_id} is outside the logit vector")

    absolute = np.abs(actual - planned)
    max_index = int(np.argmax(absolute))
    decision_logit = threshold_to_logit(threshold)
    planned_prediction = bool(planned[target_id] > decision_logit)
    cam_prediction = bool(actual[target_id] > decision_logit)
    return {
        "all_logits_close_at_rtol_1e-4_atol_1e-5": bool(
            np.allclose(actual, planned, rtol=1e-4, atol=1e-5)
        ),
        "max_abs_logit_difference": float(absolute[max_index]),
        "max_difference_class_id": max_index,
        "mean_abs_logit_difference": float(absolute.mean()),
        "target_abs_logit_difference": float(absolute[target_id]),
        "planning_target_logit": float(planned[target_id]),
        "cam_target_logit": float(actual[target_id]),
        "planning_target_prediction": int(planned_prediction),
        "cam_target_prediction": int(cam_prediction),
        "target_decision_changed": planned_prediction != cam_prediction,
    }


def auto_compare_id(logits, target_id):
    if len(logits) < 2:
        raise ValueError("--auto-compare requires at least two classes")
    candidates = np.asarray(logits, dtype=np.float64).copy()
    candidates[target_id] = -np.inf
    return int(np.argmax(candidates))


def score_weights(num_classes, target_id, compare_id, device):
    weights = OrderedDict()
    target = torch.zeros(num_classes, dtype=torch.float32, device=device)
    target[target_id] = 1.0
    weights["target"] = target
    if compare_id is not None:
        compare = torch.zeros(num_classes, dtype=torch.float32, device=device)
        compare[compare_id] = 1.0
        weights["compare"] = compare
        weights["margin"] = target - compare
    return weights


def cap_evaluation_events(events, maximum):
    if maximum is None:
        return events
    grouped = defaultdict(list)
    for event in events:
        grouped[(event["class_id"], event["result_type"])].append(event)
    selected = []
    for (_class_id, result_type), rows in grouped.items():
        if result_type in ("TP", "FP"):
            rows.sort(key=lambda row: (-row["logit"], row["dataset_index"]))
        elif result_type == "FN":
            rows.sort(key=lambda row: (row["logit"], row["dataset_index"]))
        else:
            rows.sort(key=lambda row: (-row["logit"], row["dataset_index"]))
        selected.extend(rows[:maximum])
    selected.sort(key=lambda row: (row["dataset_index"], row["class_id"]))
    return selected


def plan_dataset_events(
    args, indices, logits, targets, selected_ids, class_names, compare_id
):
    probabilities = torch.sigmoid(torch.from_numpy(logits)).numpy()
    counts = {
        class_id: {result_type: 0 for result_type in RESULT_TYPES}
        for class_id in selected_ids
    }
    events = []
    decision = threshold_to_logit(args.threshold)
    for position, dataset_index in enumerate(indices):
        for class_id in selected_ids:
            status = classification_status(
                targets[position, class_id], logits[position, class_id], args.threshold
            )
            counts[class_id][status] += 1
            if args.mode == "evaluation" and status not in args.result_types:
                continue
            if args.mode == "class":
                if args.image_filter == "gt" and targets[position, class_id] <= 0.5:
                    continue
                if probabilities[position, class_id] < args.min_probability:
                    continue
            event_compare = (
                auto_compare_id(logits[position], class_id)
                if args.auto_compare
                else compare_id
            )
            events.append({
                "dataset_index": int(dataset_index),
                "prediction_index": int(position),
                "class_id": int(class_id),
                "class_name": class_names[class_id],
                "result_type": status,
                "target": int(targets[position, class_id] > 0.5),
                "prediction": int(logits[position, class_id] > decision),
                "logit": float(logits[position, class_id]),
                "probability": float(probabilities[position, class_id]),
                "margin_to_threshold": float(logits[position, class_id] - decision),
                "compare_id": event_compare,
            })
    if args.mode == "evaluation":
        events = cap_evaluation_events(events, args.max_events_per_type)
    elif args.max_events_per_type is not None:
        grouped = defaultdict(list)
        for event in events:
            grouped[event["class_id"]].append(event)
        events = []
        for rows in grouped.values():
            rows.sort(key=lambda row: (-row["logit"], row["dataset_index"]))
            events.extend(rows[: args.max_events_per_type])
        events.sort(key=lambda row: (row["dataset_index"], row["class_id"]))
    return events, counts


def event_output_dir(output_dir, event, source_path, mode):
    class_dir = output_dir / (
        f"{event['class_id']:02d}_{safe_name(event['class_name'])}"
    )
    image_key = f"{event['dataset_index']:06d}_{safe_name(source_path.stem)}"
    if mode == "evaluation":
        return class_dir / event["result_type"].lower() / image_key
    return class_dir / image_key


def render_event(
    *,
    cam,
    model,
    input_tensor,
    source_path,
    output_dir,
    event,
    all_logits,
    all_targets,
    class_names,
    args,
):
    class_id = event["class_id"]
    compare_id = event["compare_id"]
    weights = score_weights(len(class_names), class_id, compare_id, input_tensor.device)
    model.zero_grad(set_to_none=True)
    cam_logits, cams, raw_maxes, raw_ranges = cam.explain(
        input_tensor.unsqueeze(0), weights
    )
    event_logits = cam_logits[0].detach().cpu().numpy()
    heatmaps = OrderedDict(
        (name, value[0].detach().cpu().numpy()) for name, value in cams.items()
    )

    forward_consistency = None
    planned_logits = None
    if all_logits is not None:
        planned_logits = np.asarray(all_logits, dtype=np.float64)
        forward_consistency = compare_forward_logits(
            planned_logits, event_logits, class_id, args.threshold
        )
        if forward_consistency["target_decision_changed"]:
            print(
                f"[gradcam] warning image={event['dataset_index']} "
                f"class={event['class_name']}: target decision changed between "
                "planning and Grad-CAM forward; keeping the planning result "
                "type and recording both values in metadata",
                file=sys.stderr,
            )

    target_ids, target_names, predicted_ids, predicted_names = prediction_context(
        event_logits, all_targets, class_names, args.threshold
    )
    with Image.open(source_path) as image:
        base_image = image.convert("RGB")

    out_dir = event_output_dir(output_dir, event, source_path, args.mode)
    out_dir.mkdir(parents=True, exist_ok=True)
    panel_titles = OrderedDict(target=f"target: {event['class_name']}")
    if compare_id is not None:
        compare_name = class_names[compare_id]
        panel_titles["compare"] = f"compare: {compare_name}"
        panel_titles["margin"] = f"margin: {event['class_name']} - {compare_name}"
    else:
        compare_name = None

    title = (
        f"{event['result_type']} | class={event['class_name']} | "
        f"p={event['probability']:.4f} | threshold={args.threshold:g}"
    )
    outputs = {}
    for name, heatmap in heatmaps.items():
        path = out_dir / f"{name}.png"
        save_cam_visualization(
            base_image,
            heatmap,
            path,
            title=f"{title} | {panel_titles[name]}",
            alpha=args.alpha,
        )
        outputs[name] = str(path.relative_to(output_dir).as_posix())
    panel_path = out_dir / "panel.png"
    save_cam_panel(
        base_image,
        heatmaps,
        panel_path,
        title=title,
        alpha=args.alpha,
        panel_titles=panel_titles,
    )
    outputs["panel"] = str(panel_path.relative_to(output_dir).as_posix())

    cam_stats = {}
    for name in heatmaps:
        raw_max = float(raw_maxes[name][0].detach().cpu())
        raw_range = float(raw_ranges[name][0].detach().cpu())
        cam_stats[name] = {
            "raw_max": raw_max,
            "raw_range": raw_range,
            "is_flat": raw_range <= 1e-8,
        }

    target_probability = float(torch.sigmoid(cam_logits[0, class_id]).cpu())
    metadata = {
        "dataset_index": event["dataset_index"],
        "source_image": str(source_path.resolve()),
        "mode": args.mode,
        "result_type": event["result_type"],
        "threshold": args.threshold,
        "target_layer": args.target_layer,
        "target_class": {
            "id": class_id,
            "name": event["class_name"],
            "target": event["target"],
            "prediction": event["prediction"],
            "logit": float(event_logits[class_id]),
            "probability": target_probability,
            "planning_logit": (
                float(planned_logits[class_id]) if planned_logits is not None else None
            ),
            "planning_probability": event["probability"],
            "cam_prediction": int(
                event_logits[class_id] > threshold_to_logit(args.threshold)
            ),
        },
        "compare_class": None,
        "ground_truth": {"ids": target_ids, "names": target_names},
        "predicted": {"ids": predicted_ids, "names": predicted_names},
        "forward_consistency": forward_consistency,
        "cam": cam_stats,
        "outputs": outputs,
        "comparison_note": (
            "For multi-label classification, the compare class may legitimately "
            "co-occur with the target; the margin is diagnostic, not a mutually "
            "exclusive class decision."
        ),
    }
    if compare_id is not None:
        metadata["compare_class"] = {
            "id": compare_id,
            "name": compare_name,
            "logit": float(event_logits[compare_id]),
            "probability": float(torch.sigmoid(cam_logits[0, compare_id]).cpu()),
            "planning_logit": (
                float(planned_logits[compare_id]) if planned_logits is not None else None
            ),
            "target_minus_compare_logit": float(
                event_logits[class_id] - event_logits[compare_id]
            ),
        }
    metadata_path = out_dir / "metadata.json"
    outputs["metadata"] = str(metadata_path.relative_to(output_dir).as_posix())
    metadata["outputs"] = outputs
    with metadata_path.open("w", encoding="utf-8") as handle:
        json.dump(metadata, handle, ensure_ascii=False, indent=2)
    return metadata


def single_image_events(args, model, transform, class_names, selected_ids, compare_id, device):
    source_path = Path(args.image).resolve()
    with Image.open(source_path) as image:
        input_tensor = transform(image.convert("RGB")).to(device)
    with torch.inference_mode():
        logits = model(input_tensor.unsqueeze(0))[0].detach().cpu().numpy()
    probabilities = torch.sigmoid(torch.from_numpy(logits)).numpy()
    decision = threshold_to_logit(args.threshold)
    events = []
    for class_id in selected_ids:
        if probabilities[class_id] < args.min_probability:
            continue
        event_compare = auto_compare_id(logits, class_id) if args.auto_compare else compare_id
        events.append({
            "dataset_index": 0,
            "class_id": class_id,
            "class_name": class_names[class_id],
            "result_type": "CLASS",
            "target": None,
            "prediction": int(logits[class_id] > decision),
            "logit": float(logits[class_id]),
            "probability": float(probabilities[class_id]),
            "margin_to_threshold": float(logits[class_id] - decision),
            "compare_id": event_compare,
            "input_tensor": input_tensor,
            "source_path": source_path,
            "all_logits": logits,
        })
    return events


def main(argv=None):
    args = parse_args(argv)
    dataset, class_names, transform, model, device, weights_source = load_runtime(args)
    explicit_ids = resolve_classes(requested_class_specs(args), class_names)

    output_dir = choose_output_dir(args)
    output_dir.mkdir(parents=True, exist_ok=True)
    summary_path = output_dir / "summary.json"
    summary = {
        "checkpoint": str(Path(args.checkpoint).resolve()),
        "weights_source": weights_source,
        "mode": args.mode,
        "phase": None if args.image else args.phase,
        "data_dir": str(Path(args.data_dir).resolve()),
        "device": str(device),
        "threshold": args.threshold,
        "min_probability": args.min_probability,
        "target_layer": args.target_layer,
        "result_types": args.result_types if args.mode == "evaluation" else None,
        "image_filter": args.image_filter,
        "max_images": args.max_images,
        "max_events_per_type": args.max_events_per_type,
        "target_classes": [],
        "class_counts": [],
        "processed_events": 0,
        "generated_events": 0,
        "failed_events": 0,
        "non_close_forward_events": 0,
        "target_decision_changed_events": 0,
        "completed": False,
        "results": [],
    }

    records = []
    try:
        if args.image is None:
            indices = dataset_indices(dataset, args, explicit_ids)
            loader = make_loader(dataset, indices, args, device)
            logits, targets = collect_predictions(model, loader, device)
            metrics = compute_metrics(
                targets,
                logits,
                threshold=args.threshold,
                class_names=class_names,
                eval_name=args.phase,
                from_logits=True,
            )
            print(format_report(metrics, args.phase))
            ranking = rank_hard_classes(
                metrics,
                class_names,
                eval_name=args.phase,
                min_positive=args.min_positive,
            )
            write_csv(
                output_dir / "class_ranking.csv",
                ranking,
                [
                    "difficulty_rank",
                    "class_id",
                    "class_name",
                    "positive_count",
                    "AP",
                    "precision",
                    "recall",
                    "eligible",
                ],
            )
            selected_ids, compare_id = select_classes(
                args, class_names, metrics, ranking
            )
            events, class_counts = plan_dataset_events(
                args,
                indices,
                logits,
                targets,
                selected_ids,
                class_names,
                compare_id,
            )
            summary["dataset_size"] = len(dataset)
            summary["analyzed_images"] = len(indices)
            summary["mAP"] = metrics[f"{args.phase}/mAP"]
            summary["class_counts"] = [
                {
                    "class_id": class_id,
                    "class_name": class_names[class_id],
                    **class_counts[class_id],
                }
                for class_id in selected_ids
            ]
        else:
            selected_ids = explicit_ids
            compare_id = None
            if args.compare_class is not None:
                compare_id = resolve_classes([args.compare_class], class_names)[0]
                if compare_id in selected_ids:
                    raise ValueError("--compare-class must differ from every target class")
            events = single_image_events(
                args, model, transform, class_names, selected_ids, compare_id, device
            )
            logits = targets = indices = None
            summary["dataset_size"] = 1
            summary["analyzed_images"] = 1

        summary["target_classes"] = [
            {"id": class_id, "name": class_names[class_id]}
            for class_id in selected_ids
        ]
        selected_text = ", ".join(
            f"{class_id}:{class_names[class_id]}" for class_id in selected_ids
        )
        print(f"[gradcam] device={device} weights={weights_source}")
        print(f"[gradcam] selected classes: {selected_text}")
        print(f"[gradcam] planned events: {len(events)}")

        target_layer = target_layer_from_model(model, args.target_layer)
        with GradCAM(model, target_layer) as cam:
            for position, event in enumerate(events, start=1):
                summary["processed_events"] += 1
                try:
                    if args.image is None:
                        dataset_index = event["dataset_index"]
                        source_path = image_path_for(dataset, dataset_index)
                        input_tensor, _event_targets = dataset[dataset_index]
                        input_tensor = input_tensor.to(device)
                        prediction_index = event["prediction_index"]
                        planned_logits = logits[prediction_index]
                        target_vector = targets[prediction_index]
                    else:
                        source_path = event["source_path"]
                        input_tensor = event["input_tensor"]
                        planned_logits = event["all_logits"]
                        target_vector = None
                    metadata = render_event(
                        cam=cam,
                        model=model,
                        input_tensor=input_tensor,
                        source_path=source_path,
                        output_dir=output_dir,
                        event=event,
                        all_logits=planned_logits,
                        all_targets=target_vector,
                        class_names=class_names,
                        args=args,
                    )
                    consistency = metadata.get("forward_consistency") or {}
                    logits_close = consistency.get(
                        "all_logits_close_at_rtol_1e-4_atol_1e-5"
                    )
                    decision_changed = bool(
                        consistency.get("target_decision_changed", False)
                    )
                    record = {
                        "visualization_status": "generated",
                        "dataset_index": event["dataset_index"],
                        "source_image": str(source_path),
                        "class_id": event["class_id"],
                        "class_name": event["class_name"],
                        "result_type": event["result_type"],
                        "target": event["target"],
                        "prediction": event["prediction"],
                        "logit": event["logit"],
                        "probability": event["probability"],
                        "threshold": args.threshold,
                        "compare_class_id": event["compare_id"],
                        "compare_class_name": (
                            class_names[event["compare_id"]]
                            if event["compare_id"] is not None
                            else ""
                        ),
                        "all_logits_close": logits_close,
                        "target_abs_logit_difference": consistency.get(
                            "target_abs_logit_difference", ""
                        ),
                        "max_abs_logit_difference": consistency.get(
                            "max_abs_logit_difference", ""
                        ),
                        "target_decision_changed": decision_changed,
                        "panel": metadata["outputs"]["panel"],
                        "metadata": metadata["outputs"]["metadata"],
                    }
                    summary["generated_events"] += 1
                    summary["non_close_forward_events"] += int(
                        logits_close is False
                    )
                    summary["target_decision_changed_events"] += int(
                        decision_changed
                    )
                except Exception as error:
                    record = {
                        "visualization_status": "failed",
                        "dataset_index": event["dataset_index"],
                        "class_id": event["class_id"],
                        "class_name": event["class_name"],
                        "result_type": event["result_type"],
                        "reason": str(error),
                    }
                    summary["failed_events"] += 1
                    print(
                        f"[gradcam] failed image={event['dataset_index']} "
                        f"class={event['class_name']}: {error}",
                        file=sys.stderr,
                    )
                records.append(record)
                summary["results"].append(record)
                if position % 10 == 0 or position == len(events):
                    print(f"[gradcam] processed {position}/{len(events)}")
        summary["completed"] = summary["failed_events"] == 0
        if summary["failed_events"]:
            summary["failure_message"] = (
                f"{summary['failed_events']} Grad-CAM event(s) failed; "
                "see results and samples.csv"
            )
    except Exception as error:
        summary["fatal_error"] = str(error)
        raise
    finally:
        write_csv(
            output_dir / "samples.csv",
            records,
            [
                "visualization_status",
                "dataset_index",
                "source_image",
                "class_id",
                "class_name",
                "result_type",
                "target",
                "prediction",
                "logit",
                "probability",
                "threshold",
                "compare_class_id",
                "compare_class_name",
                "all_logits_close",
                "target_abs_logit_difference",
                "max_abs_logit_difference",
                "target_decision_changed",
                "panel",
                "metadata",
                "reason",
            ],
        )
        with summary_path.open("w", encoding="utf-8") as handle:
            json.dump(summary, handle, ensure_ascii=False, indent=2)

    if summary["failed_events"]:
        raise RuntimeError(summary["failure_message"])
    print(f"[gradcam] outputs saved to {output_dir.resolve()}")


if __name__ == "__main__":
    main()
