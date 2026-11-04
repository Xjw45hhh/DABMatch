#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""Export per-class TP/FP/FN diagnostics for multi-label classification.

Each image/class pair is evaluated independently.  Unlike object-detection
error analysis there is no IoU or localization decision: a sigmoid threshold
turns the class logit into a binary prediction, yielding TP, FP, FN or TN.

Example
-------
    python analyze_classification_errors.py \
        --checkpoint outputs/freematch_mlgcn/best.pth \
        --phase test --classes container person \
        --out-dir outputs/classification_errors
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch
import yaml
from PIL import Image, ImageDraw, ImageFont
from torch.utils.data import DataLoader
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
    threshold_to_logit,
    validate_model_settings,
    write_csv,
)


STATUSES = ("TP", "FP", "FN", "TN")
STATUS_COLORS = {
    "TP": (20, 160, 70),
    "FP": (210, 45, 45),
    "FN": (220, 155, 20),
    "TN": (100, 110, 125),
}
DETAIL_FIELDS = [
    "dataset_index",
    "file_name",
    "source_image",
    "class_id",
    "class_name",
    "status",
    "target",
    "prediction",
    "logit",
    "probability",
    "threshold",
    "margin",
    "decision_logit",
    "logit_margin",
    "gt_labels",
    "predicted_labels",
    "output_image",
    "report_json",
]


def parse_args(argv=None):
    parser = argparse.ArgumentParser(
        description=(
            "Analyze TP/FP/FN/TN decisions for selected classes in a "
            "multi-label image-classification dataset."
        )
    )
    parser.add_argument("--checkpoint", required=True, help="trained checkpoint")
    parser.add_argument(
        "--config", default="", help="fallback YAML for checkpoints without saved arguments"
    )
    parser.add_argument(
        "--phase", "--split", "--dataset-split", dest="phase",
        choices=("train", "val", "test"),
        default="test", help="labelled dataset split to analyze",
    )
    parser.add_argument(
        "--classes", nargs="+", required=True,
        help="one or more class names or zero-based class indices",
    )
    parser.add_argument(
        "--out-dir", "--out_dir", "--output-dir", dest="out_dir", required=True,
        help="new or empty output directory",
    )
    parser.add_argument(
        "--result-types", "--error-types", dest="result_types",
        nargs="+", type=str.upper,
        choices=STATUSES, default=["TP", "FP", "FN"],
        help="statuses for which annotated images are written (default: TP FP FN)",
    )
    parser.add_argument("--threshold", "--score-thr", dest="threshold", type=float, default=0.5)
    parser.add_argument("--device", default="auto", help="auto, cpu, cuda, or cuda:N")
    parser.add_argument("--batch-size", "--batch_size", dest="batch_size", type=int, default=16)
    parser.add_argument(
        "--num-workers", "--num_workers", "--workers", dest="num_workers",
        type=int, default=4,
    )
    parser.add_argument(
        "--use-ema", "--use_ema", dest="use_ema", type=str2bool, default=None,
        help="default: checkpoint eval_with_ema, otherwise true",
    )

    # None means CLI did not override checkpoint/YAML metadata.
    parser.add_argument("--data-dir", "--data_dir", dest="data_dir", default=None)
    parser.add_argument(
        "--num-classes", "--num_classes", dest="num_classes", type=int, default=None
    )
    parser.add_argument("--backbone", default=None)
    parser.add_argument("--variant", choices=("gcn", "gap", "gmp"), default=None)
    parser.add_argument("--gcn-t", "--gcn_t", dest="gcn_t", type=float, default=None)
    parser.add_argument(
        "--gcn-hidden", "--gcn_hidden", dest="gcn_hidden", type=int, default=None
    )
    parser.add_argument("--embedding", choices=("glove", "clip", "random"), default=None)
    parser.add_argument("--emb-model", "--emb_model", dest="emb_model", default=None)
    parser.add_argument("--img-size", "--img_size", dest="img_size", type=int, default=None)
    parser.add_argument(
        "--labeled-ratio", "--labeled_ratio", dest="labeled_ratio", type=float, default=None
    )
    parser.add_argument(
        "--split-mode", "--split_mode", dest="split_mode",
        choices=("random", "by_prefix"), default=None,
    )
    parser.add_argument("--seed", type=int, default=None)

    args = parser.parse_args(argv)
    if not 0.0 < args.threshold < 1.0:
        parser.error("--threshold must be strictly between 0 and 1")
    if args.batch_size <= 0:
        parser.error("--batch-size must be positive")
    if args.num_workers < 0:
        parser.error("--num-workers must be non-negative")
    args.result_types = list(dict.fromkeys(args.result_types))
    return args


def validate_paths(args):
    checkpoint = Path(args.checkpoint)
    if not checkpoint.is_file():
        raise FileNotFoundError(f"checkpoint not found: {checkpoint}")
    if args.config and not Path(args.config).is_file():
        raise FileNotFoundError(f"config not found: {args.config}")
    output = Path(args.out_dir)
    if output.exists() and not output.is_dir():
        raise NotADirectoryError(f"output path is not a directory: {output}")
    if output.is_dir() and any(output.iterdir()):
        raise FileExistsError(
            f"output directory is not empty: {output}; choose a new directory"
        )


def validate_dataset(dataset):
    """Validate labelled records and reject duplicate/missing source images."""
    if not len(dataset):
        raise ValueError("analysis dataset is empty; check the selected split")
    paths = []
    for index, item in enumerate(dataset.img_list):
        if not isinstance(item, dict) or "labels" not in item:
            raise ValueError(f"dataset item {index} has no labels")
        labels = [int(value) for value in item["labels"]]
        if any(value < 0 or value >= dataset.num_classes for value in labels):
            raise ValueError(
                f"dataset item {index} contains a class outside "
                f"[0, {dataset.num_classes - 1}]"
            )
        paths.append(image_path_for(dataset, index))
    if len(set(paths)) != len(paths):
        raise ValueError("duplicate dataset image paths are not supported")
    return paths


def _load_runtime(args):
    """Resolve checkpoint metadata, build the labelled dataset and restore weights."""
    checkpoint = torch.load(args.checkpoint, map_location="cpu", weights_only=False)
    saved_args = checkpoint.get("args") if isinstance(checkpoint, dict) else None
    config_values = None
    if args.config:
        with Path(args.config).open("r", encoding="utf-8") as handle:
            config_values = yaml.safe_load(handle) or {}
    if args.use_ema is None:
        eval_with_ema = source_value(saved_args, "eval_with_ema")
        if eval_with_ema is None:
            eval_with_ema = source_value(config_values, "eval_with_ema")
        args.use_ema = True if eval_with_ema is None else str2bool(eval_with_ema)

    model_state, weights_source = extract_model_state(checkpoint, args.use_ema)
    inferred = infer_model_settings(model_state)
    resolve_model_args(args, saved_args, config_values, inferred)
    validate_model_settings(args, inferred)
    device = resolve_device(args.device)

    transform = transforms.Compose([
        transforms.Resize((args.img_size, args.img_size)),
        transforms.ToTensor(),
        transforms.Normalize(DEFAULT_MEAN, DEFAULT_STD),
    ])
    # Analysis always uses every labelled record.  In particular, the train
    # split must not inherit the semi-supervised labelled_ratio from training.
    dataset = MultiLabelDataset(
        args.data_dir,
        phase=args.phase,
        weak_transform=transform,
        is_unlabeled=False,
        labeled_ratio=1.0,
        seed=args.seed,
        split_mode=args.split_mode,
    )
    if dataset.num_classes != int(args.num_classes):
        raise ValueError(
            f"checkpoint/config expects {args.num_classes} classes but dataset has "
            f"{dataset.num_classes}"
        )
    class_names = [dataset.idx2cat[index] for index in range(dataset.num_classes)]
    validate_dataset(dataset)
    selected_ids = resolve_classes(args.classes, class_names)

    loader = DataLoader(
        dataset,
        batch_size=args.batch_size,
        shuffle=False,
        drop_last=False,
        num_workers=args.num_workers,
        pin_memory=device.type == "cuda",
        collate_fn=collate_fn,
    )
    model = load_checkpoint_model(args, model_state, inferred, dataset, device)
    del model_state
    del checkpoint
    return dataset, loader, model, device, class_names, selected_ids, weights_source


def _clip_text(draw, text, max_width, font):
    """Clip a header line without depending on a particular system font."""
    text = str(text)
    try:
        if draw.textlength(text, font=font) <= max_width:
            return text
        suffix = "..."
        while text and draw.textlength(text + suffix, font=font) > max_width:
            text = text[:-1]
        return text + suffix
    except Exception:
        # Pillow's legacy bitmap font may not encode every Unicode glyph.
        ascii_text = text.encode("ascii", "replace").decode("ascii")
        approx = max(1, int(max_width // 7))
        return ascii_text if len(ascii_text) <= approx else ascii_text[:approx - 3] + "..."


def render_result_image(source, output_path, row):
    """Write the full source image with a compact classification header."""
    image = source.convert("RGB") if isinstance(source, Image.Image) else Image.open(source).convert("RGB")
    header_height = 88
    width = max(image.width, 760)
    canvas = Image.new("RGB", (width, image.height + header_height), (28, 30, 34))
    canvas.paste(image, ((width - image.width) // 2, header_height))
    draw = ImageDraw.Draw(canvas)
    font = ImageFont.load_default()
    color = STATUS_COLORS[row["status"]]
    draw.rectangle((0, 0, 8, header_height), fill=color)
    lines = [
        (
            f'Class {row["class_id"]}: {row["class_name"]} | {row["status"]} | '
            f'y={row["target"]} pred={row["prediction"]} | '
            f'p={row["probability"]:.6f} threshold={row["threshold"]:.8g}'
        ),
        f'GT: {row["gt_labels"] or "(none)"}',
        f'Predicted: {row["predicted_labels"] or "(none)"}',
    ]
    for line_index, line in enumerate(lines):
        clipped = _clip_text(draw, line, width - 26, font)
        try:
            draw.text((16, 8 + line_index * 25), clipped, fill=(245, 245, 245), font=font)
        except UnicodeEncodeError:
            draw.text(
                (16, 8 + line_index * 25),
                clipped.encode("ascii", "replace").decode("ascii"),
                fill=(245, 245, 245), font=font,
            )
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    canvas.save(output_path, format="PNG")
    return output_path


def _write_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as handle:
        json.dump(value, handle, ensure_ascii=False, indent=2)


def _write_text_report(path, row):
    lines = [
        f'原图：{row["source_image"]}',
        f'类别：{row["class_id"]} / {row["class_name"]}',
        f'结果：{row["status"]}（真实={row["target"]}，预测={row["prediction"]}）',
        f'概率：{row["probability"]:.8f}；阈值：{row["threshold"]:.8f}',
        f'logit：{row["logit"]:.8f}；决策边界：{row["decision_logit"]:.8f}',
        f'概率边距：{row["margin"]:.8f}；logit 边距：{row["logit_margin"]:.8f}',
        f'全部真实标签：{row["gt_labels"] or "(none)"}',
        f'全部预测标签：{row["predicted_labels"] or "(none)"}',
        f'输出图片：{row["output_image"] or "(未请求此结果类型)"}',
    ]
    Path(path).write_text("\n".join(lines) + "\n", encoding="utf-8")


def _new_totals(class_id=None, class_name=None):
    value = {
        "labels": {status: 0 for status in STATUSES},
        "images": {status: 0 for status in STATUSES},
    }
    if class_id is not None:
        value.update(class_id=int(class_id), class_name=class_name)
    return value


def run(args):
    validate_paths(args)
    (
        dataset, loader, model, device, class_names, selected_ids, weights_source
    ) = _load_runtime(args)
    print(
        f"[classification-errors] device={device} weights={weights_source} "
        f"phase={args.phase} samples={len(dataset)}"
    )

    logits, targets = collect_predictions(model, loader, device)
    if logits.shape != targets.shape or logits.ndim != 2:
        raise ValueError(
            f"model logits and targets must have the same [N, C] shape; "
            f"got {logits.shape} and {targets.shape}"
        )
    if not np.isfinite(logits).all() or not np.isfinite(targets).all():
        raise ValueError("model logits or targets contain NaN/Inf")
    probabilities = torch.sigmoid(torch.from_numpy(logits)).numpy()
    decision_logit = threshold_to_logit(args.threshold)
    predictions = logits > decision_logit
    metrics = compute_metrics(
        targets, logits, threshold=args.threshold, class_names=class_names,
        eval_name=args.phase, from_logits=True,
    )
    print(format_report(metrics, args.phase))

    output_dir = Path(args.out_dir).resolve()
    output_dir.mkdir(parents=True, exist_ok=True)
    result_types = set(args.result_types)
    class_totals = {
        class_id: _new_totals(class_id, class_names[class_id])
        for class_id in selected_ids
    }
    global_counts = {status: 0 for status in STATUSES}
    global_image_ids = {status: set() for status in STATUSES}
    detail_rows = []

    for index in range(len(dataset)):
        source_path = Path(image_path_for(dataset, index)).resolve()
        if not source_path.is_file():
            raise FileNotFoundError(f"dataset image not found: {source_path}")
        item = dataset.img_list[index]
        file_name = str(item.get("file_name", source_path.name))
        gt_ids = np.flatnonzero(targets[index] > 0.5).tolist()
        pred_ids = np.flatnonzero(predictions[index]).tolist()
        gt_text = " | ".join(class_names[value] for value in gt_ids)
        pred_text = " | ".join(class_names[value] for value in pred_ids)
        source_image = None

        for class_id in selected_ids:
            target = int(targets[index, class_id] > 0.5)
            logit = float(logits[index, class_id])
            probability = float(probabilities[index, class_id])
            prediction = int(predictions[index, class_id])
            status = classification_status(target, logit, args.threshold)
            if status not in STATUSES:
                raise ValueError(f"unexpected classification status: {status!r}")

            class_dir = output_dir / f"{class_id:02d}_{safe_name(class_names[class_id])}"
            stem = f"{index:06d}_{safe_name(Path(file_name).stem)}"
            meta_dir = class_dir / "meta"
            report_path = meta_dir / f"{stem}.json"
            text_path = meta_dir / f"{stem}.txt"
            relative_report = report_path.relative_to(output_dir).as_posix()
            output_image = ""
            row = {
                "dataset_index": int(index),
                "file_name": file_name,
                "source_image": str(source_path),
                "class_id": int(class_id),
                "class_name": class_names[class_id],
                "status": status,
                "target": target,
                "prediction": prediction,
                "logit": logit,
                "probability": probability,
                "threshold": float(args.threshold),
                "margin": probability - args.threshold,
                "decision_logit": decision_logit,
                "logit_margin": logit - decision_logit,
                "gt_labels": gt_text,
                "predicted_labels": pred_text,
                "output_image": output_image,
                "report_json": relative_report,
            }

            if status in result_types:
                image_path = class_dir / status.lower() / f"{stem}.png"
                if source_image is None:
                    with Image.open(source_path) as opened:
                        source_image = opened.convert("RGB")
                render_result_image(source_image, image_path, row)
                output_image = image_path.relative_to(output_dir).as_posix()
                row["output_image"] = output_image

            report = {
                **row,
                "gt_class_ids": gt_ids,
                "predicted_class_ids": pred_ids,
                "explanation": (
                    "Each class is evaluated independently. Prediction is 1 only when "
                    "the raw class logit is strictly greater than logit(threshold)."
                ),
            }
            _write_json(report_path, report)
            _write_text_report(text_path, row)
            detail_rows.append(row)

            totals = class_totals[class_id]
            totals["labels"][status] += 1
            totals["images"][status] += 1
            global_counts[status] += 1
            global_image_ids[status].add(index)

        if (index + 1) % 100 == 0 or index + 1 == len(dataset):
            print(f"[classification-errors] processed {index + 1}/{len(dataset)}")

    write_csv(output_dir / "details.csv", detail_rows, DETAIL_FIELDS)

    summary_classes = []
    for class_id in selected_ids:
        total = class_totals[class_id]
        tp, fp, fn = (total["labels"][status] for status in ("TP", "FP", "FN"))
        precision = tp / (tp + fp) if tp + fp else None
        recall = tp / (tp + fn) if tp + fn else None
        f1 = 2 * tp / (2 * tp + fp + fn) if 2 * tp + fp + fn else None
        prefix = f"{args.phase}/per_class/{class_names[class_id]}"
        total.update(
            num_gt_positive=tp + fn,
            num_predicted_positive=tp + fp,
            precision=precision,
            recall=recall,
            f1=f1,
            AP=float(metrics[f"{prefix}/AP"]),
        )
        summary_classes.append(total)
        print(
            f"{class_names[class_id]}: TP={tp} FP={fp} FN={fn} "
            f"TN={total['labels']['TN']}"
        )

    selected_tp = global_counts["TP"]
    selected_fp = global_counts["FP"]
    selected_fn = global_counts["FN"]
    selected_precision = (
        selected_tp / (selected_tp + selected_fp)
        if selected_tp + selected_fp else None
    )
    selected_recall = (
        selected_tp / (selected_tp + selected_fn)
        if selected_tp + selected_fn else None
    )
    selected_f1 = (
        2 * selected_tp / (2 * selected_tp + selected_fp + selected_fn)
        if 2 * selected_tp + selected_fp + selected_fn else None
    )
    global_metric_values = {
        key: value for key, value in metrics.items() if "/per_class/" not in key
    }
    summary = {
        "checkpoint": str(Path(args.checkpoint).resolve()),
        "config": str(Path(args.config).resolve()) if args.config else None,
        "weights_source": weights_source,
        "use_ema": bool(args.use_ema),
        "device": str(device),
        "phase": args.phase,
        "data_dir": str(Path(args.data_dir).resolve()),
        "num_images": len(dataset),
        "num_selected_label_decisions": len(dataset) * len(selected_ids),
        "threshold": float(args.threshold),
        "decision_logit": decision_logit,
        "result_types": args.result_types,
        "class_order": class_names,
        "selected_classes": [
            {"class_id": value, "class_name": class_names[value]}
            for value in selected_ids
        ],
        "labels": global_counts,
        "images": {
            status: len(global_image_ids[status]) for status in STATUSES
        },
        "selected_micro_precision": selected_precision,
        "selected_micro_recall": selected_recall,
        "selected_micro_f1": selected_f1,
        "dataset_metrics": global_metric_values,
        "classes": summary_classes,
        "completed": True,
    }
    _write_json(output_dir / "summary.json", summary)
    (output_dir / "README.txt").write_text(
        f"分析数据集：{args.phase}；共 {len(dataset)} 张图像。\n"
        "判定单位为‘图像 × 类别’，多标签图像可同时在不同类别目录出现。\n"
        "TP：真实=1、预测=1；FP：真实=0、预测=1；FN：真实=1、预测=0；TN：真实=0、预测=0。\n"
        f"预测规则：raw logit > logit({args.threshold:g}) = {decision_logit:.8f}。\n"
        f"保存图片的结果类型：{' '.join(args.result_types)}；未请求的结果仍写入统计与 meta。\n"
        "每类中所选结果类型目录保存带信息条的完整原图；meta/*.json 和 *.txt 为逐图说明。\n"
        "details.csv 是逐图逐类明细；summary.json 包含完整四格统计、AP、P/R/F1 与运行参数。\n"
        "这是分类错误分析，不包含检测框、IoU 或定位错误。\n",
        encoding="utf-8",
    )
    print(f"[classification-errors] reports saved to {output_dir}")
    return summary


def main():
    run(parse_args())


if __name__ == "__main__":
    main()
